import { type FormEvent, useId, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { Flag } from "lucide-react";
import { cn } from "@/lib/utils";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/textarea";
import { Checkbox } from "@/components/ui/checkbox";
import { Label } from "@/components/ui/label";
import { useAuth } from "@/hooks/use-auth";
import { useDraftOwner } from "@/hooks/use-draft-owner";
import { useIsMobile } from "@/hooks/use-mobile";
import { flagAsInaccurate, type FlagInaccurateSource } from "@/lib/auth-api";
import { useToast } from "@/hooks/use-toast";
import { buildLoginPathWithNext } from "@/lib/auth-next";
import type { AuthUser } from "@/lib/auth-types";
import { errorMessage, isApiError } from "@/lib/api/client";

const ISSUE_OPTIONS = [
  "Incorrect tagging (Article/Section)",
  "Corrupted formatting",
  "Incorrect taxonomy class",
  "Incorrect metadata",
  "Not an M&A agreement",
  "Something else",
] as const;

const MAX_MESSAGE_LENGTH = 2000;

interface FlagAsInaccurateButtonProps {
  source: FlagInaccurateSource;
  agreement_uuid: string;
  section_uuid?: string;
  className?: string;
  /** Preferred tooltip side. Use "left" when button is top-right (e.g. modal) to avoid viewport clipping. */
  tooltipSide?: "left" | "bottom" | "top";
  /** Accessible name for the trigger; defaults to "Report an issue". */
  label?: string;
}

interface ReportDraft {
  message: string;
  requestFollowUp: boolean;
  issues: string[];
}

const EMPTY_DRAFT: ReportDraft = { message: "", requestFollowUp: false, issues: [] };

// Unsent reports in this tab, by item. They outlive the button, which unmounts
// when a phone menu closes or the results change. The signed-in session's user
// object holds them: another account has its own object, and the browser frees
// the drafts with the session.
const drafts = new WeakMap<AuthUser, Map<string, ReportDraft>>();

export function FlagAsInaccurateButton(props: FlagAsInaccurateButtonProps) {
  const owner = useDraftOwner();
  const item = [props.source, props.agreement_uuid, props.section_uuid].join(":");
  return <IssueReport key={`${owner}:${item}`} item={item} {...props} />;
}

function IssueReport({
  source,
  agreement_uuid,
  section_uuid,
  className,
  tooltipSide = "bottom",
  label = "Report an issue",
  item,
}: FlagAsInaccurateButtonProps & { item: string }) {
  const { status, user, retrySession } = useAuth();
  const location = useLocation();
  const { toast } = useToast();
  const isMobile = useIsMobile();
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<{ message: string; signIn: boolean } | null>(null);
  const [isOpen, setIsOpen] = useState(false);
  const [draft, setDraft] = useState(EMPTY_DRAFT);
  const textareaId = useId();
  const isLoggedIn = status === "authenticated";
  const signInPath = buildLoginPathWithNext(
    `${location.pathname}${location.search}${location.hash}`,
  );
  const canSubmit = isLoggedIn && draft.issues.length > 0 && !submitting;
  const editDraft = (patch: Partial<ReportDraft>) => {
    const next = { ...draft, ...patch };
    if (user) drafts.set(user, (drafts.get(user) ?? new Map<string, ReportDraft>()).set(item, next));
    setDraft(next);
  };
  const handleOpenChange = (nextOpen: boolean) => {
    setIsOpen(nextOpen);
    if (nextOpen) setDraft((user && drafts.get(user)?.get(item)) ?? EMPTY_DRAFT);
    else setSubmitError(null);
  };

  const payload = {
    source,
    agreement_uuid,
    ...(source === "search_result" && section_uuid != null
      ? { section_uuid }
      : {}),
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!canSubmit) return;
    setSubmitting(true);
    setSubmitError(null);
    try {
      await flagAsInaccurate({
        ...payload,
        message: draft.message.trim() || undefined,
        request_follow_up: draft.requestFollowUp,
        issue_types: draft.issues,
      });
      if (user) drafts.get(user)?.delete(item);
      toast({
        title: "Flag submitted",
        description:
          "Thanks for reporting. We'll look into it and correct any issues.",
      });
      handleOpenChange(false);
    } catch (e) {
      setSubmitError({
        message: errorMessage(e, "We couldn’t submit the report. Please try again later."),
        signIn: isApiError(e) && e.status === 401,
      });
    } finally {
      setSubmitting(false);
    }
  };

  const issueGroupId = `${textareaId}-issues`;
  const trigger = (
    <DialogTrigger asChild>
      <Button
        type="button"
        variant="ghost"
        size="icon"
        disabled={submitting}
        className={cn(
          "h-9 w-9 shrink-0 rounded-md text-muted-foreground hover:text-foreground sm:h-8 sm:w-8",
          className,
        )}
        aria-label={label}
      >
        <Flag aria-hidden="true" />
      </Button>
    </DialogTrigger>
  );

  return (
    <Dialog open={isOpen} onOpenChange={handleOpenChange}>
      {isMobile ? (
        trigger
      ) : (
        <Tooltip>
          <TooltipTrigger asChild>{trigger}</TooltipTrigger>
          <TooltipContent
            side={tooltipSide}
            align={tooltipSide === "left" ? "start" : undefined}
            sideOffset={8}
          >
            Report an issue
          </TooltipContent>
        </Tooltip>
      )}
      <DialogContent className="sm:max-w-xl">
        <DialogHeader>
          <DialogTitle>Report an issue</DialogTitle>
          {status === "loading" ? (
            <DialogDescription role="status">Checking sign-in…</DialogDescription>
          ) : status === "unavailable" ? (
            <DialogDescription role="alert">We couldn’t check your session.</DialogDescription>
          ) : isLoggedIn ? (
            <DialogDescription className="sr-only">
              Select one or more issues to report.
            </DialogDescription>
          ) : (
            <DialogDescription>
              Sign in to report a problem with this {section_uuid ? "section" : "agreement"}.
            </DialogDescription>
          )}
        </DialogHeader>
        {status === "unavailable" && (
          <Button onClick={() => void retrySession()}>Retry session check</Button>
        )}
        {status === "anonymous" && (
          <Button asChild className="justify-self-center sm:justify-self-start">
            <Link to={signInPath}>Sign in to continue</Link>
          </Button>
        )}
        {isLoggedIn && (
          <form className="grid gap-4" onSubmit={handleSubmit}>
            <div className="grid gap-2">
              <span id={issueGroupId} className="text-sm font-medium">
                What&apos;s wrong?{" "}
                <span className="font-normal text-muted-foreground">
                  (Required)
                </span>
              </span>
              <div
                className="grid gap-2 rounded-md border border-border p-3 text-sm sm:grid-cols-[minmax(0,1.15fr)_minmax(0,0.85fr)]"
                role="group"
                aria-labelledby={issueGroupId}
              >
                {ISSUE_OPTIONS.map((option) => {
                  const optionId = `${textareaId}-${option.replace(/\s+/g, "-").toLowerCase()}`;
                  const isChecked = draft.issues.includes(option);
                  return (
                    <div key={option} className="flex items-center gap-2">
                      <Checkbox
                        id={optionId}
                        disabled={submitting}
                        checked={isChecked}
                        onCheckedChange={(value) => {
                          editDraft({
                            issues: value === true
                              ? [...draft.issues, option]
                              : draft.issues.filter((issue) => issue !== option),
                          });
                        }}
                      />
                      <Label htmlFor={optionId} className="leading-snug">
                        {option}
                      </Label>
                    </div>
                  );
                })}
              </div>
            </div>
            <div className="grid gap-2">
              <span className="text-sm font-medium">
                Additional details{" "}
                <span className="font-normal text-muted-foreground">
                  (Optional)
                </span>
              </span>
              <Label htmlFor={textareaId} className="sr-only">
                Issue description
              </Label>
              <div>
                <Textarea
                  id={textareaId}
                  disabled={submitting}
                  placeholder="Describe the issue..."
                  value={draft.message}
                  maxLength={MAX_MESSAGE_LENGTH}
                  onChange={(event) => editDraft({ message: event.target.value })}
                />
                {/* The browser cuts a long paste without a word. */}
                <div role="status" className="text-sm text-muted-foreground">
                  {draft.message.length >= MAX_MESSAGE_LENGTH && (
                    <p className="mt-2">This field holds 2,000 characters. Longer text is cut.</p>
                  )}
                </div>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <Checkbox
                id={`${textareaId}-followup`}
                disabled={submitting}
                checked={draft.requestFollowUp}
                onCheckedChange={(value) => editDraft({ requestFollowUp: Boolean(value) })}
              />
              <Label htmlFor={`${textareaId}-followup`}>
                Request follow-up
              </Label>
            </div>
            {submitError && (
              <p role="alert" className="text-sm text-destructive">
                {submitError.message}
                {submitError.signIn && (
                  <> <Link className="underline" to={signInPath} target="_blank" rel="noopener noreferrer">
                    Sign in again (opens in a new tab)
                  </Link></>
                )}
              </p>
            )}
            <div className="flex justify-center">
              <Button type="submit" disabled={!canSubmit}>
                {submitting ? "Submitting…" : submitError ? "Try again" : "Submit"}
              </Button>
            </div>
          </form>
        )}
      </DialogContent>
    </Dialog>
  );
}
