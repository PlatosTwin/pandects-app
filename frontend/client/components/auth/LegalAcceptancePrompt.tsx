import type { ReactNode } from "react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { FocusableButton } from "@/components/ui/focusable-button";
import { ReferenceLink } from "@/components/ui/reference-link";
import { Checkbox } from "@/components/ui/checkbox";
import { Label } from "@/components/ui/label";
import { StepTitle } from "@/components/auth/StepTitle";
import { LegalDiffButton } from "@/components/legal/LegalDiffButton";
import {
  formatLegalDate,
  joinTitles,
  LEGAL_DOCUMENT_KEYS,
  LEGAL_HISTORY,
  latestLegalChange,
  legalPromptContent,
  type LegalChange,
  type LegalDocumentKey,
  type PendingLegalDocument,
} from "@/lib/legal-history";

const linkClassName = "text-primary underline underline-offset-4 hover:text-primary/80";

function DocumentLinks({ documents }: { documents: LegalDocumentKey[] }) {
  return documents.map((key, index) => (
    <span key={key}>
      {index === 0 ? "" : index < documents.length - 1 ? ", " : documents.length > 2 ? ", and " : " and "}
      <ReferenceLink to={LEGAL_HISTORY[key].path} hideIcon className={linkClassName}>
        {LEGAL_HISTORY[key].title}
      </ReferenceLink>
    </span>
  ));
}

const SHORT_NAMES = { tos: "terms", privacy: "policy", license: "license" } as const;

function DocumentActions({ change }: { change: LegalChange }) {
  return (
    <div className="mt-5 flex flex-wrap items-center gap-x-5 gap-y-3 text-sm">
      <LegalDiffButton change={change} variant="outline" />
      <ReferenceLink to={change.path} className={linkClassName}>
        Read the full {SHORT_NAMES[change.document]}
      </ReferenceLink>
    </div>
  );
}

/** The page title names a single document, so only a list of them needs headings. */
function Changes({ changes }: { changes: LegalChange[] }) {
  const unchanged = LEGAL_DOCUMENT_KEYS.filter(
    (key) => !changes.some(({ document }) => document === key),
  );
  // "Terms of Service" is plural, too.
  const plural = unchanged.length > 1 || unchanged[0] === "tos";
  return (
    <div className="grid gap-7">
      {changes.map((change) => (
        <section key={change.document}>
          {changes.length > 1 ? (
            <h2 className="mb-0.5 text-lg font-semibold leading-snug">{change.title}</h2>
          ) : null}
          <p className="text-pretty text-sm text-muted-foreground">
            {change.acceptedVersion === null
              ? `Dated ${formatLegalDate(change.current.version)}. You have not accepted this document before.`
              : `You accepted the version dated ${formatLegalDate(change.acceptedVersion)}. The new version is dated ${formatLegalDate(change.current.version)}.`}
          </p>
          <p className="mt-4 text-sm font-medium">
            The {SHORT_NAMES[change.document]}
            {change.acceptedVersion === null ? "" : " now"} {change.document === "tos" ? "say" : "says"}:
          </p>
          {change.updates.map((update) => (
            <div key={update.version} className="mt-2.5">
              {change.updates.length > 1 ? (
                <p className="mb-2 mt-4 text-sm text-muted-foreground">{formatLegalDate(update.version)}</p>
              ) : null}
              <ul className="grid gap-2.5 text-sm leading-relaxed">
                {update.summary.map(({ topic, text }) => (
                  <li key={topic}>
                    <strong className="font-semibold">{topic}.</strong> {text}
                  </li>
                ))}
              </ul>
            </div>
          ))}
          <DocumentActions change={change} />
        </section>
      ))}
      {unchanged.length > 0 ? (
        <p className="text-pretty text-sm text-muted-foreground">
          The {joinTitles(unchanged.map((key) => LEGAL_HISTORY[key].title))}{" "}
          {plural ? "have not changed since you accepted them." : "has not changed since you accepted it."}
        </p>
      ) : null}
    </div>
  );
}

/** Says only what this page knows without the account's own record. */
function LatestVersions() {
  return (
    <div className="grid gap-7">
      <p className="text-pretty text-sm text-muted-foreground">
        We could not check which versions you accepted before. These are the latest ones.
      </p>
      {LEGAL_DOCUMENT_KEYS.map(latestLegalChange).map((change) => (
        <section key={change.document}>
          <h2 className="mb-0.5 text-lg font-semibold leading-snug">{change.title}</h2>
          <p className="text-sm text-muted-foreground">
            Dated {formatLegalDate(change.current.version)}.
            {change.previous
              ? ` It replaced the version dated ${formatLegalDate(change.previous.version)}.`
              : ""}
          </p>
          <DocumentActions change={change} />
        </section>
      ))}
    </div>
  );
}

export function LegalAcceptancePrompt({
  email,
  documentsChanged = false,
  pendingDocuments,
  checked,
  submitting,
  error,
  errorAction,
  onCheckedChange,
  onSubmit,
}: {
  email: string;
  /** The account accepted an earlier version of the documents. */
  documentsChanged?: boolean;
  /** The documents to accept, with the version the account accepted before. */
  pendingDocuments?: PendingLegalDocument[];
  checked: boolean;
  submitting: boolean;
  /** Why the last try failed. The list of changes can be long, so this goes next to the button. */
  error?: string | null;
  /** The next step after `error`. */
  errorAction?: ReactNode;
  onCheckedChange: (checked: boolean) => void;
  onSubmit: () => void;
}) {
  const content = legalPromptContent(documentsChanged, pendingDocuments);
  const changes = content.kind === "changes" ? content.changes : [];
  // Name every document that the server records as accepted.
  const toAccept = content.kind === "changes" ? changes.map(({ document }) => document) : LEGAL_DOCUMENT_KEYS;
  const agreement = changes.some(({ acceptedVersion }) => acceptedVersion !== null)
    ? "I have read and agree to the updated"
    : "I have read and agree to the";
  return (
    <div className="border-t pt-6">
      <div className="grid gap-6">
        {content.kind === "changes" ? (
          <Changes changes={changes} />
        ) : content.kind === "unknown" ? (
          <LatestVersions />
        ) : (
          <div>
            <h2 className="text-base font-medium">
              <StepTitle>One more step</StepTitle>
            </h2>
            <p className="mt-1 text-sm text-muted-foreground">
              Accept the Pandects terms to finish creating or reactivating the account for{" "}
              <span className="font-medium text-foreground">{email}</span>.
            </p>
          </div>
        )}
        <div className="grid gap-4">
          <div className="flex items-start gap-3 rounded-lg border border-border bg-muted/20 p-4 text-sm">
            <Checkbox
              id="legal-acceptance"
              aria-label={`${agreement} ${joinTitles(toAccept.map((key) => LEGAL_HISTORY[key].title))}`}
              className="mt-0.5"
              checked={checked}
              disabled={submitting}
              onCheckedChange={(next) => onCheckedChange(next === true)}
            />
            <div className="leading-relaxed">
              <Label htmlFor="legal-acceptance" className="font-normal leading-relaxed">
                {agreement}
              </Label>{" "}
              <DocumentLinks documents={toAccept} />.
            </div>
          </div>
          {error ? (
            <Alert variant="destructive">
              <AlertTitle as="h2">Could not finish sign-in</AlertTitle>
              <AlertDescription className="grid gap-3">
                <p>{error}</p>
                {errorAction}
              </AlertDescription>
            </Alert>
          ) : null}
          <FocusableButton
            disabled={!checked}
            inactive={submitting}
            onClick={onSubmit}
            className="w-full sm:w-auto"
          >
            {submitting ? "Finishing sign-in…" : "Continue"}
          </FocusableButton>
          {content.kind !== "new" ? (
            <p className="text-sm text-muted-foreground">
              Signing in as <span className="font-medium text-foreground">{email}</span>
            </p>
          ) : null}
        </div>
      </div>
    </div>
  );
}
