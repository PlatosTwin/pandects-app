import { Button } from "@/components/ui/button";
import { ReferenceLink } from "@/components/ui/reference-link";
import { Checkbox } from "@/components/ui/checkbox";
import { Label } from "@/components/ui/label";
import { LegalDiffButton } from "@/components/legal/LegalDiffButton";
import {
  formatLegalDate,
  joinTitles,
  LEGAL_DOCUMENT_KEYS,
  LEGAL_HISTORY,
  legalChanges,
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

/** The page title names a single document, so only a list of them needs headings. */
function Changes({ changes }: { changes: ReturnType<typeof legalChanges> }) {
  const unchanged = LEGAL_DOCUMENT_KEYS.filter(
    (key) => !changes.some(({ document }) => document === key),
  ).map((key) => LEGAL_HISTORY[key].title);
  const several = changes.length > 1;
  return (
    <div className="grid gap-7">
      {changes.map((change) => (
        <section key={change.document}>
          {several ? (
            <h2 className="mb-0.5 text-lg font-semibold leading-snug">{change.title}</h2>
          ) : null}
          <p className="text-pretty text-sm text-muted-foreground">
            {change.isNew || !change.previous
              ? `In effect since ${formatLegalDate(change.current.version)}. You have not accepted this document before.`
              : `You accepted the version of ${formatLegalDate(change.previous.version)}. This one is from ${formatLegalDate(change.current.version)}.`}
          </p>
          <p className="mt-4 text-sm font-medium">
            The {SHORT_NAMES[change.document]} now {change.document === "tos" ? "say" : "says"}:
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
          <div className="mt-5 flex flex-wrap items-center gap-x-5 gap-y-3 text-sm">
            {change.isNew ? null : <LegalDiffButton change={change} variant="outline" />}
            <ReferenceLink to={change.path} className={linkClassName}>
              Read the full {SHORT_NAMES[change.document]}
            </ReferenceLink>
          </div>
        </section>
      ))}
      {unchanged.length > 0 ? (
        <p className="text-pretty text-sm text-muted-foreground">
          The {joinTitles(unchanged)} {unchanged.length > 1 ? "have" : "has"} not changed since you
          accepted {unchanged.length > 1 ? "them" : "it"}.
        </p>
      ) : null}
    </div>
  );
}

export function LegalAcceptancePrompt({
  email,
  documentsChanged = false,
  pendingDocuments,
  checked,
  disabled,
  onCheckedChange,
  onSubmit,
  submitLabel,
}: {
  email: string;
  /** The account accepted an earlier version of the documents. */
  documentsChanged?: boolean;
  /** The documents to accept, with the version the account accepted before. */
  pendingDocuments?: PendingLegalDocument[];
  checked: boolean;
  disabled: boolean;
  onCheckedChange: (checked: boolean) => void;
  onSubmit: () => void;
  submitLabel: string;
}) {
  const changes = legalChanges(documentsChanged, pendingDocuments);
  const toAccept = changes.length > 0 ? changes.map(({ document }) => document) : LEGAL_DOCUMENT_KEYS;
  return (
    <div className="border-t pt-6">
      <div className="grid gap-6">
        {changes.length > 0 ? (
          <Changes changes={changes} />
        ) : (
          <div>
            <h2 className="text-base font-medium">One more step</h2>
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
              aria-label={`I have read and agree to the ${joinTitles(toAccept.map((key) => LEGAL_HISTORY[key].title))}`}
              className="mt-0.5"
              checked={checked}
              disabled={disabled}
              onCheckedChange={(next) => onCheckedChange(next === true)}
            />
            <div className="leading-relaxed">
              <Label htmlFor="legal-acceptance" className="font-normal leading-relaxed">
                I have read and agree to the{changes.some(({ isNew }) => !isNew) ? " updated" : ""}
              </Label>{" "}
              <DocumentLinks documents={toAccept} />.
            </div>
          </div>
          <Button disabled={disabled || !checked} onClick={onSubmit} className="w-full sm:w-auto">
            {submitLabel}
          </Button>
          {changes.length > 0 ? (
            <p className="text-sm text-muted-foreground">
              Signing in as <span className="font-medium text-foreground">{email}</span>
            </p>
          ) : null}
        </div>
      </div>
    </div>
  );
}
