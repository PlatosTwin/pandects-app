import { Link } from "react-router-dom";
import { FileSearch } from "lucide-react";
import type { Agreement } from "@shared/agreement";
import { dealFacts } from "@/components/reader/deal-facts";
import { ExternalLink } from "@/components/ui/external-link";
import { buildAccountPathWithNext } from "@/lib/auth-next";
import { cn } from "@/lib/utils";

interface ReaderFactsProps {
  agreement: Agreement;
  acquirerName: string;
  showAcquirer: boolean;
  /** Set when the reader opened on a section; changes the redaction notice. */
  focusSectionUuid?: string | null;
}

/** Acquirer line, deal facts and the redaction notice above the agreement text. */
export function ReaderFacts({
  agreement,
  acquirerName,
  showAcquirer,
  focusSectionUuid,
}: ReaderFactsProps) {
  const facts = dealFacts(agreement);
  return (
    <div
      className={cn(
        "mb-4 space-y-1.5 print:hidden",
        // From lg up the acquirer line is hidden. Tailwind 3's space-y
        // still put its gap above the next line; keep that spacing.
        showAcquirer && "lg:pt-1.5",
      )}
    >
      {showAcquirer ? (
        <p className="text-sm text-muted-foreground lg:hidden">
          Acquired by {acquirerName}
        </p>
      ) : null}
      {facts.length > 0 || agreement.url ? (
        <p className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-sm text-muted-foreground">
          {facts.map((fact, index) => (
            <span key={fact.key} className="inline-flex items-center gap-2">
              {index > 0 ? <span aria-hidden="true">·</span> : null}
              <span title={fact.label}>
                <span className="sr-only">{fact.label}: </span>
                {fact.value}
              </span>
            </span>
          ))}
          {agreement.url ? (
            <span className="inline-flex items-center gap-2">
              {facts.length > 0 ? <span aria-hidden="true">·</span> : null}
              <ExternalLink
                href={agreement.url}
                className="text-primary underline-offset-4 hover:underline"
              >
                SEC filing
              </ExternalLink>
            </span>
          ) : null}
        </p>
      ) : null}
      {agreement.is_redacted ? (
        <p className="flex items-start gap-1.5 text-xs text-warning">
          <FileSearch className="mt-px h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>
            {focusSectionUuid
              ? "Full text is limited in anonymous mode; text around your matched section may be redacted."
              : "Full text is limited in anonymous mode; some text may be redacted."}{" "}
            <Link
              to={buildAccountPathWithNext(
                `${window.location.pathname}${window.location.search}`,
              )}
              className="font-medium underline underline-offset-2"
            >
              Sign in
            </Link>
          </span>
        </p>
      ) : null}
    </div>
  );
}
