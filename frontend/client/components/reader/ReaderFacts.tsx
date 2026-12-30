import { Link, useLocation } from "react-router-dom";
import { FileSearch } from "lucide-react";
import type { Agreement } from "@shared/agreement";
import { EntityName } from "@/components/entity/EntityName";
import { dealFacts } from "@/components/reader/deal-facts";
import { ExternalLink } from "@/components/ui/external-link";
import { buildLoginPathWithNext } from "@/lib/auth-next";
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
  const location = useLocation();
  const facts = dealFacts(agreement);
  return (
    <div className="mb-5 flex flex-col gap-2 border-b border-border pb-5 empty:hidden print:hidden">
      {showAcquirer ? (
        <p className="wrap-anywhere text-sm text-muted-foreground lg:hidden">
          Acquirer: <EntityName kind="company" name={acquirerName} agreement={agreement.agreement_uuid} />
        </p>
      ) : null}
      {facts.length > 0 || agreement.url ? (
        <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm tabular-nums text-muted-foreground">
          {facts.map((fact, index) => (
            <span key={fact.key} className="inline-flex items-center gap-2">
              {index > 0 ? <span aria-hidden="true">·</span> : null}
              <span
                title={fact.label}
                className={cn((fact.key === "year" || fact.key === "value") && "font-medium text-foreground")}
              >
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
                className="font-medium text-primary underline-offset-4 hover:underline"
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
              to={buildLoginPathWithNext(
                `${location.pathname}${location.search}${location.hash}`,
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
