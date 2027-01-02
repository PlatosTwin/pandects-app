import { Link } from "react-router-dom";

import type { EntityKind } from "@shared/entities";
import { SourcedValue } from "@/components/deal-sources/SourcedValue";
import { EntityName } from "@/components/entity/EntityName";
import type { DealSource } from "@/lib/deal-sources";
import { ExternalLink } from "@/components/ui/external-link";
import { buttonVariants } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export interface ReaderDetailItem {
  label: string;
  value: string;
  /** The value names a company or law firm, so it links to that profile. */
  entity?: EntityKind;
  sources?: DealSource[];
}

/** Full deal metadata, shown in the Details popover (desktop) or sheet (mobile). */
export function ReaderDetails({
  agreementUuid,
  metadata,
  filingUrl,
  structureHref,
}: {
  agreementUuid?: string;
  metadata: ReaderDetailItem[];
  filingUrl?: string | null;
  /** Link to the transaction structure chart, when the agreement has one. */
  structureHref?: string | null;
}) {
  return (
    <div className="space-y-3">
      <dl className="divide-y divide-border">
        {metadata.map((item) => (
          <div
            key={item.label}
            className="grid grid-cols-[120px_minmax(0,1fr)] gap-3 py-1.5 text-sm"
          >
            <dt className="text-sm text-muted-foreground">
              {item.label}
            </dt>
            <dd className="wrap-anywhere font-medium tabular-nums text-foreground">
              <SourcedValue label={item.label} sources={item.sources ?? []}>
                {item.entity ? <EntityName kind={item.entity} name={item.value} agreement={agreementUuid} /> : item.value}
              </SourcedValue>
            </dd>
          </div>
        ))}
      </dl>
      {structureHref ? (
        <Link
          to={structureHref}
          className={cn(buttonVariants({ variant: "outline", size: "sm" }), "w-full justify-center")}
        >
          View transaction structure
        </Link>
      ) : null}
      {filingUrl ? (
        <ExternalLink
          href={filingUrl}
          className={cn(buttonVariants({ variant: "outline", size: "sm" }), "w-full justify-center")}
        >
          View SEC filing
        </ExternalLink>
      ) : null}
    </div>
  );
}
