import { Link } from "react-router-dom";
import { DOCS_CHANGELOG_URL } from "@/components/navigation-links";
import { SectionHeader } from "@/components/SectionHeader";
import { ExternalLink } from "@/components/ui/external-link";

export function OverviewSection() {
  return (
    <section
      id="overview"
      className="scroll-mt-32 space-y-4"
      aria-labelledby="overview-heading"
    >
      <SectionHeader id="overview-heading" title="Overview" />
      <p className="prose-copy">
        Pandects covers definitive merger and acquisition agreements filed
        with the SEC. We publish searchable text once we have verified the
        agreement’s XML. A filing can describe a deal that never closed.
        Deals without a public agreement fall outside this sample.
        Each agreement counts separately in search results, trends, and rankings.
        Several agreements can cover the same deal and report the same price.
      </p>
      <dl className="divide-y divide-border border-y border-border">
        <div className="grid gap-2 py-4 sm:grid-cols-[9rem_1fr] sm:gap-6">
          <dt className="font-medium tabular-nums">2000–2020</dt>
          <dd className="prose-copy">
            We started with the{" "}
            <ExternalLink
              href="https://onlinelibrary.wiley.com/doi/10.1111/jels.12410"
              className="text-primary underline underline-offset-2"
            >
              DMA Corpus
            </ExternalLink>
            . Its authors used a $100 million deal value threshold when
            selecting agreements filed on EDGAR.
          </dd>
        </div>
        <div className="grid gap-2 py-4 sm:grid-cols-[9rem_1fr] sm:gap-6">
          <dt className="font-medium tabular-nums">2021 onward</dt>
          <dd className="prose-copy">
            We screen Exhibits 2 and 10 in selected EDGAR filings directly,
            with no minimum deal value. This can capture smaller deals and
            miss agreements filed under other exhibit numbers.
          </dd>
        </div>
      </dl>
      <p className="prose-copy">
        Changes in agreement counts and prices around 2021 can reflect the change
        in selection. For an exact breakdown, use <code>agreements.source</code>{" "}
        in the <Link to="/bulk-data" className="text-primary underline underline-offset-2">bulk data</Link>{" "}
        to distinguish <code>dma</code> from <code>edgar</code>.
      </p>
      <p className="prose-copy">
        The <Link to="/agreement-index" className="text-primary underline underline-offset-2">Agreement index</Link>{" "}
        shows coverage by filing year and processing status. Record the
        release version you use. Later releases can add older filings,
        correct metadata, or change labels. See the{" "}
        <ExternalLink href={DOCS_CHANGELOG_URL} className="text-primary underline underline-offset-2">
          dataset changelog
        </ExternalLink>{" "}
        for changes between releases.
      </p>
    </section>
  );
}
