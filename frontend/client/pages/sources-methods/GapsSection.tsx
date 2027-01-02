import { Link } from "react-router-dom";
import { SectionHeader } from "@/components/SectionHeader";
import { textLinkClass } from "@/components/ui/text-link";

export function GapsSection() {
  return (
    <section
      id="gaps-and-callouts"
      className="scroll-mt-32 space-y-4"
      aria-labelledby="gaps-and-callouts-heading"
    >
      <SectionHeader id="gaps-and-callouts-heading" title="Coverage and limitations" />
      <dl className="space-y-4 prose-copy">
        <div>
          <dt className="font-medium text-foreground">Agreement text</dt>
          <dd>
            We hold back filings that do not split into usable pages. The
            current process excludes documents that split into ten or fewer
            pages or have a page with more than 2,000 words containing
            at least one letter from A to Z.
            Section search covers the agreement body. Definitions in an
            appendix may appear in the XML but be missing from section results.
          </dd>
        </div>
        <div>
          <dt className="font-medium text-foreground">Clause coverage</dt>
          <dd>
            We assign{" "}
            <Link to="/taxonomy" className={textLinkClass}>taxonomy labels</Link>{" "}
            to U.S. agreements, and coverage is still partial. A section
            can have several labels or none. A search by label can miss a
            provision even when the words appear in the agreement. For a
            prevalence study, use <code>taxonomy_labeled_agreements</code>{" "}
            to identify the agreements reviewed in your release. Count
            distinct agreements or sections, since several quotations can
            support the same label.
          </dd>
        </div>
        <div>
          <dt className="font-medium text-foreground">Deal value</dt>
          <dd>
            <code>transaction_price_total</code> can include debt or rolled
            equity. An announced maximum can also include earnouts or
            contingent value rights. The total can differ from the sum of
            the components, and the difference alone cannot tell you how
            much debt the buyer assumed. Check <code>metadata_sources</code>{" "}
            before comparing values across deals.
          </dd>
        </div>
        <div>
          <dt className="font-medium text-foreground">Dates and missing values</dt>
          <dd>
            The filing date is when the agreement reached the SEC.
            The announcement date can be the agreement date when we have
            no separate announcement date. A missing price can mean that
            the parties did not disclose it. Treat missing values as
            unknown unless the source explains them.
          </dd>
        </div>
        <div>
          <dt className="font-medium text-foreground">Legal advisers</dt>
          <dd>
            We identify law firms from the notices section. A deal may
            involve other advisers, and some agreements name no firm there.
            This limits what the <Link to="/leaderboards" className={textLinkClass}>law firm rankings</Link>{" "}
            can tell you about a firm’s work.
          </dd>
        </div>
      </dl>
    </section>
  );
}
