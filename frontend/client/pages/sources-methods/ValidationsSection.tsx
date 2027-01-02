import { SectionHeader } from "@/components/SectionHeader";

export function ValidationsSection() {
  return (
    <section
      id="validations"
      className="scroll-mt-32 space-y-4"
      aria-labelledby="validations-heading"
    >
      <SectionHeader id="validations-heading" title="Validations" />
      <p className="prose-copy">
        These checks describe how we process new filings today. Earlier
        releases used different review procedures.
      </p>
      <ol className="list-decimal ml-6 space-y-4 prose-copy">
        <li>
          <strong>Exhibit review.</strong> After the exhibit passes the
          model screen, it can pass the eligibility check automatically
          if it has at least 15 pages and its first
          500 characters contain “agreement and plan of merger,” “business
          combination,” or “membership interest purchase.” The same passage
          must contain neither “amend” nor “restate,” including within a
          longer word. The check ignores capitalization.
        </li>
        <li>
          <strong>Eligibility and duplicates.</strong> For other candidates,
          AI agents check for an executed, arm’s-length agreement to acquire
          a company or operating business. The review excludes drafts,
          standalone amendments, minority investments, and sales of isolated
          assets. Uncertain decisions go to a second reviewer. We use text
          similarity and details such as party names and dates to flag
          possible duplicates for review.
        </li>
        <li>
          <strong>Page labels.</strong> A separate model flags agreements
          with uncertain page classifications or unusual sequences of
          labels. Reviewers check the page labels before tagging proceeds.
        </li>
        <li>
          <strong>XML structure.</strong> We check that the XML parses
          and that the body, article order, and section numbering follow
          structural rules. Reviewers can correct page labels or heading
          tags and rerun the checks, accept an unusual structure that
          faithfully reflects the filing, or leave a document out of search.
          Substantial repairs need a second review. We also scan verified
          documents for missed headings and final sections.
        </li>
        <li>
          <strong>Deal metadata.</strong> We require sources and confidence
          ratings for newly researched values and reasons for missing ones.
          We check dates, industry codes, and consideration types against
          the supporting fields. A completed deal needs a closing date.
          A pending deal must have none. Only a private target may have
          a closing date before the announcement date.
        </li>
      </ol>
    </section>
  );
}
