export function ValidationsSection() {
  return (
    <section
      id="validations"
      className="scroll-mt-32 space-y-4"
      aria-labelledby="validations-heading"
    >
      <h2
        id="validations-heading"
        className="text-xl font-semibold tracking-tight text-foreground"
      >
        Validations
      </h2>
      <p className="prose-copy">
        Validation happens at several points in the pipeline rather than
        in a single end-of-run review step. In practice, we use five
        checks:
      </p>
      <ol className="list-decimal ml-6 space-y-4 prose-copy">
        <li className="space-y-2">
          <div>
            <strong>Exhibit review:</strong> Before we treat an agreement
            as confirmed, we review every agreement surfaced by the
            Exhibit Model against a written rubric, except that
            non-amended agreements titled "Agreement and Plan of Merger",
            "Business Combination Agreement" or "Membership Interest
            Purchase Agreement" are assumed valid by default. The rubric
            admits executed, arm&apos;s-length, definitive agreements in
            which a buyer acquires a company or an operating business. It
            excludes sales of bare assets (real estate, single facilities,
            mineral or royalty interests, product or IP rights), minority
            stakes and joint ventures, affiliate reorganizations,
            financings, drafts and forms, standalone amendments, and
            duplicates. LLMs run the review: a first pass over each
            filing&apos;s opening text, then a second, independent read of
            every filing the first pass admits. Duplicates are found by
            full-text similarity, and an amended and restated agreement
            replaces the version it restates.
          </div>
        </li>
        <li className="space-y-2">
          <div>
            <strong>Page classification review:</strong> During
            pre-processing, a dedicated agreement-level review model uses
            page-classification uncertainty and sequence-risk signals to
            flag agreements whose page labels should be reviewed before
            they move downstream.
          </div>
        </li>
        <li className="space-y-2">
          <div>
            <strong>XML verification:</strong> Fresh XML first goes
            through strict structural validation with hard rules around
            parseability, body structure, article ordering, and section
            numbering. XML that survives those rule checks is then sent to
            an LLM verifier, which marks the document as verified,
            invalid, or unresolved.
          </div>
        </li>
        <li className="space-y-2">
          <div>
            <strong>AI repair for failed XML:</strong> When XML fails
            validation, we route the agreement into the repair cycle and
            send the specific pages tied to the XML failure reasons to an
            LLM for full-page repair. Those repairs are reconciled back
            into the tagged text, XML is rebuilt, and the rebuilt XML is
            verified again.
          </div>
        </li>
        <li className="space-y-2">
          <div>
            <strong>Deal metadata:</strong> We require deal metadata to
            pass certain baseline checks—response JSON must contain the
            expected fields; enum, boolean, date, price, and NAICS values
            must use the expected formats; consideration type must be
            internally consistent with the cash, stock, and asset
            components; close dates cannot precede announcement dates
            unless the target-public-company exception applies; completed
            deals must have close dates and pending deals must not; each
            non-null core output field must have a valid citation; and
            non-USD price notes require all purchase-price fields to be
            null. Note, however, that these are basic validations that are
            designed to catch internal inconsistencies and
            impossibilities, rather than to ensure complete metadata
            accuracy.
          </div>
        </li>
      </ol>
    </section>
  );
}
