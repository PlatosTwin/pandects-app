export function GapsSection() {
  return (
    <section
      id="gaps-and-callouts"
      className="scroll-mt-32 space-y-4"
      aria-labelledby="gaps-and-callouts-heading"
    >
      <h2
        id="gaps-and-callouts-heading"
        className="text-xl font-semibold tracking-tight text-foreground"
      >
        Gaps and Other Call Outs
      </h2>
      <ul className="list-disc space-y-2 pl-6 prose-copy">
        <li>
          We force each agreement into our five-class structure—
          <span className="font-mono text-sm text-foreground">
            front_matter
          </span>
          , <span className="font-mono text-sm text-foreground">toc</span>
          ,{" "}
          <span className="font-mono text-sm text-foreground">body</span>,{" "}
          <span className="font-mono text-sm text-foreground">sig</span>,{" "}
          <span className="font-mono text-sm text-foreground">
            back_matter
          </span>
          —but this structure is not the best fit for some agreements. For
          instance, some agreements place definition sections into
          appendices.
        </li>
        <li>
          At the moment, we do not process agreements that are not
          paginated.
        </li>
        <li>
          The creators of the DMA Corpus started with merger data from
          FactSet and then filtered down SEC filings to the FactSet deals.
          We take a different approach: instead of identifying deals and
          matching them to filings, our Exhibit Model simply identifies
          filings that are sufficiently similar to bona fide filings,
          assumes they are from legitimate M&A deals, and then fills in
          deal metadata after the fact. This means that we might pull in
          some filings that are not properly M&A agreements. This also
          means that the deal universe from 2000 through 2020 may not be
          comparable to the deal universe from 2021 onwards.
        </li>
        <li>
          We source deal metadata via OpenAI enabled with the web-search
          tool, and use LLM research agents to fill missing fields and to
          correct errors that audits turn up; in October 2026, an audit of
          250 deals led to corrections on about 1,300 agreements. Deal
          price is the equity value at signing, excluding earnouts and
          contingent value rights. While we've built in some validations,
          we have no way of validating metadata at scale, meaning that
          consideration types and totals, industry values, and other
          derived metadata may contain errors.
        </li>
        <li>
          We apply our taxonomy at the <em>section</em> level, meaning
          that some sections may belong to multiple taxonomic categories.
          For instance, sections that cover governing law and forum
          selection in one pass will belong to both{" "}
          <span className="font-mono text-sm text-foreground">
            Governing Law
          </span>{" "}
          and{" "}
          <span className="font-mono text-sm text-foreground">
            Forum Selection / Venue; Submission to Jurisdiction
          </span>
          . In the future, to complement section-level classification, we
          plan to create a clause-level taxonomy as well.
        </li>
        <li>
          We currently assign sections to taxonomic classes by sending the
          target section title and the title of its parent article, as
          well as section and article titles from both preceding and
          following sections, to{" "}
          <span className="font-mono text-sm text-foreground">
            gpt-5.1
          </span>{" "}
          and{" "}
          <span className="font-mono text-sm text-foreground">
            gpt-5-mini
          </span>{" "}
          (as our free token allowance permits). This means taxonomy is
          currently assigned by LLM using titles and nearby structural
          context alone, with no attention to section body text.
        </li>
      </ul>
    </section>
  );
}
