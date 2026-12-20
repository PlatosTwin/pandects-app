import { Eyebrow } from "@/components/ui/eyebrow";

// Status quo vs. Pandects comparison, rendered as a two-column table.
const COMPARISON_ROWS: ReadonlyArray<{
  problem: string;
  problemDetail: string;
  solution: string;
  solutionDetail: string;
}> = [
  {
    problem: "No Scalable Filtering",
    problemDetail:
      "Finding definitive M&A agreements in EDGAR is like finding a needle in a haystack.",
    solution: "Automated Identification",
    solutionDetail:
      "We parse through Exhibit 2 and Exhibit 10 filings at scale and use machine learning to identify those that represent definitive merger agreements.",
  },
  {
    problem: "Messy HTML",
    problemDetail:
      "Existing datasets provide only links to raw SEC filings, forcing researchers to build their own parsers to extract text and identify articles and sections.",
    solution: "Clean, Normalized XML",
    solutionDetail:
      "We use machine learning to normalize every agreement into standardized XML, stripping away the HTML mess so researchers don't have to invent their own parsing logic.",
  },
  {
    problem: "A Sea of Sections",
    problemDetail:
      "Whether working with raw or structured text, it's challenging to classify sections at scale, and existing datasets don't offer taxonomies.",
    solution: "Rigorous Taxonomy",
    solutionDetail:
      "We use machine learning to classify every section into a specific section taxonomy, making it effortless to query specific section types across thousands of deals.",
  },
  {
    problem: "Missing Deal Context",
    problemDetail:
      "Structured text is of limited use without metadata on deal value, industry codes, and buyer types, and existing datasets don't provide this metadata.",
    solution: "LLM-Enriched Data",
    solutionDetail:
      "We use LLMs to extract and incorporate deal-specific context—including consideration amounts, NAICS codes, and PE involvement—directly into the dataset.",
  },
  {
    problem: "Static Snapshots",
    problemDetail:
      "Traditional legal corpora are frozen in time, losing relevance within a few years of publication.",
    solution: "Monthly Updates",
    solutionDetail:
      "Our pipeline runs every month, ensuring the Pandects dataset remains in sync with the latest market activity.",
  },
];

export function OverviewSection() {
  return (
    <section
      id="overview"
      className="scroll-mt-32 space-y-4"
      aria-labelledby="overview-heading"
    >
      <h2
        id="overview-heading"
        className="text-xl font-semibold tracking-tight text-foreground"
      >
        Overview
      </h2>
      <p className="prose-copy">
        Pandects sources agreements from the SEC's EDGAR database, then
        runs each agreement through a purpose-built pipeline that turns
        text and messy HTML into clean, taxonomized XML. Conceptually, our
        pipeline solves several distinct problems.
      </p>
      {/* One responsive list: numbered row cards, the status quo on the
          left and the Pandects answer on a success tint on the right;
          stacked with labels on phones. */}
      <div className="rounded-2xl border border-border bg-card shadow-raised p-3 sm:p-4">
        <div
          aria-hidden="true"
          className="hidden gap-3 border-b border-border px-3 pb-3 md:grid md:grid-cols-[1.5rem_1fr_1fr]"
        >
          <span />
          <Eyebrow>The Status Quo</Eyebrow>
          <Eyebrow className="px-3">The Pandects Standard</Eyebrow>
        </div>
        <ol
          role="list"
          className="space-y-3 pt-3"
          aria-label="Status quo versus Pandects standard comparisons"
        >
          {COMPARISON_ROWS.map((row, index) => (
            <li
              key={row.problem}
              className="grid gap-3 rounded-xl border border-border bg-background/60 p-3 text-sm md:grid-cols-[1.5rem_1fr_1fr]"
            >
              <span
                aria-hidden="true"
                className="hidden h-6 w-6 items-center justify-center rounded-full bg-muted text-xs font-semibold tabular-nums text-muted-foreground md:mt-2 md:flex"
              >
                {index + 1}
              </span>
              <div className="min-w-0 md:py-2.5">
                <Eyebrow className="mb-1 md:hidden" aria-hidden="true">
                  The Status Quo
                </Eyebrow>
                <span className="sr-only">Status quo: </span>
                <div className="font-semibold text-foreground">{row.problem}</div>
                <p className="mt-1 prose-copy">{row.problemDetail}</p>
              </div>
              <div className="min-w-0 rounded-lg bg-success/10 px-3 py-2.5">
                <Eyebrow className="mb-1 md:hidden" aria-hidden="true">
                  The Pandects Standard
                </Eyebrow>
                <span className="sr-only">Pandects standard: </span>
                <div className="font-semibold text-foreground">{row.solution}</div>
                <p className="mt-1 text-foreground">{row.solutionDetail}</p>
              </div>
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}
