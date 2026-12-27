import { SectionHeader } from "@/components/SectionHeader";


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
      "We use machine learning to classify sections into a specific section taxonomy, making it effortless to query specific section types across thousands of deals.",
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
      <SectionHeader id="overview-heading" title="Overview" />
      <p className="prose-copy">
        Pandects sources agreements from the SEC's EDGAR database, then
        runs each agreement through a purpose-built pipeline that turns
        text and messy HTML into clean, taxonomized XML. Conceptually, our
        pipeline solves several distinct problems.
      </p>
      <div className="border-y border-border">
        <div
          aria-hidden="true"
          className="hidden gap-6 border-b border-border py-3 text-sm font-medium md:grid md:grid-cols-2"
        >
          <span className="text-muted-foreground">The Status Quo</span>
          <span className="text-primary">The Pandects Standard</span>
        </div>
        <ol
          role="list"
          className="divide-y divide-border"
          aria-label="Status quo versus Pandects standard comparisons"
        >
          {COMPARISON_ROWS.map((row) => (
            <li key={row.problem} className="grid gap-3 py-5 text-sm md:grid-cols-2 md:gap-6">
              <div>
                <div className="mb-1 text-xs text-muted-foreground md:sr-only">
                  The Status Quo
                </div>
                <div className="text-base font-[550] tracking-tight">{row.problem}</div>
                <p className="mt-1 leading-relaxed text-muted-foreground">{row.problemDetail}</p>
              </div>
              <div>
                <div className="mb-1 text-xs text-primary md:sr-only">
                  The Pandects Standard
                </div>
                <div className="text-base font-[550] tracking-tight text-primary">{row.solution}</div>
                <p className="mt-1 leading-relaxed prose-copy">{row.solutionDetail}</p>
              </div>
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}
