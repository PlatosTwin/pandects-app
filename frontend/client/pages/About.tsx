import { ArrowRight } from "lucide-react";
import { Link } from "react-router-dom";
import { DocsTableOfContents } from "@/components/DocsTableOfContents";
import {
  DOCS_HOME_URL,
  DOCS_MCP_SETUP_URL,
  GITHUB_URL,
} from "@/components/navigation-links";
import { PageHeader } from "@/components/PageHeader";
import { PublishedFiguresNote, SlowFiguresNote } from "@/components/PublishedFiguresNote";
import { PageShell } from "@/components/PageShell";
import { SectionHeader } from "@/components/SectionHeader";
import { SplitIntro } from "@/components/SplitIntro";
import { CodeBlock } from "@/components/ui/code-block";
import { ExternalLink } from "@/components/ui/external-link";
import { Skeleton } from "@/components/ui/skeleton";
import { useAgreementSummary } from "@/hooks/use-agreement-summary";
import { published } from "@/lib/published-release";
import { formatCount, formatDateValue } from "@/lib/format-utils";
import { AboutBamboo } from "./LazyAboutBamboo";

const ssrnUrl = "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6653778";
const pandectsBibtex = String.raw`@article{Bogdanov2026Pandects,
  author  = {Bogdanov, Nikita},
  title   = {Pandects: An Open-Source Database of Publicly Filed M\&A Agreements},
  journal = {SSRN Electronic Journal},
  year    = {2026},
  url     = {https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6653778}
}`;

const contents = [
  { id: "overview", label: "Inside the database" },
  { id: "access", label: "Using the data" },
  { id: "contributing", label: "Contributing" },
  { id: "credits", label: "Credits" },
  { id: "cite-pandects", label: "Cite Pandects" },
];

const corpusMetrics = [
  {
    key: "processed_agreements",
    label: "Agreements",
    detail: "Processed and searchable",
  },
  {
    key: "sections",
    label: "Sections",
    detail: "Indexed",
  },
  {
    key: "pages",
    label: "Pages",
    detail: "Parsed",
  },
] as const;

export default function About() {
  const { summary: live, isLoading: pending, error } = useAgreementSummary();
  const summary = live ?? published?.summary;
  const summaryLoading = pending && !summary;
  const latestFilingDate =
    summary?.latest_filing_date
      ? formatDateValue(summary.latest_filing_date)
      : null;
  const coverageValue = latestFilingDate
    ? `Jan 01, 2000 – ${latestFilingDate}`
    : "Since Jan 01, 2000";

  const facts = [
    ["Coverage", coverageValue],
    ["Updates", "Monthly"],
    ["Format", "XML"],
    ["Access", "MCP, REST API, bulk data, web search"],
  ];

  return (
    <>
      <AboutBamboo />
      <SplitIntro>
        <div>
          <PageHeader
            title="About"
            description="Pandects is an open-source database of M&A agreements filed with the SEC. It brings together agreement text, deal terms, and counsel."
          />
          <dl className="grid gap-2 text-sm">
            {facts.map(([label, value]) => (
              <div
                key={label}
                className="grid grid-cols-[5rem_1fr] items-baseline gap-2"
              >
                <dt className="text-muted-foreground">{label}</dt>
                <dd className="font-medium tracking-tight">{value}</dd>
              </div>
            ))}
          </dl>
        </div>
        <div>
          <dl
            className="divide-y divide-border"
            aria-busy={summaryLoading}
            aria-live="polite"
          >
            {corpusMetrics.map(({ key, label, detail }) => {
              const count = summary?.[key];
              return (
                <div
                  key={key}
                  className="flex flex-wrap items-center justify-between gap-3 py-3"
                >
                  <dt className="min-w-0 font-medium tracking-tight">
                    {label}
                    <span className="block text-sm font-normal text-muted-foreground">
                      {detail}
                    </span>
                  </dt>
                  <dd>
                    {summaryLoading ? (
                      <>
                        <Skeleton className="h-8 w-24" />
                        <span className="sr-only">Loading {label}</span>
                      </>
                    ) : count == null ? (
                      <span className="text-sm text-muted-foreground">
                        Unavailable
                      </span>
                    ) : (
                      <span
                        className={`text-2xl font-[550] tracking-[-0.04em] tabular-nums sm:text-3xl ${key === "processed_agreements" ? "text-vermilion" : "text-foreground"}`}
                      >
                        {formatCount(count)}
                      </span>
                    )}
                  </dd>
                </div>
              );
            })}
          </dl>
          {error && summary && !live && <div className="pb-3"><PublishedFiguresNote /></div>}
          <SlowFiguresNote parts={[!error && summary && !live && "figures"]} />
          <Link
            to="/agreement-index"
            className="group flex items-center justify-between gap-3 border-t border-border py-3 text-primary focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
          >
            <span>
              <span className="font-medium tracking-tight underline-offset-4 group-hover:underline">
                Agreement index
              </span>
              <span className="block text-sm text-muted-foreground">
                Browse by filing year, deal type, or processing status.
              </span>
            </span>
            <ArrowRight className="size-5 shrink-0" aria-hidden="true" />
          </Link>
        </div>
      </SplitIntro>

      <PageShell layout="docs" toc={<DocsTableOfContents items={contents} />}>
        <article className="space-y-12 leading-relaxed">
          <section
            id="overview"
            className="scroll-mt-24"
            aria-labelledby="overview-heading"
          >
            <SectionHeader title="Inside the database" id="overview-heading" />
            <p className="prose-copy mt-4">
              We use machine learning and custom data pipelines to convert
              definitive merger agreements from SEC filings into structured
              XML. We add deal metadata and link back to the original filings
              on EDGAR.
            </p>
            <p className="prose-copy mt-4">
              To help you compare sections across agreements, we classify
              them by topic. The section taxonomy currently covers part of
              the database.
            </p>
          </section>

          <section
            id="access"
            className="scroll-mt-24"
            aria-labelledby="access-heading"
          >
            <SectionHeader title="Using the data" id="access-heading" />
            <p className="prose-copy mt-4">
              Connect your AI research assistant through{" "}
              <ExternalLink
                href={DOCS_MCP_SETUP_URL}
                className="underline underline-offset-2"
              >
                MCP
              </ExternalLink>
              , query deals and sections with the{" "}
              <ExternalLink
                href={DOCS_HOME_URL}
                className="underline underline-offset-2"
              >
                REST API
              </ExternalLink>
              , or{" "}
              <Link to="/bulk-data" className="underline underline-offset-2">
                download the complete database
              </Link>
              . You can also search agreements in your browser.
            </p>
            <p className="prose-copy mt-4">
              A free account gives you access to the MCP server, unredacted
              XML, and higher rate limits on public endpoints. Try our{" "}
              <ExternalLink
                href={`${GITHUB_URL}/tree/main/examples`}
                className="underline underline-offset-2"
              >
                Jupyter Notebook examples
              </ExternalLink>{" "}
              to get started.
            </p>
          </section>

          <section
            id="contributing"
            className="scroll-mt-24"
            aria-labelledby="contributing-heading"
          >
            <SectionHeader title="Contributing" id="contributing-heading" />
            <p className="prose-copy mt-4">
              <Link to="/feedback" className="underline underline-offset-2">
                Send feedback
              </Link>{" "}
              to report a data error or suggest an improvement.{" "}
              <Link to="/support" className="underline underline-offset-2">
                Support Pandects
              </Link>{" "}
              to help cover hosting and data processing costs.
            </p>
            <p className="prose-copy mt-4">
              You can also contribute on{" "}
              <ExternalLink
                href={GITHUB_URL}
                className="underline underline-offset-2"
              >
                GitHub
              </ExternalLink>
              . We need help with security reviews, including our OAuth flows.
              We also welcome improvements to keyboard navigation, focus,
              contrast, and the speed and accuracy of our models.
            </p>
            <h3 className="mt-6 text-lg font-[550] tracking-tight">On the roadmap</h3>
            <ul className="prose-copy mt-3 list-disc space-y-2 pl-5">
              <li>Apply the section taxonomy to every agreement.</li>
              <li>
                Extend clause classification beyond tax provisions. A single
                section can contain several distinct clauses.
              </li>
              <li>
                Make defined terms searchable, including those in appendices.
              </li>
            </ul>
          </section>

          <section
            id="credits"
            className="scroll-mt-24"
            aria-labelledby="credits-heading"
          >
            <SectionHeader title="Credits" id="credits-heading" />

            <dl className="mt-4 space-y-5 text-sm">
              <div className="grid gap-x-6 gap-y-1 sm:grid-cols-[160px_1fr]">
                <dt className="font-medium text-muted-foreground">Advisors</dt>
                <dd>
                  Emiliano Catan (NYU Law), Alex Walker (NYU Law, tax taxonomy),
                  and Chris Sprigman (NYU Law).
                </dd>
              </div>
              <div className="grid gap-x-6 gap-y-1 sm:grid-cols-[160px_1fr]">
                <dt className="font-medium text-muted-foreground">
                  Institutional support
                </dt>
                <dd>
                  <ExternalLink
                    href="https://www.law.nyu.edu/leadershipprogram"
                    className="underline underline-offset-2"
                  >
                    Jacobson Leadership Program in Law and Business
                  </ExternalLink>{" "}
                  and NYU IT High Performance Computing.
                </dd>
              </div>
              <div className="grid gap-x-6 gap-y-1 sm:grid-cols-[160px_1fr]">
                <dt className="font-medium text-muted-foreground">Inspiration</dt>
                <dd>
                  Site concept and design borrow from{" "}
                  <ExternalLink
                    href="https://case.law"
                    className="underline underline-offset-2"
                  >
                    Caselaw Access Project
                  </ExternalLink>
                  , a product of the{" "}
                  <ExternalLink
                    href="https://lil.law.harvard.edu/"
                    className="underline underline-offset-2"
                  >
                    Library Innovation Lab
                  </ExternalLink>{" "}
                  (LIL) at Harvard Law. Jack Cushman at LIL provided early
                  guidance.
                </dd>
              </div>
              <div className="grid gap-x-6 gap-y-1 sm:grid-cols-[160px_1fr]">
                <dt className="font-medium text-muted-foreground">Prior work</dt>
                <dd>
                  Peter Adelson, Matthew Jennejohn, Julian Nyarko, and Eric
                  Talley,{" "}
                  <ExternalLink
                    href="https://onlinelibrary.wiley.com/doi/abs/10.1111/jels.12410"
                    className="underline underline-offset-2"
                  >
                    <em>
                      Introducing a New Corpus of Definitive M&A Agreements,
                      2000–2020
                    </em>
                  </ExternalLink>
                  .{" "}
                  <ExternalLink
                    href="https://github.com/padelson/dma_corpus/tree/main"
                    className="underline underline-offset-2"
                  >
                    DMA corpus repository
                  </ExternalLink>
                  .
                </dd>
              </div>
              <div className="grid gap-x-6 gap-y-1 sm:grid-cols-[160px_1fr]">
                <dt className="font-medium text-muted-foreground">
                  Technical assistance
                </dt>
                <dd>
                  Josh Carty (early help and brainstorming).
                </dd>
              </div>
              <div className="grid gap-x-6 gap-y-1 sm:grid-cols-[160px_1fr]">
                <dt className="font-medium text-muted-foreground">Name</dt>
                <dd>
                  Pandects takes its name from Emperor Justinian’s sixth-century{" "}
                  <em>Pandects</em>, a digest of centuries of legal writing.
                </dd>
              </div>
            </dl>
          </section>

          <section
            id="cite-pandects"
            className="scroll-mt-24"
            aria-labelledby="cite-pandects-heading"
          >
            <SectionHeader title="Cite Pandects" id="cite-pandects-heading" />

            <p className="prose-copy mt-6">
              If you use Pandects in academic work, please cite this paper.
            </p>
            <p className="prose-copy mt-3">
              Bogdanov, Nikita.{" "}
              <em>
                Pandects: An Open-Source Database of Publicly Filed M&amp;A
                Agreements
              </em>
              . 2026. Available on SSRN at{" "}
              <ExternalLink
                href={ssrnUrl}
                className="wrap-anywhere underline underline-offset-2"
              >
                {ssrnUrl}
              </ExternalLink>
              .
            </p>
            <CodeBlock
              className="mt-4"
              code={pandectsBibtex}
              label="BibTeX"
              copyLabel="Copy BibTeX citation"
            />
          </section>
        </article>
      </PageShell>
    </>
  );
}
