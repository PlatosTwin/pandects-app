import {
  ArrowRight,
  Cpu,
  LineChart,
  ListTree,
  Search,
  Shield,
  Tags,
} from "lucide-react";
import type { LucideIcon, LucideProps } from "lucide-react";
import { forwardRef } from "react";
import { FactCard } from "@/components/FactCard";
import { useHydrated } from "@/hooks/use-hydrated";
import { CodeBlock } from "@/components/ui/code-block";
import { ExternalLink } from "@/components/ui/external-link";
import { PageShell } from "@/components/PageShell";
import { SectionHeader } from "@/components/SectionHeader";
import { Skeleton } from "@/components/ui/skeleton";
import { useAgreementSummary } from "@/hooks/use-agreement-summary";
import { formatCount, formatDateValue } from "@/lib/format-utils";
import { DOCS_HOME_URL, GITHUB_URL } from "@/components/navigation-links";
import { Link } from "react-router-dom";

const ssrnUrl = "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6653778";
const pandectsBibtex = String.raw`@article{Bogdanov2026Pandects,
  author  = {Bogdanov, Nikita},
  title   = {Pandects: An Open-Source Database of Publicly Filed M\&A Agreements},
  journal = {SSRN Electronic Journal},
  year    = {2026},
  url     = {https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6653778}
}`;

/** Custom glyph, typed as a lucide icon so FactCard accepts it. */
const A11ySymbol: LucideIcon = forwardRef<SVGSVGElement, Omit<LucideProps, "ref">>(
  function A11ySymbol(props, ref) {
    return (
      <svg
        ref={ref}
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
        {...props}
      >
        <circle cx="12" cy="12" r="9" />
        <circle cx="12" cy="7" r="1" />
        <path d="M7.5 10h9" />
        <path d="M12 10v3.5" />
        <path d="m9.5 18 2.5-4.5 2.5 4.5" />
      </svg>
    );
  },
);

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

const helpAreas = [
  {
    icon: Shield,
    title: "Security hardening",
    description: "Including OAuth flow reviews.",
  },
  {
    icon: A11ySymbol,
    title: "Accessibility",
    description: "Keyboard, focus, contrast.",
  },
  {
    icon: Cpu,
    title: "ML model optimization",
    description: "Performance and quality.",
  },
];

const roadmapItems: {
  icon: LucideIcon;
  title: string;
  description?: string;
}[] = [
  {
    icon: Tags,
    title: "Taxonomize clauses broadly",
    description:
      "Not just tax — important clauses generally. Today we taxonomize sections, but a single section can contain multiple important clauses.",
  },
  {
    icon: Search,
    title: "Defined terms",
    description:
      "Identify them (including those in appendices) and make them searchable.",
  },
  {
    icon: LineChart,
    title: "'Is this market?'",
    description:
      "A specific UI surface to help practitioners answer market questions.",
  },
  {
    icon: ListTree,
    title: "Label every agreement with the section taxonomy",
  },
];

export default function About() {
  // The summary query is disabled during prerender, so render the loading
  // state on the server and on the first client paint.
  const hydrated = useHydrated();
  const {
    summary,
    isLoading: summaryQueryLoading,
    error: summaryError,
  } = useAgreementSummary();
  const summaryLoading = !hydrated || summaryQueryLoading;
  const latestFilingDate =
    summary?.latest_filing_date && !summaryError
      ? formatDateValue(summary.latest_filing_date)
      : null;
  const coverageValue = latestFilingDate
    ? `Jan. 1, 2000 – ${latestFilingDate}`
    : "Since Jan. 1, 2000";

  const facts = [
    ["Coverage", coverageValue],
    ["Structure", "XML"],
    ["Access", "MCP, API, bulk, UI search"],
    ["Cadence", "Monthly refresh"],
  ];

  return (
    <PageShell layout="docs" title="About">
      <div className="w-full">
        <article>
          <section
            id="overview"
            className="scroll-mt-24"
            aria-labelledby="overview-heading"
          >
            <SectionHeader title="Overview" id="overview-heading" />

            <dl className="mt-4 grid gap-x-6 gap-y-2 border-y border-border py-4 text-sm sm:grid-cols-[1.15fr_1fr]">
              {facts.map(([label, value]) => (
                <div key={label} className="grid grid-cols-[5rem_1fr] items-baseline gap-2">
                  <dt className="text-muted-foreground">{label}</dt>
                  <dd className="font-medium tracking-tight">{value}</dd>
                </div>
              ))}
            </dl>

            <div className="mt-7 border-b border-border pb-6">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <h3 className="text-lg font-[550] tracking-tight">Agreement Index</h3>
                  <p className="mt-1 text-sm text-muted-foreground">
                    Browse the corpus by year, party, and processing status.
                  </p>
                </div>
                <Link
                  to="/agreement-index"
                  className="inline-flex min-h-9 items-center gap-2 rounded-sm text-sm font-medium text-primary underline-offset-4 hover:underline focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-ring"
                >
                  Browse the index
                  <ArrowRight className="size-4" aria-hidden="true" />
                </Link>
              </div>

              {!summaryError && (
                <dl
                  className="mt-5 grid gap-3 sm:grid-cols-3"
                  aria-busy={summaryLoading}
                  aria-live="polite"
                >
                  {corpusMetrics.map(({ key, label, detail }) => (
                    <div key={key} className="flex items-center justify-between gap-1 sm:flex-col-reverse sm:items-start">
                      <dt className="text-sm font-medium">
                        {label}
                        <span className="block text-xs font-normal text-muted-foreground">
                          {detail}
                        </span>
                      </dt>
                      <dd className={`text-2xl font-[550] tracking-[-0.04em] tabular-nums sm:text-3xl ${key === "processed_agreements" ? "text-vermilion" : "text-foreground"}`}>
                        {summaryLoading ? (
                          <>
                            <Skeleton className="h-8 w-24" />
                            <span className="sr-only">Loading {label}</span>
                          </>
                        ) : (
                          formatCount(
                            key === "processed_agreements"
                              ? (summary?.processed_agreements ?? summary?.agreements)
                              : summary?.[key],
                          )
                        )}
                      </dd>
                    </div>
                  ))}
                </dl>
              )}
            </div>

            <p className="prose-copy mt-6">
              Pandects is an <strong>open-source M&A research platform</strong>{" "}
              built to make it easier to browse and analyze sections across
              definitive merger agreements. Unlike other corpora, we update our
              database on a <strong>monthly basis</strong>, and make available
              not just EDGAR URLs or unprocessed HTML, but also{" "}
              <strong>XML</strong>, compiled with purpose-built ML and data
              orchestration pipelines. On top of exposing XML, we{" "}
              <strong>taxonomize</strong> sections into a comprehensive
              taxonomy (part of the agreements so far), and enrich each deal
              with detailed metadata.
            </p>
            <p className="prose-copy mt-4">
              While we expose a web-based search interface, the real power of
              the Pandects platform lies in the <strong>API </strong>and
              associated <strong>MCP server</strong>. By creating a free
              account, you gain access to unredacted XML and unlock higher rate
              limits for public endpoints, putting Pandects data at your
              fingertips. An account also provides access to the MCP server,
              enabling you to tackle research questions by partnering with an AI
              research agent of your choice. To aid adoption of both the API and
              MCP server, we've put together a small collection of{" "}
              <ExternalLink
                href={`${GITHUB_URL}/tree/main/examples`}
                className="underline underline-offset-2"
              >
                Jupyter Notebook examples
              </ExternalLink>{" "}
              as well as built out a{" "}
              <ExternalLink
                href={DOCS_HOME_URL}
                className="underline underline-offset-2"
              >
                documentation site
              </ExternalLink>
              . Finally, for more control, users may elect to{" "}
              <Link to="/bulk-data" className="underline underline-offset-2">
                bulk download
              </Link>{" "}
              a copy of the complete database.
            </p>
            <p className="mt-4 prose-copy">
              Pandects takes its name from Emperor Justinian’s sixth-century
              compendium, the <em>Pandects</em>, which gathered centuries of
              legal writing into a single digest.
            </p>
          </section>

          <section
            id="contributing"
            className="scroll-mt-24 pt-12"
            aria-labelledby="contributing-heading"
          >
            <SectionHeader title="Contributing" id="contributing-heading" />

            <p className="prose-copy mt-6">
              This is an open-source project, and contributions are welcome. See
              the{" "}
              <ExternalLink
                href={GITHUB_URL}
                className="underline underline-offset-2"
              >
                GitHub repository
              </ExternalLink>{" "}
              for details.
            </p>

            <h3 className="mt-8 text-lg font-[550] tracking-tight">
              Where help is most welcome
            </h3>
            <div className="mt-3 grid grid-cols-1 gap-x-6 sm:grid-cols-3">
              {helpAreas.map(({ icon, title, description }) => (
                <FactCard
                  key={title}
                  icon={icon}
                  title={title}
                  description={description}
                  titleAs="h4"
                />
              ))}
            </div>

            <h3 className="mt-8 text-lg font-[550] tracking-tight">On the roadmap</h3>
            <div className="mt-3 grid grid-cols-1 gap-x-6 sm:grid-cols-2">
              {roadmapItems.map(({ icon, title, description }) => (
                <FactCard
                  key={title}
                  icon={icon}
                  title={title}
                  description={description}
                  titleAs="h4"
                />
              ))}
            </div>
          </section>

          <section
            id="credits"
            className="scroll-mt-24 pt-12"
            aria-labelledby="credits-heading"
          >
            <SectionHeader title="Credits" id="credits-heading" />

            <dl className="mt-6 grid grid-cols-1 sm:grid-cols-[160px_1fr] gap-x-6 gap-y-5">
              <dt className="text-sm font-medium text-muted-foreground">Advisors</dt>
              <dd className="text-sm text-foreground">
                Emiliano Catan (NYU Law); Alex Walker (NYU Law, tax taxonomy);
                Chris Sprigman (NYU Law).
              </dd>

              <dt className="text-sm font-medium text-muted-foreground">
                Institutional support
              </dt>
              <dd className="text-sm text-foreground">
                <ExternalLink
                  href="https://www.law.nyu.edu/leadershipprogram"
                  className="underline underline-offset-2"
                >
                  Jacobson Leadership Program in Law and Business
                </ExternalLink>
                ; NYU IT High Performance Computing.
              </dd>

              <dt className="text-sm font-medium text-muted-foreground">Inspiration</dt>
              <dd className="text-sm text-foreground">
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

              <dt className="text-sm font-medium text-muted-foreground">Prior work</dt>
              <dd className="text-sm text-foreground">
                Peter Adelson, Matthew Jennejohn, Julian Nyarko, Eric Talley —{" "}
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

              <dt className="text-sm font-medium text-muted-foreground">
                Technical assistance
              </dt>
              <dd className="text-sm text-foreground">
                Josh Carty (early help and brainstorming).
              </dd>
            </dl>
          </section>

          <section
            id="cite-pandects"
            className="scroll-mt-24 pt-12"
            aria-labelledby="cite-pandects-heading"
          >
            <SectionHeader title="Cite Pandects" id="cite-pandects-heading" />

            <p className="prose-copy mt-6">
              If you use Pandects in academic work, please cite:
            </p>
            <p className="prose-copy mt-3">
              Bogdanov, Nikita.{" "}
              <em>
                Pandects: An Open-Source Database of Publicly Filed M&amp;A
                Agreements
              </em>
              . 2026. Available at SSRN:{" "}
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
      </div>
    </PageShell>
  );
}
