import { memo, type ReactNode } from "react";
import * as Tabs from "@radix-ui/react-tabs";
import { ArrowDownToLine, ArrowRight, Braces, type LucideIcon, Plug } from "lucide-react";
import { EntityName } from "@/components/entity/EntityName";
import { Link } from "react-router-dom";
import { DOCS_HOME_URL, DOCS_MCP_SETUP_URL } from "@/components/navigation-links";
import { CodeBlock } from "@/components/ui/code-block";
import { CopyButton } from "@/components/ui/copy-button";
import { ExternalLink } from "@/components/ui/external-link";
import { trackEvent } from "@/lib/analytics";
import { exampleCounts, exampleHref, exampleMatches } from "@/lib/example-agreement";

const PROMPT =
  "Use Pandects to find the five largest agreements filed in 2023 that have a target termination fee. Give me the parties, the price, and a link to the section.";

const CURL = String.raw`curl -G https://api.pandects.org/v1/search/agreements \
  -d standard_id=ma.termination.fee.target \
  -d year=2023 \
  -d sort_by=value \
  -d page_size=5`;

const SQL = `SELECT target, acquirer, transaction_price_total,
  MIN(section_title) AS section
FROM latest_sections_search
JOIN latest_sections_search_standard_ids USING (section_uuid)
WHERE standard_id = 'ma.termination.fee.target'
  AND YEAR(filing_date) = 2023
GROUP BY target, acquirer, transaction_price_total
ORDER BY transaction_price_total DESC
LIMIT 5;`;

const KEYWORDS = /^(?:SELECT|FROM|JOIN|USING|WHERE|AND|YEAR|GROUP BY|MIN|AS|ORDER BY|DESC|LIMIT|curl)$/;

/** Colors keywords and the topic id. The words themselves are unchanged. */
function highlight(code: string): ReactNode[] {
  return code
    .split(/(\b(?:SELECT|FROM|JOIN|USING|WHERE|AND|YEAR|GROUP BY|MIN|AS|ORDER BY|DESC|LIMIT|curl)\b|'?ma\.termination\.fee\.target'?)/)
    .map((part, i) => {
      if (KEYWORDS.test(part)) return <span key={i} className="text-primary">{part}</span>;
      return part.includes("ma.termination") ? <span key={i} className="text-vermilion">{part}</span> : part;
    });
}

const flushBlock = "rounded-none border-0 bg-transparent shadow-none";

const ways: {
  id: string;
  icon: LucideIcon;
  title: string;
  description: string;
  request: ReactNode;
  link: ReactNode;
}[] = [
  {
    id: "mcp",
    icon: Plug,
    title: "Ask Claude or ChatGPT",
    description: "In plain English, through MCP",
    request: (
      <div className="example-prompt">
        <p>{PROMPT}</p>
        <CopyButton value={PROMPT} label="Copy prompt" />
      </div>
    ),
    link: <ExternalLink href={DOCS_MCP_SETUP_URL}>Connect via MCP</ExternalLink>,
  },
  {
    id: "api",
    icon: Braces,
    title: "Call the REST API",
    description: "This request needs no key",
    request: <CodeBlock code={CURL} highlighted={highlight(CURL)} copyLabel="Copy API request" className={flushBlock} />,
    link: <ExternalLink href={DOCS_HOME_URL}>Read the API guide</ExternalLink>,
  },
  {
    id: "sql",
    icon: ArrowDownToLine,
    title: "Query the database",
    description: "SQL on your own copy",
    request: <CodeBlock code={SQL} highlighted={highlight(SQL)} copyLabel="Copy SQL query" className={flushBlock} />,
    link: <Link to="/bulk-data">Download the database <ArrowRight aria-hidden="true" /></Link>,
  },
];

/** One question asked three ways, above the rows that the API and SQL return. */
export const ExampleQueries = memo(function ExampleQueries() {
  return (
    <Tabs.Root
      defaultValue="mcp"
      orientation="vertical"
      className="example-queries"
      onValueChange={(way) => trackEvent("landing_example_query", { way })}
    >
      <div>
        <h2 id="example-queries-title">Find termination fees in other deals</h2>
        <Tabs.List aria-labelledby="example-queries-title">
          {ways.map(({ id, icon: Icon, title, description }) => (
            <Tabs.Trigger key={id} value={id} className="data-access">
              <Icon aria-hidden="true" />
              <span>
                <strong>{title}</strong>
                <small>{description}</small>
              </span>
              <ArrowRight aria-hidden="true" />
            </Tabs.Trigger>
          ))}
        </Tabs.List>
      </div>
      <div className="example-answer">
        {ways.map(({ id, request, link }) => (
          <Tabs.Content key={id} value={id}>
            <div className="example-request">{request}</div>
            <p className="example-setup">{link}</p>
          </Tabs.Content>
        ))}
        <table>
          <caption>
            {exampleCounts ? `5 of ${exampleCounts.matches} matches for 2023` : "Matches for 2023"}
          </caption>
          <thead>
            <tr>
              <th scope="col">Target</th>
              <th scope="col">Acquirer</th>
              <th scope="col">Price</th>
              <th scope="col">Section</th>
            </tr>
          </thead>
          <tbody>
            {exampleMatches.map((match) => (
              <tr key={match.agreementUuid}>
                <th scope="row">
                  <Link to={exampleHref(match.sectionUuid, match.agreementUuid)}>{match.target}</Link>
                </th>
                <td>
                  <EntityName kind="company" name={match.acquirer} agreement={match.agreementUuid} />
                </td>
                <td>${(match.price / 1e9).toFixed(1)}B</td>
                <td>§{match.section}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Tabs.Root>
  );
});
