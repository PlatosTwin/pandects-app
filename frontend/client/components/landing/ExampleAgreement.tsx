import { useEffect, useRef, useState } from "react";
import { ArrowRight } from "lucide-react";
import { Link, useLocation, useNavigationType } from "react-router-dom";
import { openingIndex, example, exampleHref } from "@/lib/example-agreement";
import type { EntityKind } from "@shared/entities";
import { SourcedValue } from "@/components/deal-sources/SourcedValue";
import { EntityName } from "@/components/entity/EntityName";
import exampleSources from "@/data/example-agreement-sources.json";
import { sourcesFor } from "@/lib/deal-sources";
import { ExampleQueries } from "./ExampleQueries";
import { ExampleViewer } from "./ExampleViewer";
import "./ExampleAgreement.css";

/** The facts that name a company or law firm link to its profile. */
const entityKinds: Record<string, EntityKind> = {
  Target: "company",
  Acquirer: "company",
  "Target counsel": "firm",
  "Acquirer counsel": "firm",
};

/** Each fact, with the API fields whose sources it shows. */
const facts: [label: string, value: string, ...fields: string[]][] = [
  ["Target", "Splunk Inc."],
  ["Acquirer", "Cisco Systems, Inc."],
  ["Price", "$28.0 billion, all cash", "transaction_price_cash", "transaction_consideration"],
  ["Deal type", "Merger, public target", "target_type"],
  ["Announced", "Sep 21, 2023", "announce_date"],
  ["Closed", "Mar 18, 2024", "close_date"],
  ["Target counsel", "Skadden, Arps, Slate, Meagher & Flom"],
  ["Acquirer counsel", "Simpson Thacher & Bartlett"],
];

/** One real agreement, so a new visitor can see what the dataset holds. */
export default function ExampleAgreement() {
  const [index, setIndex] = useState(openingIndex);
  const { hash, key } = useLocation();
  const navigationType = useNavigationType();
  const ref = useRef<HTMLElement>(null);

  // The reader's link back to the example is a router link, which does not scroll
  // to anchors. The browser itself handles page loads, plain links and history.
  useEffect(() => {
    if (hash !== "#example" || navigationType !== "PUSH") return;
    ref.current?.scrollIntoView({ behavior: "instant" });
    ref.current?.focus({ preventScroll: true });
  }, [hash, key, navigationType]);

  return (
    <section ref={ref} id="example" tabIndex={-1} className="example" aria-labelledby="example-title">
      <div className="app-frame">
        <div className="example-title">
          <h2 id="example-title">Example deal: Cisco buys Splunk</h2>
          <Link to={exampleHref(example.sections[index].uuid)}>
            Open in the reader <ArrowRight aria-hidden="true" />
          </Link>
        </div>
        <div className="example-record">
          <dl className="example-facts">
            {facts.map(([label, value, ...fields]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>
                  <SourcedValue label={label} sources={sourcesFor(exampleSources, fields)}>
                    {entityKinds[label] ? <EntityName kind={entityKinds[label]} name={value} agreement={example.agreementUuid} /> : value}
                  </SourcedValue>
                </dd>
              </div>
            ))}
          </dl>
          <ExampleViewer index={index} onIndex={setIndex} />
        </div>
        <ExampleQueries />
      </div>
    </section>
  );
}
