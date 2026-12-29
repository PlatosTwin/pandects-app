import { useEffect, useRef, useState } from "react";
import { ArrowRight } from "lucide-react";
import { Link, useLocation } from "react-router-dom";
import { openingIndex, sample, sampleHref } from "@/lib/sample-agreement";
import { SampleQueries } from "./SampleQueries";
import { SampleViewer } from "./SampleViewer";
import "./SampleAgreement.css";

const facts = [
  ["Target", "Splunk Inc."],
  ["Acquirer", "Cisco Systems, Inc."],
  ["Price", "$28.0 billion, all cash"],
  ["Deal type", "Merger, public target"],
  ["Announced", "Sep 21, 2023"],
  ["Closed", "Mar 18, 2024"],
  ["Target counsel", "Skadden, Arps, Slate, Meagher & Flom"],
  ["Acquirer counsel", "Simpson Thacher & Bartlett"],
];

/** One real agreement, so a new visitor can see what the dataset holds. */
export default function SampleAgreement() {
  const [index, setIndex] = useState(openingIndex);
  const { hash } = useLocation();
  const ref = useRef<HTMLElement>(null);

  // The reader's back link returns here. The router does not scroll to anchors.
  useEffect(() => {
    if (hash === "#sample") ref.current?.scrollIntoView({ behavior: "instant" });
  }, [hash]);

  return (
    <section ref={ref} id="sample" className="sample" aria-labelledby="sample-title">
      <div className="app-frame">
        <div className="sample-title">
          <h2 id="sample-title">Sample agreement: Cisco buys Splunk</h2>
          <Link to={sampleHref(sample.sections[index].uuid)}>
            Open in the reader <ArrowRight aria-hidden="true" />
          </Link>
        </div>
        <dl className="sample-facts">
          {facts.map(([label, value]) => (
            <div key={label}>
              <dt>{label}</dt>
              <dd>{value}</dd>
            </div>
          ))}
        </dl>
        <SampleViewer index={index} onIndex={setIndex} />
        <SampleQueries />
      </div>
    </section>
  );
}
