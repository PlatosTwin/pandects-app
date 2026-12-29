import { useMemo } from "react";
import { Link } from "react-router-dom";
import {
  parseFilingParagraph,
  quoteRanges,
  exampleHref,
  splitAtRanges,
  splitReferences,
  type FilingRun,
  type Range,
  type ExampleTopic,
  type SectionXml,
} from "@/lib/example-agreement";

function Marked({ text, ranges, offset }: { text: string; ranges: Range[]; offset?: number }) {
  return splitAtRanges(text, ranges, offset).map((part, i) =>
    part.marked ? <mark key={i}>{part.text}</mark> : part.text,
  );
}

/** The section as clean paragraphs, with links to the sections it cites. */
export function SectionProse({ xml, topic }: { xml: SectionXml; topic: ExampleTopic }) {
  return xml.children
    .filter(([tag]) => tag === "text")
    .map(([, text], i) => {
      const ranges = quoteRanges(text, topic.quotes);
      return (
        <p key={i} className="example-prose">
          {splitReferences(text).map((part) => {
            const words = <Marked key={part.offset} text={part.text} ranges={ranges} offset={part.offset} />;
            return part.sectionUuid ? (
              <Link key={part.offset} to={exampleHref(part.sectionUuid)}>{words}</Link>
            ) : words;
          })}
        </p>
      );
    });
}

function XmlRow({ tag, value, topic }: { tag: string; value: string; topic: ExampleTopic }) {
  return (
    <div className="xml-row xml-child">
      <span className="xml-tag">{`<${tag}>`}</span>
      <Marked text={value} ranges={quoteRanges(value, topic.quotes)} />
      <span className="xml-tag">{`</${tag}>`}</span>
    </div>
  );
}

/** The section's XML element as the API and the database hold it. */
export function SectionXmlSource({ xml, topic }: { xml: SectionXml; topic: ExampleTopic }) {
  return (
    <>
      <div className="xml-row">
        <span className="xml-tag">{"<section"}</span>
        {xml.attributes.map(([name, value]) => {
          // Single quotes keep the JSON list of topic ids readable, and are equally valid XML.
          const quote = value.includes('"') ? "'" : '"';
          return (
            <span key={name}>
              {" "}
              <span className="xml-name">{name}=</span>
              {quote}
              <Marked text={value} ranges={quoteRanges(value, [`"${topic.id}"`])} />
              {quote}
            </span>
          );
        })}
        <span className="xml-tag">{">"}</span>
      </div>
      {xml.children.map(([tag, value], i) => (
        <XmlRow key={i} tag={tag} value={value} topic={topic} />
      ))}
      <div className="xml-row"><span className="xml-tag">{"</section>"}</span></div>
    </>
  );
}

function Run({ run, ranges }: { run: FilingRun; ranges: Range[] }) {
  let words = <Marked text={run.text} ranges={ranges} offset={run.offset} />;
  if (run.italic) words = <i>{words}</i>;
  if (run.bold) words = <b>{words}</b>;
  return run.underline ? <u>{words}</u> : words;
}

/** The section as it looks in the SEC filing, page numbers included. */
export function FilingPage({ filing, topic }: { filing: (string | null)[]; topic: ExampleTopic }) {
  // Choosing a topic only moves the marks, so parse each section once.
  const paragraphs = useMemo(
    () => filing.map((html) => (html === null ? null : parseFilingParagraph(html))),
    [filing],
  );
  return paragraphs.map((paragraph, i) => {
    if (!paragraph) return <hr key={i} aria-hidden="true" />;
    const { text, runs, centered, ...style } = paragraph;
    const ranges = quoteRanges(text, topic.quotes);
    return (
      <p key={i} style={{ ...style, textAlign: centered ? "center" : undefined }}>
        {runs.map((run) => <Run key={run.offset} run={run} ranges={ranges} />)}
      </p>
    );
  });
}

/** The HTML the filer sent to the SEC. */
export function FilingSource({ filing }: { filing: (string | null)[] }) {
  return filing.filter((html) => html !== null).map((html, i) => (
    <div key={i} className="html-paragraph">
      {html.split(/(<[^>]+>)/).map((part, j) =>
        part.startsWith("<") ? <span key={j} className="xml-tag">{part}</span> : part,
      )}
    </div>
  ));
}
