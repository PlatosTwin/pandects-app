import { type KeyboardEvent, useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight, ChevronLeft, ChevronRight } from "lucide-react";
import { Link } from "react-router-dom";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { trackEvent } from "@/lib/analytics";
import { formatNumber } from "@/lib/format-utils";
import { keys } from "@/lib/query-keys";
import { fetchExampleText, openingIndex, example, exampleCounts } from "@/lib/example-agreement";
import { cn } from "@/lib/utils";
import { FilingPage, FilingSource, SectionProse, SectionXmlSource } from "./SectionSheet";

type Format = "text" | "xml" | "page" | "html";

const FORMATS: { value: Format; label: string }[] = [
  { value: "text", label: "Text" },
  { value: "xml", label: "XML" },
  { value: "page", label: "SEC page" },
  { value: "html", label: "SEC HTML" },
];

const { sections } = example;

/** Steps through sections of the example agreement and shows each in four formats. */
export function ExampleViewer({ index, onIndex }: { index: number; onIndex: (index: number) => void }) {
  const [format, setFormat] = useState<Format>("text");
  const [topicIds, setTopicIds] = useState<Record<string, string>>({});
  // The opening section ships with the page. Fetch the rest at the first sign of use.
  const [wanted, setWanted] = useState(false);
  const sheetRef = useRef<HTMLDivElement>(null);
  // Null until a visitor changes something, so that loading leaves the scroll position alone.
  const seekQuote = useRef<boolean | null>(null);

  const text = useQuery({
    queryKey: keys.exampleAgreement,
    queryFn: ({ signal }) => fetchExampleText(signal),
    enabled: wanted,
    staleTime: Infinity,
  });

  const section = sections[index];
  const topicId = topicIds[section.number] ?? section.firstTopic;
  const topic = section.topics.find((item) => item.id === topicId) ?? section.topics[0];
  const loaded = text.data?.[section.number];
  const xml = loaded ?? (index === openingIndex ? example.openingText : undefined);
  const ready = format === "text" || format === "xml" ? Boolean(xml) : Boolean(loaded);
  const count = exampleCounts?.topics[topic.id];

  function step(by: number) {
    const next = (index + by + sections.length) % sections.length;
    seekQuote.current = false;
    setWanted(true);
    onIndex(next);
    trackEvent("landing_example_step", { section: sections[next].number });
  }

  function chooseFormat(next: Format) {
    seekQuote.current = true;
    setWanted(true);
    setFormat(next);
    trackEvent("landing_example_format", { format: next });
  }

  function chooseTopic(id: string) {
    seekQuote.current = true;
    setTopicIds((current) => ({ ...current, [section.number]: id }));
    // The raw HTML splits quotes across tags, so show the page that marks them.
    if (format === "html") setFormat("page");
  }

  function retry() {
    // The button goes away while the text loads. Keep the keyboard's place.
    sheetRef.current?.focus({ preventScroll: true });
    void text.refetch();
  }

  function onArrowKey(event: KeyboardEvent) {
    // Keys pressed on a link inside the text belong to the link.
    if (event.repeat || event.target !== event.currentTarget) return;
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if (event.key === "ArrowLeft") step(-1);
    else if (event.key === "ArrowRight") step(1);
    else return;
    event.preventDefault();
  }

  // A new section starts at the top. A new topic or format brings its quote into
  // view inside the sheet, without scrolling the page.
  useEffect(() => {
    const sheet = sheetRef.current;
    if (!sheet || seekQuote.current === null) return;
    sheet.scrollTop = 0;
    const mark = seekQuote.current ? sheet.querySelector(format === "xml" ? ".xml-child mark" : "mark") : null;
    if (!mark) return;
    const top = mark.getBoundingClientRect().top - sheet.getBoundingClientRect().top;
    if (top > sheet.clientHeight - 90) sheet.scrollTop = top - 90;
  }, [index, format, topic.id, ready]);

  return (
    <div
      className="example-viewer"
      role="group"
      aria-label="Sections of the example deal"
      onPointerEnter={() => setWanted(true)}
      onFocus={() => setWanted(true)}
    >
      <div className="example-toolbar">
        <div className="example-steps">
          <button type="button" aria-label="Previous section" onClick={() => step(-1)} onKeyDown={onArrowKey}>
            <ChevronLeft aria-hidden="true" />
          </button>
          <button type="button" aria-label="Next section" onClick={() => step(1)} onKeyDown={onArrowKey}>
            <ChevronRight aria-hidden="true" />
          </button>
        </div>
        <div className="example-heading" aria-live="polite">
          <h3 title={section.title}><span>§{section.number}</span> {section.title}</h3>
          <p>Article {section.article} · {index + 1} of {sections.length} example sections</p>
        </div>
        <SegmentedControl<Format>
          value={format}
          onValueChange={chooseFormat}
          options={FORMATS}
          aria-label="Section format"
          className="example-formats"
        />
      </div>

      <div className="example-body">
        <div className="example-topics">
          <h4 id="example-topics-title">Topics</h4>
          <ul aria-labelledby="example-topics-title">
            {section.topics.map((item) => (
              <li key={item.id}>
                <button type="button" aria-pressed={item === topic} onClick={() => chooseTopic(item.id)}>
                  <span>{item.label}</span>
                </button>
              </li>
            ))}
          </ul>
          <Link to={`/search?mode=transactions&standard_id=${encodeURIComponent(topic.id)}`}>
            {count ? `${formatNumber(count)} agreements with this topic` : "Agreements with this topic"}{" "}
            <ArrowRight aria-hidden="true" />
          </Link>
        </div>

        {/* Left and right have no other use in this vertical scroll area. */}
        {/* eslint-disable-next-line jsx-a11y/no-noninteractive-element-interactions */}
        <div
          ref={sheetRef}
          className={cn("example-sheet", (format === "xml" || format === "html") && "example-code font-mono", format === "page" && ready && "example-page")}
          role="region"
          aria-label={`Section ${section.number}, ${FORMATS.find((item) => item.value === format)?.label}`}
          aria-busy={!ready && !text.isError}
          tabIndex={0}
          onKeyDown={onArrowKey}
        >
          {ready && xml && format === "text" ? <SectionProse xml={xml} topic={topic} /> : null}
          {ready && xml && format === "xml" ? <SectionXmlSource xml={xml} topic={topic} /> : null}
          {loaded && format === "page" ? <FilingPage filing={loaded.filing} topic={topic} /> : null}
          {loaded && format === "html" ? <FilingSource filing={loaded.filing} /> : null}
          {ready ? null : text.isError ? (
            <p className="example-status font-sans" role="alert">
              This section could not load. <button type="button" onClick={retry}>Try again</button>
            </p>
          ) : (
            <p className="example-status font-sans" role="status">Loading section…</p>
          )}
        </div>
      </div>
    </div>
  );
}
