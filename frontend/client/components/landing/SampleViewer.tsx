import { type KeyboardEvent, useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ArrowRight, ChevronLeft, ChevronRight } from "lucide-react";
import { Link } from "react-router-dom";
import { SegmentedControl } from "@/components/ui/segmented-control";
import { trackEvent } from "@/lib/analytics";
import { formatNumber } from "@/lib/format-utils";
import { keys } from "@/lib/query-keys";
import { fetchSampleText, openingIndex, sample, sampleCounts } from "@/lib/sample-agreement";
import { cn } from "@/lib/utils";
import { FilingPage, FilingSource, SectionProse, SectionXmlSource } from "./SectionSheet";

type Format = "text" | "xml" | "page" | "html";

const FORMATS: { value: Format; label: string }[] = [
  { value: "text", label: "Text" },
  { value: "xml", label: "XML" },
  { value: "page", label: "SEC page" },
  { value: "html", label: "SEC HTML" },
];

const { sections } = sample;

/** Steps through sections of the sample agreement and shows each in four formats. */
export function SampleViewer({ index, onIndex }: { index: number; onIndex: (index: number) => void }) {
  const [format, setFormat] = useState<Format>("text");
  const [topicIds, setTopicIds] = useState<Record<string, string>>({});
  // The opening section ships with the page. Fetch the rest at the first sign of use.
  const [wanted, setWanted] = useState(false);
  const sheetRef = useRef<HTMLDivElement>(null);
  // Null until a visitor changes something, so that loading leaves the scroll position alone.
  const seekQuote = useRef<boolean | null>(null);

  const text = useQuery({
    queryKey: keys.sampleAgreement,
    queryFn: ({ signal }) => fetchSampleText(signal),
    enabled: wanted,
    staleTime: Infinity,
  });

  const section = sections[index];
  const topicId = topicIds[section.number] ?? section.firstTopic;
  const topic = section.topics.find((item) => item.id === topicId) ?? section.topics[0];
  const loaded = text.data?.[section.number];
  const xml = loaded ?? (index === openingIndex ? sample.openingText : undefined);
  const ready = format === "text" || format === "xml" ? Boolean(xml) : Boolean(loaded);
  const count = sampleCounts?.topics[topic.id];

  function step(by: number) {
    const next = (index + by + sections.length) % sections.length;
    seekQuote.current = false;
    setWanted(true);
    onIndex(next);
    trackEvent("landing_sample_step", { section: sections[next].number });
  }

  function chooseFormat(next: Format) {
    seekQuote.current = true;
    setWanted(true);
    setFormat(next);
    trackEvent("landing_sample_format", { format: next });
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
      className="sample-viewer"
      role="group"
      aria-label="Sections of the sample agreement"
      onPointerEnter={() => setWanted(true)}
      onFocus={() => setWanted(true)}
    >
      <div className="sample-toolbar">
        <div className="sample-steps">
          <button type="button" aria-label="Previous section" onClick={() => step(-1)} onKeyDown={onArrowKey}>
            <ChevronLeft aria-hidden="true" />
          </button>
          <button type="button" aria-label="Next section" onClick={() => step(1)} onKeyDown={onArrowKey}>
            <ChevronRight aria-hidden="true" />
          </button>
        </div>
        <div className="sample-heading" aria-live="polite">
          <h3><span>§{section.number}</span> {section.title}</h3>
          <p>Article {section.article} · {index + 1} of {sections.length} sample sections</p>
        </div>
        <SegmentedControl<Format>
          value={format}
          onValueChange={chooseFormat}
          options={FORMATS}
          aria-label="Section format"
          className="sample-formats"
        />
      </div>

      <div className="sample-body">
        <div className="sample-topics">
          <h4 id="sample-topics-title">Topics</h4>
          <ul aria-labelledby="sample-topics-title">
            {section.topics.map((item) => (
              <li key={item.id}>
                <button type="button" aria-pressed={item === topic} onClick={() => chooseTopic(item.id)}>
                  <span>{item.label}</span>
                </button>
              </li>
            ))}
          </ul>
          <Link to={`/search?standard_id=${encodeURIComponent(topic.id)}`}>
            {count ? `${formatNumber(count)} agreements with this topic` : "Agreements with this topic"}{" "}
            <ArrowRight aria-hidden="true" />
          </Link>
        </div>

        {/* Left and right have no other use in this vertical scroll area. */}
        {/* eslint-disable-next-line jsx-a11y/no-noninteractive-element-interactions */}
        <div
          ref={sheetRef}
          className={cn("sample-sheet", (format === "xml" || format === "html") && "sample-code font-mono", format === "page" && ready && "sample-page")}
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
            <p className="sample-status font-sans" role="alert">
              This section could not load. <button type="button" onClick={retry}>Try again</button>
            </p>
          ) : (
            <p className="sample-status font-sans" role="status">Loading section…</p>
          )}
        </div>
      </div>
    </div>
  );
}
