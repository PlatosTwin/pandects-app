import { type CSSProperties, useState } from "react";
import { Link } from "react-router-dom";
import type { StagedYearRow } from "@/lib/agreement-index-overview";
import { formatNumber } from "@/lib/format-utils";
import { ChartPanda } from "./panda/ChartPanda";

interface AgreementsByYearProps {
  years: Pick<StagedYearRow, "year" | "processed">[];
  index: number;
  total: number;
  onSelect: (index: number) => void;
  loading: boolean;
  retry: () => void;
}

export function AgreementsByYear({ years, index, total, onSelect, loading, retry }: AgreementsByYearProps) {
  // Hover previews an annual count without changing the chosen coverage.
  const [preview, setPreview] = useState<number | null>(null);
  const selected = years[index];
  const annual = preview === null ? selected : years[preview] ?? selected;
  const peak = Math.max(1, ...years.map((row) => row.processed));

  return (
    <figure className="filings" aria-labelledby="filings-title" aria-busy={loading}>
      <figcaption>
        <span id="filings-title">
          <Link to="/agreement-index">Agreements by year</Link>
        </span>
        {annual ? (
          <output aria-live="off">
            {formatNumber(annual.processed)} in {annual.year}
          </output>
        ) : loading && <span aria-hidden="true" className="landing-placeholder year-count" />}
      </figcaption>
      <ChartPanda ready={Boolean(selected)} />
      {loading && !selected ? (
        <>
          <div className="filing-bars" aria-hidden="true">
            {Array.from({ length: 27 }, (_, i) => <span key={i} className="landing-placeholder" />)}
          </div>
          <div className="filing-years" aria-hidden="true">
            <span className="landing-placeholder" />
            <span className="landing-placeholder" />
            <span className="landing-placeholder" />
          </div>
          <span className="sr-only">Loading agreements by year…</span>
        </>
      ) : selected ? (
        <>
          <div className="filing-bars">
            {years.map(({ year, processed }, i) => (
              <span
                key={year}
                aria-hidden="true"
                data-selected={i === index}
                data-later={i > index}
                data-preview={i === preview}
                style={{ height: `${(processed * 100) / peak}%` }}
              />
            ))}
            <input
              type="range"
              style={{ "--bar-count": years.length } as CSSProperties}
              min={0}
              max={years.length - 1}
              value={index}
              aria-label="Agreements by year"
              aria-valuetext={`${selected.year}, ${formatNumber(selected.processed)} agreements this year, ${formatNumber(total)} total`}
              onChange={(event) => {
                setPreview(null);
                onSelect(event.target.valueAsNumber);
              }}
              onPointerDown={() => setPreview(null)}
              onPointerLeave={() => setPreview(null)}
              onPointerMove={(event) => {
                if (event.pointerType !== "mouse" || event.buttons) return;
                const { x, width } = event.currentTarget.getBoundingClientRect();
                const position = Math.floor(((event.clientX - x) / width) * years.length);
                setPreview(Math.max(0, Math.min(position, years.length - 1)));
              }}
            />
          </div>
          <div className="filing-years" aria-hidden="true">
            <span>{years[0].year}</span>
            {years.length > 2 && <span>{years[Math.floor(years.length / 2)].year}</span>}
            {years.length > 1 && <span>{years[years.length - 1].year}</span>}
          </div>
        </>
      ) : (
        <div className="landing-status">
          <p>Yearly counts are unavailable. <button onClick={retry}>Try again</button></p>
        </div>
      )}
    </figure>
  );
}
