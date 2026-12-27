import { useState } from "react";
import type { StagedYearRow } from "@/lib/agreement-index-overview";
import { formatNumber } from "@/lib/format-utils";

interface AgreementsByYearProps {
  years: StagedYearRow[];
  loading: boolean;
  retry: () => void;
}

export function AgreementsByYear({ years, loading, retry }: AgreementsByYearProps) {
  const [selection, setSelection] = useState<number | null>(null);
  const index = selection == null ? years.length - 1 : Math.min(selection, years.length - 1);
  const selected = years[index];
  const peak = Math.max(1, ...years.map((row) => row.processed));

  return (
    <figure className="filings" aria-busy={loading}>
      <figcaption>
        <span>Agreements by year</span>
        {selected && (
          <output aria-live="off">
            {selected.year} &nbsp;·&nbsp; {formatNumber(selected.processed)}
          </output>
        )}
      </figcaption>
      {selected ? (
        <>
          <div className="filing-bars">
            {years.map(({ year, processed }, i) => (
              <span
                key={year}
                aria-hidden="true"
                data-selected={i === index}
                style={{ height: `${(processed * 100) / peak}%` }}
              />
            ))}
            <input
              type="range"
              min={0}
              max={years.length - 1}
              value={index}
              aria-label="Agreements by year"
              aria-valuetext={`${selected.year}, ${formatNumber(selected.processed)} agreements`}
              onChange={(event) => setSelection(event.target.valueAsNumber)}
              onPointerMove={(event) => {
                if (event.pointerType !== "mouse" || event.buttons) return;
                const { x, width } = event.currentTarget.getBoundingClientRect();
                const position = Math.floor(((event.clientX - x) / width) * years.length);
                setSelection(Math.max(0, Math.min(position, years.length - 1)));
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
          {loading ? "Loading agreements…" : (
            <p>Yearly counts are unavailable. <button onClick={retry}>Try again</button></p>
          )}
        </div>
      )}
    </figure>
  );
}
