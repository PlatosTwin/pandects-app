import { useState } from "react";

interface ChartDataTableProps {
  id?: string;
  summary: string;
  caption: string;
  columns: readonly string[];
  rows: readonly { label: string | number; values: readonly (string | null)[] }[];
  /** Keep published figures available in the static page before hydration. */
  prerender?: boolean;
}

export function ChartDataTable({ id, summary, caption, columns, rows, prerender }: ChartDataTableProps) {
  const [open, setOpen] = useState(false);
  return (
    <details className="min-w-0 text-sm" onToggle={event => setOpen(event.currentTarget.open)}>
      <summary id={id} className="w-fit cursor-pointer rounded-sm py-3 font-medium text-primary focus-visible:ring-2 focus-visible:ring-ring">
        {summary}
      </summary>
      {(prerender || open) && (
        <div
          role="region"
          aria-label={caption}
          tabIndex={0}
          className="max-h-[60dvh] overflow-auto overscroll-x-contain border-y focus-visible:ring-2 focus-visible:ring-ring"
        >
          <table className="w-full text-right tabular-nums [&_td]:px-3 [&_td]:py-2 [&_th]:bg-background [&_th]:px-3 [&_th]:py-2 [&_th]:font-medium">
            <caption className="sr-only">{caption}</caption>
            <thead className="sticky top-0 z-10 text-muted-foreground">
              <tr>
                {columns.map((column, index) => (
                  <th key={index} scope="col" className="first:sticky first:left-0 first:text-left">{column}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map(({ label, values }) => (
                <tr key={label} className="border-t">
                  <th scope="row" className="sticky left-0 text-left">{label}</th>
                  {values.map((value, index) => (
                    <td key={index}>
                      {value ?? <><span aria-hidden="true">—</span><span className="sr-only">Unavailable</span></>}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </details>
  );
}
