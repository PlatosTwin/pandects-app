/**
 * Today as `2026-08-06` for a file name. This is the viewer's local date, not
 * the UTC one: a download at 6pm in Los Angeles belongs to that day, not to
 * tomorrow.
 *
 * `timeZone` defaults to the runtime zone, which is what the app wants. Tests
 * pass it explicitly so they never have to mutate `process.env.TZ`: that
 * assignment is a silent no-op inside a worker thread, since Node only wires
 * the timezone-cache invalidation to the setter on the main thread.
 */
export function localDateStamp(today: Date = new Date(), timeZone?: string): string {
  // en-CA formats as zero-padded YYYY-MM-DD.
  return new Intl.DateTimeFormat("en-CA", {
    timeZone,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  }).format(today);
}
