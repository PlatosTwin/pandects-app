/**
 * True for control characters and backslashes. Browsers read `\` as `/` and drop
 * tabs and newlines, so `/\evil.test` and `/\t/evil.test` would leave the site.
 */
export function hasUnsafePathChar(value: string): boolean {
  for (let index = 0; index < value.length; index += 1) {
    const code = value.charCodeAt(index);
    if (code <= 0x1f || code === 0x7f || code === 0x5c) return true;
  }
  return false;
}
