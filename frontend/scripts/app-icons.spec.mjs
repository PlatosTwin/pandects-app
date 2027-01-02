import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

const read = (file) => readFileSync(new URL(`../${file}`, import.meta.url));

/** The sizes inside an icon file, from its PNG header or its ICO directory. */
function sizesOf(bytes) {
  if (bytes.subarray(1, 4).toString() === "PNG") return [`${bytes.readUInt32BE(16)}x${bytes.readUInt32BE(20)}`];
  return Array.from({ length: bytes.readUInt16LE(4) }, (_, i) =>
    `${bytes[6 + 16 * i] || 256}x${bytes[7 + 16 * i] || 256}`);
}

describe("app icons", () => {
  it("declares only sizes that the manifest's files have", () => {
    const { icons } = JSON.parse(read("public/site.webmanifest"));
    for (const { src, sizes } of icons) {
      expect(sizesOf(read(`public${src}`)).sort(), src).toEqual(sizes.split(" ").sort());
    }
    expect(icons.map(({ sizes }) => sizes)).toEqual(expect.arrayContaining(["192x192", "512x512"]));
  });

  it("gives Home Screens a 180 px PNG", () => {
    const links = [...read("index.html").toString().matchAll(/<link rel="apple-touch-icon"[^>]*>/g)];
    expect(links.map(([tag]) => tag)).toEqual(['<link rel="apple-touch-icon" href="/apple-touch-icon.png" />']);
    expect(sizesOf(read("public/apple-touch-icon.png"))).toEqual(["180x180"]);
  });
});
