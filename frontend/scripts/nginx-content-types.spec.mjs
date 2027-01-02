import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

// The mime.types file of nginx has no entry for Markdown, YAML or the web
// manifest, and nginx names no charset unless the config asks for one.

const frontendRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const nginxConf = fs.readFileSync(path.join(frontendRoot, "nginx.conf"), "utf8");

// The entries of the stock mime.types that the files in public/ use.
const STOCK_TYPES = {
  ico: "image/x-icon",
  jpg: "image/jpeg",
  png: "image/png",
  svg: "image/svg+xml",
  txt: "text/plain",
  woff2: "font/woff2",
};

const added = Object.fromEntries(
  [...nginxConf.match(/^types \{\n([\s\S]*?)\n\}$/m)?.[1].matchAll(/^ {2}(\S+) (\S+);$/gm) ?? []].map(
    (match) => [match[2], match[1]],
  ),
);

describe("nginx.conf content types", () => {
  it("knows the type of every file in public/", () => {
    const names = fs
      .readdirSync(path.join(frontendRoot, "public"), { recursive: true, withFileTypes: true })
      .filter((entry) => entry.isFile() && !entry.name.startsWith("."))
      .map((entry) => entry.name);
    expect(names).toContain("openapi.yaml");
    for (const name of names) {
      const extension = name.split(".").pop();
      // The /sample/ location sets the type of its CSV files.
      if (extension === "csv") continue;
      expect({ ...STOCK_TYPES, ...added }, name).toHaveProperty(extension);
    }
    expect(added).toMatchObject({ md: "text/markdown", yaml: "application/yaml" });
  });

  it("compresses for a request that came through a proxy", () => {
    expect(nginxConf).toMatch(/^ {2}gzip_proxied any;$/m);
  });

  it("sends text files as UTF-8", () => {
    expect(nginxConf).toMatch(/^ {2}charset utf-8;$/m);
    const charsetTypes = nginxConf.match(/^ {2}charset_types ([^;]+);$/m)?.[1].split(" ") ?? [];
    expect(charsetTypes).toEqual(
      expect.arrayContaining(["text/plain", "text/markdown", "application/yaml"]),
    );
  });
});
