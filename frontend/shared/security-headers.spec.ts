import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { FRONTEND_SECURITY_HEADERS } from "./security-headers";

const nginxConf = fs.readFileSync(path.resolve(__dirname, "../nginx.conf"), "utf8");

// nginx.conf repeats each header in every location block that adds its own
// headers, so collect every `add_header <name> "<value>"` line.
function nginxHeaderValues(text: string, name: string): string[] {
  const pattern = new RegExp(`^\\s*add_header ${name} "([^"]*)" always;`, "gm");
  return [...text.matchAll(pattern)].map((match) => match[1]);
}

describe("security headers", () => {
  it("match every add_header line for the same header in nginx.conf", () => {
    for (const [name, value] of Object.entries(FRONTEND_SECURITY_HEADERS)) {
      const values = nginxHeaderValues(nginxConf, name);
      expect(values.length, name).toBeGreaterThan(0);
      expect(new Set(values), name).toEqual(new Set([value]));
    }
  });
});
