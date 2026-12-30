import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { extractPolicies, validateConfigText } from "./validate-csp.mjs";

const HASHES = ["sha256-AAA=", "sha256-BBB="];
const GOOD_POLICY =
  "default-src 'self'; script-src 'self' 'sha256-AAA=' 'sha256-BBB='; object-src 'none'";

const NGINX = `server {
  set $csp_policy "${GOOD_POLICY}";
  add_header Content-Security-Policy $csp_policy always;
  location / {
    add_header Content-Security-Policy $csp_policy always;
  }
}
`;

describe("extractPolicies", () => {
  it("reads the policy from an nginx set $csp_policy line", () => {
    expect(extractPolicies(NGINX)).toEqual([GOOD_POLICY]);
  });
});

describe("validateConfigText", () => {
  it("passes an nginx config that has every hash", () => {
    expect(validateConfigText("nginx.conf", NGINX, HASHES)).toEqual([]);
  });

  it("fails an nginx config that is missing a hash", () => {
    const text = NGINX.replace(" 'sha256-BBB='", "");
    expect(validateConfigText("nginx.conf", text, HASHES)).toEqual([
      "nginx.conf: script-src missing sha256-BBB=",
    ]);
  });

  it("fails an nginx config that allows 'unsafe-inline' scripts", () => {
    const text = NGINX.replace("script-src 'self'", "script-src 'self' 'unsafe-inline'");
    expect(validateConfigText("nginx.conf", text, HASHES)).toEqual([
      "nginx.conf: script-src still contains 'unsafe-inline'",
    ]);
  });

  it("fails a config that has no policy", () => {
    expect(validateConfigText("nginx.conf", "server {}\n", HASHES)).toEqual([
      "nginx.conf: no Content-Security-Policy found",
    ]);
  });

  it("passes the real nginx.conf against the recorded hashes", () => {
    const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
    const text = fs.readFileSync(path.join(root, "nginx.conf"), "utf8");
    const { hashes } = JSON.parse(
      fs.readFileSync(path.join(root, "shared", "csp-script-hashes.generated.json"), "utf8"),
    );
    expect(extractPolicies(text)).toHaveLength(1);
    expect(validateConfigText("nginx.conf", text, hashes)).toEqual([]);
  });

  it("allows scripts, frames, styles, and fonts only from hosts that the site loads them from", () => {
    const text = fs.readFileSync(path.resolve(import.meta.dirname, "../nginx.conf"), "utf8");
    const hosts = (name) => {
      const rule = extractPolicies(text)[0].split(";").find((part) => part.trim().startsWith(`${name} `));
      return rule.match(/https:\S+/g) ?? [];
    };
    expect(hosts("script-src")).toEqual([
      "https://www.googletagmanager.com", // client/lib/analytics.ts
      "https://challenges.cloudflare.com", // client/components/auth/TurnstileWidget.tsx
      "https://static.cloudflareinsights.com", // Cloudflare adds it to each page
    ]);
    expect(hosts("frame-src")).toEqual(["https://challenges.cloudflare.com"]);
    expect(hosts("style-src")).toEqual([]);
    expect(hosts("font-src")).toEqual([]);
  });
});
