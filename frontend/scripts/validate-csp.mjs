// Fails the build if nginx.conf or netlify.toml ship a CSP that is missing any
// inline-script hash recorded in shared/csp-script-hashes.generated.json, or if
// they still allow `'unsafe-inline'` for script-src. This is the safety net
// that catches drift between the source HTML / route manifest and the prod
// CSP headers.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const repoRoot = path.resolve(__dirname, "..");
const manifestPath = path.join(repoRoot, "shared", "csp-script-hashes.generated.json");

const TARGETS = [
  { label: "nginx.conf", filePath: path.join(repoRoot, "nginx.conf") },
  { label: "netlify.toml", filePath: path.join(repoRoot, "netlify.toml") },
];

// netlify.toml writes the policy inline on the header line. nginx.conf stores
// it once in `set $csp_policy "..."` and its add_header lines name the variable.
const POLICY_PATTERNS = [
  /Content-Security-Policy[^\n]*?"([^"]+)"/g,
  /set \$csp_policy "([^"]+)"/g,
];

export function extractPolicies(text) {
  const policies = [];
  for (const pattern of POLICY_PATTERNS) {
    for (const match of text.matchAll(pattern)) {
      policies.push(match[1]);
    }
  }
  return policies;
}

export function validateConfigText(label, text, expectedHashes) {
  const errors = [];
  const policies = extractPolicies(text);
  if (policies.length === 0) {
    errors.push(`${label}: no Content-Security-Policy found`);
  }

  for (const policy of policies) {
    const scriptSrcMatch = policy.match(/script-src([^;]*)/);
    if (!scriptSrcMatch) {
      errors.push(`${label}: CSP is missing script-src directive`);
      continue;
    }
    const scriptSrc = scriptSrcMatch[1];

    if (/'unsafe-inline'/.test(scriptSrc)) {
      errors.push(`${label}: script-src still contains 'unsafe-inline'`);
    }

    for (const hash of expectedHashes) {
      if (!scriptSrc.includes(`'${hash}'`)) {
        errors.push(`${label}: script-src missing ${hash}`);
      }
    }
  }
  return errors;
}

function main() {
  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
  const expectedHashes = manifest.hashes;

  const errors = [];

  for (const { label, filePath } of TARGETS) {
    if (!fs.existsSync(filePath)) {
      errors.push(`${label}: file not found at ${filePath}`);
      continue;
    }
    const text = fs.readFileSync(filePath, "utf8");
    errors.push(...validateConfigText(label, text, expectedHashes));
  }

  if (errors.length > 0) {
    process.stderr.write("CSP validation failed:\n");
    for (const message of errors) {
      process.stderr.write(`  - ${message}\n`);
    }
    process.stderr.write(
      "\nRegenerate hashes with `node scripts/compute-csp-script-hashes.mjs` and update nginx.conf / netlify.toml.\n",
    );
    process.exit(1);
  }

  process.stdout.write(`CSP validation passed (${expectedHashes.length} script hashes present in ${TARGETS.length} files).\n`);
}

// Run only when called as a script, not when a test imports the functions.
// Compare real paths: import.meta.url is the real path, but argv[1] keeps a
// symlinked path, and a mismatch would skip the check and still exit 0.
if (
  process.argv[1] &&
  fs.realpathSync(process.argv[1]) === fs.realpathSync(__filename)
) {
  main();
}
