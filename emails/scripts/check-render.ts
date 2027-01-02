import { spawnSync } from 'node:child_process';
import { readdirSync } from 'node:fs';
import path from 'node:path';

// The template ids and prop names that backend/auth/email_runtime.py sends
// (backend/tests/test_email_template_props.py compares them). Every template file must appear here, so a new template gets a render check.
const CASES: Record<string, Record<string, string>> = {
  'account-exists': {
    LOGIN_URL: 'https://example.test/login',
    RESET_URL: 'https://example.test/reset-password',
    YEAR: '2001',
  },
  'security-notice': {
    // The text part writes headings in capitals.
    TITLE: 'CHECKTITLE',
    MESSAGE: 'Checkmessage',
    RESET_URL: 'https://example.test/reset-password',
    YEAR: '2001',
  },
  'verify-email': { VERIFY_URL: 'https://example.test/verify?token=check', YEAR: '2001' },
  'reset-password': { RESET_URL: 'https://example.test/reset?token=check', YEAR: '2001' },
  welcome: { NAME: 'Checkname', YEAR: '2001' },
};

const emailsDir = process.cwd();
const tsxBin = path.join(emailsDir, 'node_modules', '.bin', 'tsx');
const renderScript = path.join(emailsDir, 'scripts', 'render-template.ts');
const failures: string[] = [];

const templateIds = readdirSync(path.join(emailsDir, 'emails'))
  .filter((name) => name.endsWith('.tsx'))
  .map((name) => name.slice(0, -'.tsx'.length))
  .sort();
const caseIds = Object.keys(CASES).sort();
if (templateIds.join(',') !== caseIds.join(',')) {
  failures.push(`Templates [${templateIds.join(', ')}] do not match render cases [${caseIds.join(', ')}].`);
}

for (const templateId of caseIds) {
  const props = CASES[templateId];
  const failuresBefore = failures.length;
  const proc = spawnSync(tsxBin, [renderScript, templateId], {
    cwd: emailsDir,
    input: JSON.stringify(props),
    encoding: 'utf8',
  });
  if (proc.status !== 0) {
    failures.push(`${templateId}: render exited with ${proc.status}: ${proc.stderr.trim()}`);
    continue;
  }
  let rendered: { html?: unknown; text?: unknown };
  try {
    rendered = JSON.parse(proc.stdout) as { html?: unknown; text?: unknown };
  } catch {
    failures.push(`${templateId}: output is not JSON.`);
    continue;
  }
  const { html, text } = rendered;
  if (typeof html !== 'string' || !html.startsWith('<!DOCTYPE html')) {
    failures.push(`${templateId}: html is not an HTML document.`);
    continue;
  }
  if (typeof text !== 'string' || text.includes('<')) {
    failures.push(`${templateId}: text is not plain text.`);
    continue;
  }
  for (const [key, value] of Object.entries(props)) {
    for (const [part, body] of [['html', html], ['text', text]]) {
      if (!body.includes(value)) {
        failures.push(`${templateId}: ${part} does not contain the ${key} value.`);
      }
    }
  }
  if (failures.length === failuresBefore) {
    process.stdout.write(`ok ${templateId} (html ${html.length} characters, text ${text.length} characters)\n`);
  }
}

if (failures.length > 0) {
  process.stderr.write(`${failures.join('\n')}\n`);
  process.exit(1);
}
