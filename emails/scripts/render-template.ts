import { readFileSync } from 'node:fs';
import React from 'react';
import { render } from '@react-email/render';
import { loadTemplate } from './load-template';

async function main(): Promise<void> {
  const templateId = process.argv[2];
  if (!templateId) {
    throw new Error('Missing template id.');
  }

  const raw = readFileSync(0, 'utf8');
  const props = raw.trim() ? (JSON.parse(raw) as Record<string, unknown>) : {};
  const Template = await loadTemplate(templateId);

  const element = React.createElement(Template, props);
  const html = await render(element);
  const text = await render(element, { plainText: true });
  process.stdout.write(JSON.stringify({ html, text }));
}

main().catch((error: unknown) => {
  const message = error instanceof Error ? error.message : String(error);
  process.stderr.write(`${message}\n`);
  process.exit(1);
});
