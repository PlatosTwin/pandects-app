import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import React from 'react';
import { render } from '@react-email/render';

type TemplateComponent = (props: Record<string, unknown>) => React.JSX.Element;

// Loads emails/<templateId>.tsx relative to the current directory, which
// must be the emails/ folder.
async function loadTemplate(templateId: string): Promise<TemplateComponent> {
  if (!/^[a-z0-9-]+$/.test(templateId)) {
    throw new Error(`Invalid template id: ${JSON.stringify(templateId)}.`);
  }

  const templatePath = path.join(path.resolve(process.cwd(), 'emails'), `${templateId}.tsx`);
  if (!existsSync(templatePath)) {
    throw new Error(`Template file not found: ${templatePath}`);
  }

  const templateModule = (await import(pathToFileURL(templatePath).href)) as {
    default?: TemplateComponent;
  };
  if (!templateModule.default) {
    throw new Error(`Template ${templateId} does not have a default export.`);
  }
  return templateModule.default;
}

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
