import { existsSync } from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import type React from 'react';

export type TemplateComponent = ((props: Record<string, unknown>) => React.JSX.Element) & {
  PreviewProps?: Record<string, unknown>;
};

const TEMPLATE_ID_PATTERN = /^[a-z0-9-]+$/;

// Loads emails/<templateId>.tsx relative to the current directory, which
// must be the emails/ folder.
export async function loadTemplate(templateId: string): Promise<TemplateComponent> {
  if (!TEMPLATE_ID_PATTERN.test(templateId)) {
    throw new Error(`Invalid template id: ${JSON.stringify(templateId)}.`);
  }

  const templatePath = path.join(path.resolve(process.cwd(), 'emails'), `${templateId}.tsx`);
  if (!existsSync(templatePath)) {
    throw new Error(`Template file not found: ${templatePath}`);
  }

  const templateModule = await import(pathToFileURL(templatePath).href);
  const Template = (templateModule.default ?? templateModule[pascalCase(templateId)]) as
    | TemplateComponent
    | undefined;
  if (!Template) {
    throw new Error(`Template ${templateId} does not have a default export.`);
  }
  return Template;
}

function pascalCase(value: string): string {
  return value
    .split(/[^a-zA-Z0-9]/)
    .filter(Boolean)
    .map((part) => part[0]?.toUpperCase() + part.slice(1))
    .join('');
}
