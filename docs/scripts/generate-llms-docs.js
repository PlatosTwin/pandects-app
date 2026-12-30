const fs = require("node:fs");
const path = require("node:path");
const yaml = require("js-yaml");

const ROOT = path.join(__dirname, "..");
const SPEC_PATH = path.join(ROOT, "..", "frontend", "public", "openapi.yaml");
const STATIC = path.join(ROOT, "static");
const STATIC_LLMS = path.join(STATIC, "llms", "pandects");
const STATIC_GUIDES = path.join(STATIC, "llms", "guides");
const DOCS_DIR = path.join(ROOT, "docs");
const { mainSiteUrl: APP_URL, docsSiteUrl: SITE_URL } = require("../../branding/links.json");
const SPEC_URL = `${SITE_URL}/openapi.yaml`;

fs.mkdirSync(STATIC_LLMS, { recursive: true });
fs.mkdirSync(STATIC_GUIDES, { recursive: true });

const spec = yaml.load(fs.readFileSync(SPEC_PATH, "utf8"));
const API_URL = spec.servers[0].url;

fs.copyFileSync(SPEC_PATH, path.join(STATIC, "openapi.yaml"));

// The same text appears at /llms/guides/ and /llms-full.txt. Use the public
// docs URLs for links, including headings inside this guide.
const guideText = (text, sourceUrl) =>
  text
    .replace(/^\{\/\*[\s\S]*?\*\/\}[ \t]*\n+/gm, "")
    .replace(/[ \t]*\{\/\* #[^\s*]+ \*\/\}$/gm, "")
    .replace(/^:::(\w+)(?:\[([^\]\n]+)\])?[ \t]*$/gm, (_, type, label) => `**${label || type}**\n`)
    .replace(/^:::$/gm, "")
    .replace(/\]\(((?:\.{1,2}\/|pathname:\/\/\/|\/|#)[^\s)]*)\)/g, (_, href) => {
      const target = href.startsWith(".")
        ? href.replace(/(?:\.api)?\.mdx?(?=[?#]|$)/, "")
        : href.replace(/^pathname:\/\//, "");
      return `](${new URL(target, sourceUrl).href})`;
    });

const readGuide = (relPath) => {
  const abs = path.join(DOCS_DIR, relPath);
  const raw = fs.readFileSync(abs, "utf8");
  const fm = raw.match(/^---\n([\s\S]*?)\n---/);
  if (!fm) throw new Error(`Missing guide front matter in ${relPath}`);
  const { title, description } = yaml.load(fm[1]);
  const sourceUrl = `${SITE_URL}/docs/${relPath.replace(/\.mdx?$/, "")}`;
  const body = raw.slice(fm[0].length)
    .split(/(^```[\s\S]*?^```[^\n]*$)/m)
    .map((part, i) => (i % 2 ? part : guideText(part, sourceUrl)))
    .join("")
    .trim()
    .replace(/^# [^\n]+\n+/, "");
  const markdown = `# ${title}\n\n[Source guide](${sourceUrl})\n\n${body}\n`;
  return { relPath, title, description, markdown };
};

const GUIDES = [
  readGuide("intro.md"),
  readGuide("guides/getting-started.md"),
  readGuide("guides/request-patterns.md"),
  readGuide("guides/error-model.md"),
  readGuide("guides/changelog.md"),
  readGuide("guides/bulk-data-schema.md"),
  readGuide("mcp/setup.md"),
  readGuide("mcp/using.md"),
  readGuide("mcp/technical-details.md"),
  readGuide("mcp/examples/research-examples.mdx"),
];

const guideSlug = (relPath) => relPath.replace(/\.mdx?$/, "").replace(/\//g, "__");
const guideUrl = (relPath) => `${SITE_URL}/llms/guides/${guideSlug(relPath)}.md`;

for (const g of GUIDES) {
  fs.writeFileSync(path.join(STATIC_GUIDES, `${guideSlug(g.relPath)}.md`), g.markdown);
}

const METHODS = ["get", "post", "put", "patch", "delete", "options", "head", "trace"];

const renderParamSchema = (input) => {
  if (!input) return "";
  const schema = resolveComponent(input);
  const parts = [];
  if (schema.type === "array") {
    const items = resolveComponent(schema.items);
    if (!items.type) throw new Error("Missing OpenAPI array parameter item type");
    parts.push(`array<${items.type}>`);
    if (items.enum) parts.push(`allowed values: ${items.enum.join(", ")}`);
  } else if (schema.type) {
    parts.push(schema.type);
  }
  if (schema.enum) parts.push(`enum: ${schema.enum.join(", ")}`);
  if (schema.minimum !== undefined) parts.push(`min: ${schema.minimum}`);
  if (schema.maximum !== undefined) parts.push(`max: ${schema.maximum}`);
  if (schema.minLength !== undefined) parts.push(`min length: ${schema.minLength}`);
  if (schema.pattern) parts.push(`pattern: \`${schema.pattern}\``);
  if (schema.default !== undefined && schema.default !== null && schema.default !== "") {
    parts.push(`default: ${JSON.stringify(schema.default)}`);
  }
  if (schema.nullable) parts.push("nullable");
  return parts.join("; ");
};

const resolveComponent = (value) => {
  if (!value.$ref) return value;
  const [, group, name] = value.$ref.match(/^#\/components\/(\w+)\/(\w+)$/) ?? [];
  const component = spec.components[group]?.[name];
  if (!component) throw new Error(`Unknown OpenAPI reference: ${value.$ref}`);
  return component;
};

// Inline the top-level fields. Keep nested references tied to the spec,
// since reader outline nodes can refer back to their own schema.
const schemaJson = (schema) => {
  const root = resolveComponent(schema);
  return JSON.stringify(
    root.type === "array" ? { ...root, items: resolveComponent(root.items) } : root,
    (key, value) => key === "$ref" ? new URL(value, SPEC_URL).href : value,
    2,
  );
};

const renderEndpoint = (method, urlPath, op, pathParameters = []) => {
  const opId = op.operationId;
  if (!opId) throw new Error(`Missing operationId for ${method} ${urlPath}`);
  const slug = opId.replace(/([a-z0-9])([A-Z])/g, "$1-$2").toLowerCase();
  const lines = [];
  lines.push(`# ${op.summary || opId}`);
  lines.push("");
  lines.push(`[API reference](${SITE_URL}/docs/pandects/${slug}) · [OpenAPI](${SPEC_URL})`);
  lines.push("");
  lines.push(`\`${method.toUpperCase()} ${API_URL}${urlPath}\``);
  lines.push("");
  lines.push(`Operation ID: \`${opId}\``);
  if (op.tags?.length) {
    lines.push(`Tags: ${op.tags.join(", ")}`);
  }
  lines.push("");
  if (op.description) {
    lines.push(op.description.trim());
    lines.push("");
  }

  // Operation parameters override path-level defaults with the same name and location.
  const byKey = new Map();
  for (const param of [...pathParameters, ...(op.parameters ?? [])]) {
    const p = resolveComponent(param);
    byKey.set(`${p.in}:${p.name}`, p);
  }
  const params = [...byKey.values()];
  const pathParams = params.filter((p) => p.in === "path");
  const queryParams = params.filter((p) => p.in === "query");
  const headerParams = params.filter((p) => p.in === "header");

  const renderParamList = (heading, items) => {
    if (!items.length) return;
    lines.push(`## ${heading}`);
    lines.push("");
    for (const p of items) {
      const req = p.required ? " (required)" : "";
      const schemaDesc = renderParamSchema(p.schema);
      const head = `- \`${p.name}\`${req}${schemaDesc ? ` · ${schemaDesc}` : ""}`;
      lines.push(head);
      if (p.description) {
        lines.push(`  ${p.description.replace(/\n+/g, " ").trim()}`);
      }
    }
    lines.push("");
  };

  renderParamList("Path parameters", pathParams);
  renderParamList("Query parameters", queryParams);
  renderParamList("Header parameters", headerParams);
  renderParamList("Cookie parameters", params.filter((p) => p.in === "cookie"));

  if (op.requestBody) {
    lines.push("## Request body");
    lines.push("");
    const content = resolveComponent(op.requestBody).content;
    for (const [mime, def] of Object.entries(content)) {
      lines.push(`Content-Type: \`${mime}\``);
      lines.push("");
      if (def.schema) {
        lines.push("```json");
        lines.push(schemaJson(def.schema));
        lines.push("```");
        lines.push("");
      }
    }
  }

  if (op.responses) {
    lines.push("## Responses");
    lines.push("");
    for (const [status, response] of Object.entries(op.responses)) {
      const resp = resolveComponent(response);
      lines.push(`### ${status}`);
      lines.push("");
      if (resp.description) {
        lines.push(resp.description.trim());
        lines.push("");
      }
      const content = resp.content || {};
      for (const [mime, def] of Object.entries(content)) {
        lines.push(`Content-Type: \`${mime}\``);
        lines.push("");
        if (def.schema) {
          lines.push("```json");
          lines.push(schemaJson(def.schema));
          lines.push("```");
          lines.push("");
        }
      }
    }
  }

  return { opId, urlPath, method, summary: op.summary || opId, tags: op.tags || [], markdown: lines.join("\n").trim() + "\n" };
};

const endpoints = [];
for (const [urlPath, item] of Object.entries(spec.paths || {})) {
  for (const method of METHODS) {
    if (!item[method]) continue;
    const ep = renderEndpoint(method, urlPath, item[method], item.parameters);
    endpoints.push(ep);
    fs.writeFileSync(path.join(STATIC_LLMS, `${ep.opId}.md`), ep.markdown);
  }
}

const endpointUrl = (opId) => `${SITE_URL}/llms/pandects/${opId}.md`;

const overview = [
  "> Pandects is an open database of merger and acquisition agreements filed with the SEC since 2000. It links agreement text and clauses to deal terms, parties, and counsel.",
  "",
  `[Coverage](${APP_URL}/agreement-index) and [sources and methods](${APP_URL}/sources-methods) explain which filings Pandects includes and how it processes them.`,
  "",
  "## Get the data",
  "",
  `- [Connect via MCP](${SITE_URL}/docs/mcp/setup) at \`${API_URL}/mcp\`. Sign in with a Pandects account in a browser.`,
  `- [Query the REST API](${SITE_URL}/docs/guides/getting-started) at \`${API_URL}/v1\`. Anonymous queries have limits on page size and access to full text.`,
  `- [Download bulk data](${APP_URL}/bulk-data) as compressed MariaDB SQL. The [release list](${API_URL}/v1/dumps) has dated downloads and SHA-256 checksums.`,
  "",
  "## Cite a release",
  "",
  `- The [changelog](${SITE_URL}/docs/guides/changelog) lists changes by release. Record the dump version and SHA-256 hash. If the REST API returns \`X-Pandects-Dump-Hash\`, match it to \`dump_sha256\` in the [release history](${API_URL}/v1/changelog).`,
  `- [Citation and BibTeX](${APP_URL}/about#cite-pandects) identify the paper describing Pandects.`,
  `- The [data license](${APP_URL}/license/data) covers Pandects-owned database materials under ODbL 1.0. Third parties retain [rights to the underlying filings](${APP_URL}/license).`,
  "",
];

const llmsTxt = [
  "# Pandects",
  "",
  ...overview,
  "## Guides",
  "",
  `- [Full documentation in plain text](${SITE_URL}/llms-full.txt)`,
];
for (const g of GUIDES) {
  const desc = g.description ? `: ${g.description}` : "";
  llmsTxt.push(`- [${g.title}](${guideUrl(g.relPath)})${desc}`);
}
llmsTxt.push("");
llmsTxt.push("## API reference");
llmsTxt.push("");
llmsTxt.push(`- [OpenAPI spec](${SPEC_URL})`);
for (const ep of endpoints) {
  llmsTxt.push(`- [${ep.summary}](${endpointUrl(ep.opId)}): ${ep.method.toUpperCase()} ${ep.urlPath}`);
}
llmsTxt.push("");
fs.writeFileSync(path.join(STATIC, "llms.txt"), llmsTxt.join("\n"));

const llmsFull = ["# Pandects guides and API reference", "", ...overview, "---\n"];
for (const g of GUIDES) {
  llmsFull.push(g.markdown);
  llmsFull.push("\n---\n");
}
llmsFull.push("# REST API reference\n");
for (const ep of endpoints) {
  llmsFull.push(ep.markdown);
  llmsFull.push("\n---\n");
}
fs.writeFileSync(path.join(STATIC, "llms-full.txt"), llmsFull.join("\n"));

console.log(`Generated llms.txt, llms-full.txt, openapi.yaml, and ${endpoints.length} per-endpoint files in static/`);
