/** Word-level comparison of two Markdown documents, grouped by section. */

export type DiffPart = { kind: "same" | "added" | "removed"; text: string; bold: boolean };
export type DiffBlock = { kind: "added" | "removed" | "edited"; list: boolean; parts: DiffPart[] };
/** `title` is the heading itself, with its own edits. It is empty above the first heading. */
export type DiffSection = { heading: string; title: DiffPart[]; blocks: DiffBlock[] };

type Token = { text: string; bold: boolean };
/** One heading of one document. Two sections can share a name, so the object is the identity. */
type Heading = { text: string };
type Line = { heading: Heading; text: string; type: "heading" | "list" | "text" };
/** `old` is the earlier form of a value that both sides have. */
type Step<T> = { kind: "same" | "added" | "removed"; value: T; old?: T };

/** Longest common subsequence, as a list of steps from `before` to `after`. */
function diffSequence<T>(before: T[], after: T[], key: (value: T) => string): Step<T>[] {
  const a = before.map(key);
  const b = after.map(key);
  const width = b.length + 1;
  const lengths = new Uint32Array((a.length + 1) * width);
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      lengths[i * width + j] = a[i] === b[j]
        ? lengths[(i + 1) * width + j + 1]! + 1
        : Math.max(lengths[(i + 1) * width + j]!, lengths[i * width + j + 1]!);
    }
  }
  const steps: Step<T>[] = [];
  let i = 0;
  let j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) {
      steps.push({ kind: "same", value: after[j]!, old: before[i]! });
      i++;
      j++;
    } else if (
      j >= b.length ||
      (i < a.length && lengths[(i + 1) * width + j]! >= lengths[i * width + j + 1]!)
    ) {
      steps.push({ kind: "removed", value: before[i++]! });
    } else {
      steps.push({ kind: "added", value: after[j++]! });
    }
  }
  return steps;
}

/** Curly and straight quotes read the same, so a change of one is not an edit. */
const comparable = (text: string) => text.replace(/[‘’]/g, "'").replace(/[“”]/g, '"');

function toLines(markdown: string, top: Heading): Line[] {
  const lines: Line[] = [];
  let heading = top;
  for (const raw of markdown.replace(/^\uFEFF/, "").split(/\r?\n/)) {
    const line = raw.replace(/^>\s?/, "").trim();
    if (!line || /^-{3,}$/.test(line)) continue;
    if (line.startsWith("# ")) {
      lines.push({ heading, type: "text", text: line.slice(2) });
      continue;
    }
    const title = /^#{2,}\s+(.*)$/.exec(line);
    if (title) {
      heading = { text: title[1]! };
      lines.push({ heading, type: "heading", text: heading.text });
      continue;
    }
    const list = /^[-*]\s+/.test(line);
    lines.push({
      heading,
      type: list ? "list" : "text",
      text: list ? line.replace(/^[-*]\s+/, "") : line,
    });
  }
  return lines;
}

const LINK = /\[([^\]]+)\]\(([^)]+)\)/g;

function toTokens(text: string, showTargets = false): Token[] {
  const plain = text.replace(LINK, showTargets ? "$1 ($2)" : "$1").replace(/`/g, "");
  return plain.split("**").flatMap((run, index) =>
    (run.match(/\s+|[\p{L}\p{N}]+(?:(?:['’./@–-]|(?<=\d),(?=\d))[\p{L}\p{N}]+)*|[^\s\p{L}\p{N}]/gu) ?? []).map((part) => ({
      text: part,
      bold: index % 2 === 1,
    })),
  );
}

const words = (text: string) =>
  new Set(comparable(text).toLowerCase().match(/[\p{L}\p{N}]{3,}/gu) ?? []);

/** Share of the shorter line's words that the other line has too. */
function similarity(a: string, b: string): number {
  const left = words(a);
  const right = words(b);
  if (left.size === 0 || right.size === 0) return 0;
  let shared = 0;
  for (const word of left) if (right.has(word)) shared++;
  return shared / Math.min(left.size, right.size);
}

const label = (text: string) => /^\*\*([^*]+)\*\*/.exec(text)?.[1]?.replace(/[:.]$/, "");

function isEditOf(before: Line, after: Line): boolean {
  if (before.type !== after.type) return false;
  const [a, b] = [label(before.text), label(after.text)];
  if (a && b) return a === b;
  return similarity(before.text, after.text) >= 0.5;
}

function mergeParts(steps: Step<Token>[]): DiffPart[] {
  // A few unchanged words between two edits make both hard to read, so they join the edit.
  const runs: { same: boolean; steps: Step<Token>[] }[] = [];
  for (const step of steps) {
    const same = step.kind === "same";
    const last = runs.at(-1);
    if (last?.same === same) last.steps.push(step);
    else runs.push({ same, steps: [step] });
  }
  const parts: DiffPart[] = [];
  const push = (kind: DiffPart["kind"], tokens: Token[]) => {
    for (const { text, bold } of tokens) {
      const last = parts.at(-1);
      if (last?.kind === kind && last.bold === bold) last.text += text;
      else parts.push({ kind, text, bold });
    }
  };
  let removed: Token[] = [];
  let added: Token[] = [];
  const blank = (token: Token | undefined) => token !== undefined && token.text.trim() === "";
  const flush = () => {
    // A space that both sides share at an end of the edit is not part of it.
    const start = blank(removed[0]) && blank(added[0]) ? 1 : 0;
    if (start) push("same", added.slice(0, 1));
    removed = removed.slice(start);
    added = added.slice(start);
    const end = blank(removed.at(-1)) && blank(added.at(-1)) ? added.slice(-1) : [];
    if (end.length > 0) {
      removed = removed.slice(0, -1);
      added = added.slice(0, -1);
    }
    push("removed", removed);
    push("added", added);
    push("same", end);
    removed = [];
    added = [];
  };
  runs.forEach((run, index) => {
    const between = index > 0 && index < runs.length - 1;
    const count = run.steps.filter((step) => /[\p{L}\p{N}]/u.test(step.value.text)).length;
    if (run.same && !(between && count <= 1)) {
      flush();
      push("same", run.steps.map((step) => step.value));
      return;
    }
    for (const { kind, value, old } of run.steps) {
      if (kind !== "added") removed.push(old ?? value);
      if (kind !== "removed") added.push(value);
    }
  });
  flush();
  return parts;
}

function editedParts(before: string, after: string): DiffPart[] {
  const targets = (text: string) => [...text.matchAll(LINK)].map((match) => match[2]).join(" ");
  // A link that now leads elsewhere is an edit, so its address becomes part of the text.
  const showTargets = targets(before) !== targets(after);
  const compare = (key: (token: Token) => string) =>
    mergeParts(diffSequence(toTokens(before, showTargets), toTokens(after, showTargets), key));
  const wording = (token: Token) => (token.text.trim() === "" ? " " : comparable(token.text));
  const parts = compare(wording);
  if (parts.some(({ kind }) => kind !== "same")) return parts;
  // The words are the same, so the edit is in what is bold.
  return compare((token) => `${token.bold}:${wording(token)}`);
}

function wholeLine(kind: DiffPart["kind"], text: string): DiffPart[] {
  return toTokens(text).reduce<DiffPart[]>((parts, token) => {
    const last = parts.at(-1);
    if (last?.bold === token.bold) last.text += token.text;
    else parts.push({ kind, ...token });
    return parts;
  }, []);
}

/** Only the lines that differ, under the heading they have in the newer document. */
export function diffMarkdown(before: string, after: string): DiffSection[] {
  const top: Heading = { text: "" };
  const steps = diffSequence(
    toLines(before, top),
    toLines(after, top),
    (line) => `${line.type}:${comparable(line.text)}`,
  );
  const sections: DiffSection[] = [];
  // How each heading is shown, and the newer form of each earlier heading.
  const titles = new Map<Heading, DiffPart[]>();
  const renamed = new Map<Heading, Heading>();
  let current: Heading | null = null;
  const open = (heading: Heading) => {
    current = heading;
    const title = titles.get(heading) ?? wholeLine("same", heading.text);
    sections.push({ heading: heading.text, title, blocks: [] });
  };
  const add = (heading: Heading, kind: DiffBlock["kind"], line: Line, parts: DiffPart[]) => {
    if (line.type === "heading") {
      titles.set(heading, parts);
      open(heading);
      return;
    }
    if (current !== heading) open(heading);
    sections.at(-1)!.blocks.push({ kind, list: line.type === "list", parts });
  };
  const addRemoved = (line: Line) =>
    add(renamed.get(line.heading) ?? line.heading, "removed", line, wholeLine("removed", line.text));
  let removed: Line[] = [];
  let added: Line[] = [];
  const flush = () => {
    let next = 0;
    for (const line of added) {
      const match = removed.findIndex((old, index) => index >= next && isEditOf(old, line));
      if (match === -1) {
        add(line.heading, "added", line, wholeLine("added", line.text));
        continue;
      }
      removed.slice(next, match).forEach(addRemoved);
      if (line.type === "heading") renamed.set(removed[match]!.heading, line.heading);
      add(line.heading, "edited", line, editedParts(removed[match]!.text, line.text));
      next = match + 1;
    }
    removed.slice(next).forEach(addRemoved);
    removed = [];
    added = [];
  };
  for (const step of steps) {
    if (step.kind === "same") {
      flush();
      if (step.old && step.value.type === "heading") renamed.set(step.old.heading, step.value.heading);
    } else (step.kind === "removed" ? removed : added).push(step.value);
  }
  flush();
  return sections;
}
