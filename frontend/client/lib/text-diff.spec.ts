import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

import { LEGAL_HISTORY } from "@/lib/legal-history";
import { diffMarkdown, type DiffPart } from "@/lib/text-diff";

const show = (parts: DiffPart[]) =>
  parts
    .map(({ kind, text }) => (kind === "same" ? text : kind === "added" ? `{+${text}+}` : `[-${text}-]`))
    .join("");
const blocks = (before: string, after: string) =>
  diffMarkdown(before, after).flatMap((section) => section.blocks.map(({ parts }) => show(parts)));

describe("diffMarkdown", () => {
  it("shows only the changed words, under their heading", () => {
    const before = "# Policy\n\n## Data\n\nWe keep your email address for one year.\n\n## Other\n\nSame.";
    const after = before.replace("one year", "two years");
    const [section, ...rest] = diffMarkdown(before, after);
    expect(rest).toEqual([]);
    expect(section!.heading).toBe("Data");
    expect(section!.blocks.map(({ parts }) => show(parts))).toEqual([
      "We keep your email address for [-one year-]{+two years+}.",
    ]);
  });

  it("pairs list items by their bold label and adds the new ones whole", () => {
    expect(
      blocks("- **Email:** kept.\n- **Logs:** kept.", "- **Email:** removed.\n- **Notes:** kept.\n- **Logs:** kept."),
    ).toEqual(["Email: [-kept-]{+removed+}.", "{+Notes:+}{+ kept.+}"]);
  });

  it("keeps a space that both versions have out of the edit", () => {
    expect(blocks("We use one tool and a log.", "We use one tool, two records, and a log.")).toEqual([
      "We use one tool{+, two records,+} and a log.",
    ]);
  });

  it("shows a removed line and a renamed heading", () => {
    const [section] = diffMarkdown("## 9. Children\n\nOld rule here.\n\nSame.", "## 9. Children and Minors\n\nSame.");
    expect(show(section!.title)).toBe("9. Children{+ and Minors+}");
    expect(section!.blocks.map(({ parts }) => show(parts))).toEqual(["[-Old rule here.-]"]);
  });

  it("does not count a change of quote style", () => {
    expect(diffMarkdown("The “Service” is Pandects’s.", 'The "Service" is Pandects\'s.')).toEqual([]);
  });

  // The page promises every edit, so nothing on either side may go missing.
  const read = (file: string) => readFileSync(`public/legal/${file}`, "utf8");
  const pairs = Object.values(LEGAL_HISTORY).flatMap(({ versions }) =>
    versions.flatMap((after, index) => versions.slice(0, index).map((before) => [before.file, after.file] as const)),
  );
  it.each(pairs)("accounts for every changed line from %s to %s", (beforeFile, afterFile) => {
    const plain = (text: string) =>
      text.replace(/\[([^\]]+)\]\([^)]+\)/g, "$1").replace(/[*`]/g, "").replace(/[‘’]/g, "'").replace(/[“”]/g, '"')
        .replace(/^(>\s?)?([-*]\s+|#{2,}\s+)?/, "").trim();
    const lines = (markdown: string) =>
      markdown.split("\n").map((line) => line.trim()).filter((line) => line && !/^(>\s*)?$|^-{3,}$|^# /.test(line)).map(plain);
    const [before, after] = [lines(read(beforeFile)), lines(read(afterFile))];
    const all = diffMarkdown(read(beforeFile), read(afterFile)).flatMap(({ title, blocks: changed }) => [
      title,
      ...changed.map(({ parts }) => parts),
    ]);
    const side = (hidden: DiffPart["kind"]) =>
      all.map((parts) => plain(parts.filter(({ kind }) => kind !== hidden).map(({ text }) => text).join("")));
    expect(after.filter((line) => !before.includes(line) && !side("removed").includes(line))).toEqual([]);
    expect(before.filter((line) => !after.includes(line) && !side("added").includes(line))).toEqual([]);
  });
});
