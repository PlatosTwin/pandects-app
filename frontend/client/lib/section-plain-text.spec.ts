import { expect, it } from "vitest";
import { sectionXmlToPlainText } from "./section-plain-text";

it("renders section XML as plain paragraphs without page markers", () => {
  const xml =
    "<text>(a) First &amp; part.</text><page>87</page><pageUUID>ba25-uuid</pageUUID><text>(b) Second.</text>";
  expect(sectionXmlToPlainText(xml)).toBe("(a) First & part.\n(b) Second.");
});

it("keeps every word on both sides of a page break, in either marker order", () => {
  const xml = `<section uuid="s" title="7.1 Fees">
    <text>If the Company pays</text>
    <page>- 69 -</page>
    <pageUUID>17b9709c-ff12-11f0-b1b9-be44a5e954c9</pageUUID>
    <text>the “Termination Fee”, then &quot;Parent&quot; may not sue.</text>
    <pageUUID>a2c6aa5c-ff02-11f0-b1b9-be44a5e954c9</pageUUID>
    <page>70</page>
    <definition>“Fee” means $5, or &lt;1%.</definition>
  </section>`;
  expect(sectionXmlToPlainText(xml)).toBe(
    "If the Company pays\nthe “Termination Fee”, then \"Parent\" may not sue.\n“Fee” means $5, or <1%.",
  );
});
