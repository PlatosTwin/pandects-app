import { DocsTableOfContents } from "@/components/DocsTableOfContents";
import { PageShell } from "@/components/PageShell";
import { SectionHeader } from "@/components/SectionHeader";

const contents = [
  { id: "overview", label: "Overview" },
  { id: "element-tree", label: "Element tree" },
  { id: "element-notes", label: "Element notes" },
];

const XML_ELEMENT_TREE = String.raw`<document uuid="agreement-uuid">
  <metadata>
    <agreementUuid>agreement-uuid</agreementUuid>
    <filingDate>YYYY-MM-DD</filingDate>
    <url>...</url>
    <sourceFormat>html|txt</sourceFormat>
  </metadata>
  <frontMatter>...</frontMatter>
  <tableOfContents>...</tableOfContents>
  <body>
    <text>...</text>
    <article title="..." uuid="..." order="1" standardId="..." pageUUID="...">
      <text>...</text>
      <section title="..." uuid="..." order="1" standardId="..." pageUUID="...">
        <text>...</text>
        <pageUUID>...</pageUUID>
        <definition term="..." standardID="...">
          <text>...</text>
          <pageUUID>...</pageUUID>
        </definition>
      </section>
    </article>
  </body>
  <sigPages>...</sigPages>
  <backMatter>...</backMatter>
</document>`;

const noteRow =
  "grid min-w-0 gap-2 py-4 sm:grid-cols-[9rem_minmax(0,1fr)] sm:gap-5";
const noteText =
  "min-w-0 space-y-2 leading-relaxed wrap-anywhere prose-copy [&_code]:text-sm [&_code]:text-foreground";

export default function XmlSchema() {
  return (
    <PageShell layout="docs" title="XML schema" toc={<DocsTableOfContents items={contents} />}>
      <article className="min-w-0 space-y-12 leading-relaxed wrap-anywhere">
        <section
          id="overview"
          className="scroll-mt-24"
          aria-labelledby="xml-schema-overview"
          aria-describedby="xml-schema-overview-desc"
        >
          <SectionHeader id="xml-schema-overview" title="Overview" />
          <p id="xml-schema-overview-desc" className="mt-4 prose-copy">
            The XML output is a single document tree per agreement. It
            contains metadata, optional page-type containers, and a
            structured body with articles and sections.
          </p>
          <dl className="mt-5 divide-y divide-border border-y border-border">
            <div className={noteRow}>
              <dt className="font-medium tracking-tight">Root node</dt>
              <dd className={noteText}>
                <code>&lt;document&gt;</code> with a required <code>uuid</code>{" "}
                attribute. The same value is repeated in{" "}
                <code>metadata.agreementUuid</code>.
              </dd>
            </div>
            <div className={noteRow}>
              <dt className="font-medium tracking-tight">Page containers</dt>
              <dd className={noteText}>
                Optional containers split by page type: <code>frontMatter</code>,{" "}
                <code>tableOfContents</code>, <code>body</code>,{" "}
                <code>sigPages</code>, <code>backMatter</code>.
              </dd>
            </div>
          </dl>
        </section>

        <section
          id="element-tree"
          className="scroll-mt-24"
          aria-labelledby="xml-schema-definition"
          aria-describedby="xml-schema-definition-desc"
        >
          <SectionHeader id="xml-schema-definition" title="Element tree" />
          <p id="xml-schema-definition-desc" className="mt-4 prose-copy">
            The tree below mirrors the current generator behavior.
          </p>
          <div
            role="region"
            aria-label="XML element tree"
            tabIndex={0}
            className="mt-4 overflow-x-auto rounded-lg bg-muted p-4 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring sm:p-5"
          >
            <pre className="w-max font-mono text-[13px] leading-relaxed text-foreground">
              <code>{XML_ELEMENT_TREE}</code>
            </pre>
          </div>
        </section>

        <section
          id="element-notes"
          className="scroll-mt-24"
          aria-labelledby="xml-schema-elements"
          aria-describedby="xml-schema-elements-desc"
        >
          <SectionHeader id="xml-schema-elements" title="Element notes" />
          <p id="xml-schema-elements-desc" className="mt-4 prose-copy">
            Textual content is normalized into a small set of node types.
          </p>
          <dl className="mt-5 divide-y divide-border border-y border-border">
            <div className={noteRow}>
              <dt className="font-medium tracking-tight">Metadata nodes</dt>
              <dd className={noteText}>
                <p>
                  <code>agreementUuid</code>, <code>filingDate</code>,{" "}
                  <code>url</code>, <code>sourceFormat</code>.
                </p>
                <p>
                  Party-name metadata is not embedded in the XML document.
                  Use agreement-level API fields when you need target or
                  acquirer names.
                </p>
              </dd>
            </div>
            <div className={noteRow}>
              <dt className="font-medium tracking-tight">Content nodes</dt>
              <dd className={noteText}>
                <p>
                  <code>text</code>, <code>definition</code> (optional),{" "}
                  <code>pageUUID</code>, and <code>page</code> (optional).
                </p>
                <p>
                  Definitions are detected from quoted terms. <code>pageUUID</code>{" "}
                  is typically a sibling of text and definition nodes, and
                  only moves inside definition when a page break lands within
                  a definition. <code>page</code> appears only when a page
                  number is explicitly tagged.
                </p>
              </dd>
            </div>
            <div className={noteRow}>
              <dt className="font-medium tracking-tight">Structural rules</dt>
              <dd className={noteText}>
                <p>
                  <code>article</code> nodes live under <code>body</code> and
                  carry <code>title</code>, <code>uuid</code>, <code>order</code>,{" "}
                  <code>standardId</code>, and <code>pageUUID</code> attributes.
                  The <code>pageUUID</code> attribute names the page on which the
                  heading starts.
                </p>
                <p>
                  <code>section</code> nodes follow the same attributes and may
                  appear directly under <code>body</code> if no article precedes
                  them. On a labeled section, <code>standardId</code> lists its
                  taxonomy IDs.
                </p>
                <p>
                  Content nodes also appear outside sections. Text before the
                  first heading sits directly under <code>body</code>. Text
                  between an article heading and its first section sits
                  directly under <code>article</code>, as does all the text of
                  an article without sections.
                </p>
              </dd>
            </div>
          </dl>
        </section>
      </article>
    </PageShell>
  );
}
