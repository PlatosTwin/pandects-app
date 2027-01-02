# Parse with defusedxml to harden against billion-laughs / quadratic-blowup
# even though today's input is trusted (own DB). Serialize with stdlib ET —
# defusedxml does not provide a tostring/SubElement constructor.
import copy
import xml.etree.ElementTree as ET
from collections import Counter
from typing import Any

import defusedxml.ElementTree as DET


# Anonymous callers see the focus section and at most this many neighbors on each side.
MAX_NEIGHBOR_SECTIONS = 5

# The example on the home page (Cisco's purchase of Splunk). Everyone may read it
# in full, so a visitor can judge the data before signing in.
OPEN_AGREEMENT_UUIDS = frozenset({"0fda38e0-7c88-50ad-ae06-b69ce29d868e"})


def is_open_agreement(agreement_uuid: str) -> bool:
    # The database matches ids in either case.
    return agreement_uuid.strip().lower() in OPEN_AGREEMENT_UUIDS


def neighbor_sections_in_range(neighbor_sections: int) -> bool:
    return 0 <= neighbor_sections <= MAX_NEIGHBOR_SECTIONS


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[-1]
    return tag


def _focused_body_article(root: ET.Element, focus: str) -> ET.Element | None:
    # extract_sections_from_xml gives the article's own text a public section
    # row. A heading with only child sections has no such row.
    body = root.find(".//body")
    if body is None:
        return None
    for article in body.iter("article"):
        if article.get("uuid", "").lower() != focus:
            continue
        if (article.text or "").strip():
            return article
        for child in article:
            if (child.tail or "").strip() or (child.tag != "section" and any(t.strip() for t in child.itertext())):
                return article
    return None


def _allowed_section_uuids(
    root: ET.Element, *, focus_section_uuid: str | None, neighbor_sections: int
) -> set[str]:
    """The focus section and its neighbors in document order: the sections an
    anonymous caller may read."""
    if not neighbor_sections_in_range(neighbor_sections):
        raise ValueError(f"neighbor_sections must be between 0 and {MAX_NEIGHBOR_SECTIONS}.")
    if not focus_section_uuid:
        return set()
    # Hex identifiers accept either case. Keep the original spelling in
    # the window so the XML and reader-index anchors still match.
    focus = focus_section_uuid.lower()
    # Only the selected article may contribute a preamble to the window.
    article = _focused_body_article(root, focus)
    ordered_uuids = [
        el.attrib["uuid"]
        for el in root.iter()
        if (el is article or _local_name(el.tag).lower() == "section") and "uuid" in el.attrib
    ]
    focus_index = next((i for i, uid in enumerate(ordered_uuids) if uid.lower() == focus), None)
    if focus_index is None:
        return set()
    lo = max(0, focus_index - neighbor_sections)
    hi = min(len(ordered_uuids) - 1, focus_index + neighbor_sections)
    return set(ordered_uuids[lo : hi + 1])


def redact_agreement_xml(
    xml_content: str, *, focus_section_uuid: str | None, neighbor_sections: int
) -> str:
    root = DET.fromstring(xml_content)
    allowed = _allowed_section_uuids(
        root, focus_section_uuid=focus_section_uuid, neighbor_sections=neighbor_sections
    )

    def _is_section(el: ET.Element) -> bool:
        return _local_name(el.tag).lower() == "section"

    def _is_article(el: ET.Element) -> bool:
        return _local_name(el.tag).lower() == "article"

    def _redact_section_body(section: ET.Element) -> None:
        section.text = None
        section.tail = None
        for child in list(section):
            section.remove(child)
        placeholder = ET.SubElement(section, "text")
        placeholder.set("redacted", "true")
        placeholder.text = "[REDACTED]"

    def _redact_article_preamble(article: ET.Element) -> None:
        had_text = bool(article.text and article.text.strip())
        article.text = None
        article.tail = None
        removed_any = False
        for child in list(article):
            if _is_section(child):
                child.tail = None
                continue
            article.remove(child)
            removed_any = True
        if removed_any or had_text:
            placeholder = ET.Element("text", {"redacted": "true"})
            placeholder.text = "[REDACTED]"
            article.insert(0, placeholder)

    def _walk(el: ET.Element, *, inside_allowed_section: bool) -> None:
        if _is_section(el):
            keep_contents = inside_allowed_section or el.get("uuid") in allowed
            if not keep_contents:
                _redact_section_body(el)
                return
            for child in list(el):
                _walk(child, inside_allowed_section=True)
            return

        if inside_allowed_section:
            for child in list(el):
                _walk(child, inside_allowed_section=True)
            return

        if _is_article(el):
            if el.get("uuid") not in allowed:
                _redact_article_preamble(el)
            else:
                el.tail = None
            for child in list(el):
                _walk(child, inside_allowed_section=False)
            return

        for child in list(el):
            _walk(child, inside_allowed_section=False)

    _walk(root, inside_allowed_section=False)
    return ET.tostring(root, encoding="unicode")


# Bump when the reader-index redaction rules change, so clients holding an older
# anonymous payload refetch it instead of revalidating it with a 304.
READER_INDEX_REDACTION_VERSION = 5


def _visible_text_anchors(root: ET.Element, allowed: set[str]) -> set[str]:
    """``"<container>/<t>"`` keys of the `<text>` elements that survive
    `redact_agreement_xml` for the same caller.

    Containers and ordinals follow the enricher's walk exactly
    (etl/src/etl/domain/reader_index/texts.py, `_collect_texts`): a section or article with
    a uuid opens a container, anything else keeps its parent's, and each container
    counts its `<text>` elements in document order. Visibility follows
    `redact_agreement_xml`: a section's body survives only inside an allowed section,
    an article keeps its own text only on a direct hit, and region text outside articles
    stays. Callers keep only anchors found here, so a shape either walk misreads is
    hidden rather than shown."""
    visible: set[str] = set()
    counters: dict[str, int] = {}

    def _walk(el: ET.Element, container: str, mode: str) -> None:
        # mode: "open" (outside articles), "allowed" (inside an allowed section),
        # "article" (an article's own content, outside its sections), "hidden"
        for child in el:
            if child.tag == "text":
                t = counters.get(container, 0)
                counters[container] = t + 1
                if mode in ("open", "allowed"):
                    visible.add(f"{container}/{t}")
                continue
            uuid = child.attrib.get("uuid")
            name = _local_name(child.tag).lower()
            if mode == "allowed" or mode == "hidden":
                child_mode = mode
            elif name == "section":
                child_mode = "allowed" if uuid in allowed else "hidden"
            elif mode == "article":
                # an article's non-section children are removed whole
                child_mode = "hidden"
            elif name == "article":
                child_mode = "open" if uuid in allowed else "article"
            else:
                child_mode = "open"
            child_container = uuid if child.tag in ("section", "article") and uuid else container
            _walk(child, child_container, child_mode)

    for region in root:
        if region.tag == "metadata":
            continue
        _walk(region, region.tag, "open")
    return visible


def redact_reader_index(
    payload: dict[str, Any],
    xml_content: str,
    *,
    focus_section_uuid: str | None,
    neighbor_sections: int,
) -> dict[str, Any]:
    """The reader index an anonymous caller may see next to the XML that
    `redact_agreement_xml` gives them (design/smart-reader.md, Section 6.4).

    Term uses and cross-references outside the visible text are dropped. A
    declaration outside it becomes ``{"redacted": true, "label": "Section 1.1"}``, so
    the reader can say where a term is defined without showing the definition. Each term
    keeps the number of its uses in the whole agreement, without their places.
    Outline titles that quote hidden text (subsections, attachment headings) are
    blanked; section and article titles stay, as they do in the redacted XML."""
    root = DET.fromstring(xml_content)
    allowed = _allowed_section_uuids(
        root, focus_section_uuid=focus_section_uuid, neighbor_sections=neighbor_sections
    )
    visible = _visible_text_anchors(root, allowed)
    out = copy.deepcopy(payload)

    def _is_visible(anchor: object) -> bool:
        return isinstance(anchor, dict) and f"{anchor.get('s')}/{anchor.get('t')}" in visible

    use_counts = Counter(use[2] for row in out.get("uses", {}).values() for use in row)
    for term in out.get("terms", []):
        term["use_count"] = use_counts[term.get("id")]
        term["decls"] = [
            d if _is_visible(d.get("anchor")) else {"redacted": True, "label": d.get("in")}
            for d in term.get("decls", [])
        ]
    out["uses"] = {key: row for key, row in out.get("uses", {}).items() if key in visible}
    out["xrefs"] = [x for x in out.get("xrefs", []) if _is_visible(x.get("at"))]

    def _blank_titles(nodes: list[dict[str, Any]]) -> None:
        for node in nodes:
            anchor = node.get("anchor")
            quotes_text = isinstance(anchor, dict) and "t" in anchor
            if quotes_text and not _is_visible(anchor):
                node["title"] = ""
            _blank_titles(node.get("children", []))

    _blank_titles(out.get("outline", []))
    out["is_redacted"] = True
    return out
