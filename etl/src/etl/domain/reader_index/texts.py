# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false, reportPrivateUsage=false
"""Text nodes: the anchor walk over ``<text>`` elements, UTF-16 offsets and the text hash."""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass

from etl.domain.reader_index.numbering import _roman_scheme, _section_num



# Regions whose text is indexed for term uses and cross-references. The table of
# contents and signature pages only produce noise (page numbers, party names).
_INDEXED_REGIONS = frozenset({"frontMatter", "body", "backMatter"})
_NON_TEXT_REGIONS = frozenset({"metadata"})
_CONTAINER_TAGS = frozenset({"section", "article"})
# The reader replaces these with a space before rendering; all are one UTF-16 unit.
_NON_BREAKING_RE = re.compile("[   ⁠﻿]")


@dataclass
class _Text:
    s: str  # container: section/article uuid or region tag
    t: int  # ordinal within the container
    region: str
    text: str  # entity-decoded, non-breaking spaces replaced (same length as rendered)
    section_key: str | None  # normalized number of the enclosing section, if any
    section_el: ET.Element | None
    utf16: list[int] | None = None  # code point -> UTF-16 offset table, None when all BMP
    section_label: str | None = None  # the section number as printed ("VIII.2" for key "8.2")

    def off(self, i: int) -> int:
        return self.utf16[i] if self.utf16 is not None else i

    def span(self, a: int, b: int) -> list[int]:
        return [self.off(a), self.off(b)]


def _utf16_table(text: str) -> list[int] | None:
    if all(ord(ch) < 0x10000 for ch in text):
        return None
    table = [0]
    acc = 0
    for ch in text:
        acc += 2 if ord(ch) > 0xFFFF else 1
        table.append(acc)
    return table


def _collect_texts(root: ET.Element) -> tuple[list[_Text], dict[ET.Element, _Text]]:
    texts: list[_Text] = []
    by_el: dict[ET.Element, _Text] = {}
    counters: Counter[str] = Counter()
    roman = _roman_scheme(root)

    def walk(el: ET.Element, region: str, container: str, sec_el: ET.Element | None) -> None:
        for child in el:
            if child.tag == "text":
                raw = child.text or ""
                norm = _NON_BREAKING_RE.sub(" ", raw)
                key = label = None
                if sec_el is not None and (num := _section_num(sec_el.get("title") or "", roman)):
                    key, label = num
                node = _Text(container, counters[container], region, norm, key, sec_el, _utf16_table(norm), label)
                counters[container] += 1
                texts.append(node)
                by_el[child] = node
                continue
            uuid = child.get("uuid")
            if child.tag in _CONTAINER_TAGS and uuid:
                walk(child, region, uuid, child if child.tag == "section" else sec_el)
            else:
                walk(child, region, container, sec_el)

    for region_el in root:
        if region_el.tag in _NON_TEXT_REGIONS:
            continue
        walk(region_el, region_el.tag, region_el.tag, None)
    return texts, by_el


def text_hash(xml: str) -> str:
    """SHA-256 over the document's text nodes, stored so an in-place rewrite of one
    XML version can be detected (attribute-only rewrites such as taxonomy standardId
    leave it alone). The asset does not compare it yet: today only those
    attribute-only rewrites keep a version number."""
    root = ET.fromstring(xml)
    h = hashlib.sha256()
    for el in root.iter("text"):
        h.update((el.text or "").encode("utf-8"))
        h.update(b"\x1e")
    return h.hexdigest()
