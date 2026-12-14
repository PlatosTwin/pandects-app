"""The stored transaction structure chart format (schema version 2) and its validator.

A chart is one JSON object per agreement. It states facts only: the entities,
who owns whom and when, the legal steps in order, what each step does, and what
consideration moves. It carries no layout. The frontend computes the drawing.

This module has no Flask or database imports, so the offline harness
(``backend/scripts/transaction_charts_run.py``) and the API share one validator.
The format is described for chart writers in
``backend/transaction_charts/CHART_FORMAT.md``. Keep the two in step.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import cast

SCHEMA_VERSION = 2

STRUCTURE_TYPES: tuple[str, ...] = (
    "reverse_triangular_merger",
    "forward_triangular_merger",
    "direct_merger",
    "two_step_merger",
    "tender_offer_and_merger",
    "double_dummy_merger",
    "stock_purchase",
    "equity_purchase",
    "asset_purchase",
    "de_spac",
    "scheme_of_arrangement",
    "multi_step",
    "other",
)

FEATURES: tuple[str, ...] = (
    "up_c",
    "domestication",
    "holding_company_reorganization",
    "rollover",
    "cvr",
    "earnout",
    "pipe",
    "tax_receivable_agreement",
    "spin_off",
)

ENTITY_ROLES: tuple[str, ...] = (
    "acquirer",
    "acquirer_parent",
    "acquirer_holders",
    "merger_sub",
    "holdco",
    "spac",
    "spac_holders",
    "sponsor",
    "investor",
    "target",
    "target_holders",
    "seller",
    "target_subsidiary",
    "operating_company",
    "other",
)

ENTITY_TYPES: tuple[str, ...] = (
    "corporation",
    "llc",
    "limited_partnership",
    "partnership",
    "company",
    "trust",
    "individual",
    "group",
    "business",
    "other",
)

ACTION_KINDS: tuple[str, ...] = (
    "merger",
    "share_transfer",
    "asset_transfer",
    "contribution",
    "distribution",
    "issuance",
    "redemption",
    "conversion",
    "other",
)

CONSIDERATION_KINDS: tuple[str, ...] = (
    "cash",
    "stock",
    "cash_and_stock",
    "units",
    "cvr",
    "notes",
    "assumed_liabilities",
    "other",
)

MAX_ENTITIES = 16
MAX_STEPS = 8
MAX_OWNERSHIP = 40
MAX_FLOWS_PER_STEP = 8
MAX_NAME = 120
MAX_TERM = 40
MAX_LABEL = 160
MAX_TITLE = 80
MAX_DESCRIPTION = 700
MAX_SUMMARY = 500
MAX_NOTE = 400
MAX_LIST_NOTES = 8

_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)

# Structure types that must contain at least one action of the given kind.
_REQUIRED_ACTION_KIND: dict[str, str] = {
    "reverse_triangular_merger": "merger",
    "forward_triangular_merger": "merger",
    "direct_merger": "merger",
    "two_step_merger": "merger",
    "tender_offer_and_merger": "merger",
    "double_dummy_merger": "merger",
    "stock_purchase": "share_transfer",
    "equity_purchase": "share_transfer",
    "asset_purchase": "asset_transfer",
}
_MIN_STEPS: dict[str, int] = {
    "two_step_merger": 2,
    "tender_offer_and_merger": 2,
}


@dataclass
class ChartValidation:
    """The result of validating one raw chart.

    ``chart`` is the cleaned chart and is set only when ``errors`` is empty. A
    chart with errors is never served and never accepted by the harness.
    """

    chart: dict[str, object] | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.chart is not None and not self.errors


class _Collector:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)


def _clean_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = re.sub(r"\s+", " ", value).strip()
    return cleaned or None


def _required_text(
    out: _Collector, value: object, *, where: str, limit: int
) -> str | None:
    cleaned = _clean_text(value)
    if cleaned is None:
        out.error(f"{where}: required text is missing")
        return None
    if len(cleaned) > limit:
        out.error(f"{where}: {len(cleaned)} characters, limit {limit}")
        return None
    return cleaned


def _optional_text(
    out: _Collector, value: object, *, where: str, limit: int
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        out.error(f"{where}: must be a string or null")
        return None
    cleaned = _clean_text(value)
    if cleaned is not None and len(cleaned) > limit:
        out.error(f"{where}: {len(cleaned)} characters, limit {limit}")
        return None
    return cleaned


def _enum(
    out: _Collector, value: object, allowed: tuple[str, ...], *, where: str
) -> str | None:
    if isinstance(value, str) and value in allowed:
        return value
    out.error(f"{where}: {value!r} is not one of {', '.join(allowed)}")
    return None


def _dict_list(out: _Collector, value: object, *, where: str) -> list[dict[str, object]]:
    if value is None:
        return []
    if not isinstance(value, list):
        out.error(f"{where}: must be a list")
        return []
    items: list[dict[str, object]] = []
    for index, entry in enumerate(cast(list[object], value)):
        if isinstance(entry, dict):
            items.append(cast(dict[str, object], entry))
        else:
            out.error(f"{where}[{index}]: must be an object")
    return items


def _text_list(
    out: _Collector, value: object, *, where: str, limit: int, max_items: int
) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        out.error(f"{where}: must be a list of strings")
        return []
    items: list[str] = []
    for index, entry in enumerate(cast(list[object], value)):
        cleaned = _required_text(out, entry, where=f"{where}[{index}]", limit=limit)
        if cleaned is not None and cleaned not in items:
            items.append(cleaned)
    if len(items) > max_items:
        out.error(f"{where}: {len(items)} items, limit {max_items}")
    return items


def _unknown_keys(
    out: _Collector, entry: dict[str, object], allowed: set[str], *, where: str
) -> None:
    extra = sorted(set(entry) - allowed)
    if extra:
        out.error(f"{where}: unknown field(s) {', '.join(extra)}")


_BECOMES_FIELDS = ("name", "term", "entity_type", "jurisdiction")


def _becomes(out: _Collector, value: object, *, where: str) -> dict[str, object] | None:
    """What a conversion makes of the entity: a new name, term, type or jurisdiction."""
    if value is None:
        return None
    if not isinstance(value, dict):
        out.error(f"{where}: must be an object or null")
        return None
    entry = cast(dict[str, object], value)
    _unknown_keys(out, entry, set(_BECOMES_FIELDS), where=where)
    errors_before = len(out.errors)
    entity_type = entry.get("entity_type")
    becomes: dict[str, object] = {
        "name": _optional_text(out, entry.get("name"), where=f"{where}.name", limit=MAX_NAME),
        "term": _optional_text(out, entry.get("term"), where=f"{where}.term", limit=MAX_TERM),
        "entity_type": None
        if entity_type is None
        else _enum(out, entity_type, ENTITY_TYPES, where=f"{where}.entity_type"),
        "jurisdiction": _optional_text(
            out, entry.get("jurisdiction"), where=f"{where}.jurisdiction", limit=MAX_TERM
        ),
    }
    if all(becomes[name] is None for name in _BECOMES_FIELDS):
        # An invalid field already has its own error. Otherwise nothing was
        # given: no field, or only blank text.
        if len(out.errors) == errors_before:
            out.error(f"{where}: give at least one of {', '.join(_BECOMES_FIELDS)}, or leave it out")
        return None
    return becomes


def _has_cycle(edges: list[tuple[str, str]]) -> bool:
    children: dict[str, list[str]] = {}
    for parent, child in edges:
        children.setdefault(parent, []).append(child)
    state: dict[str, int] = {}

    def visit(node: str) -> bool:
        state[node] = 1
        for nxt in children.get(node, []):
            mark = state.get(nxt, 0)
            if mark == 1 or (mark == 0 and visit(nxt)):
                return True
        state[node] = 2
        return False

    return any(state.get(node, 0) == 0 and visit(node) for node in list(children))


def validate_chart(
    raw: object,
    *,
    agreement_uuid: str | None = None,
    known_section_uuids: set[str] | None = None,
) -> ChartValidation:
    """Validate and clean one raw chart.

    ``agreement_uuid``, when given, must equal the chart's own. When
    ``known_section_uuids`` is given, every cited section must be in it.
    """
    out = _Collector()
    if not isinstance(raw, dict):
        return ChartValidation(None, ["chart: must be a JSON object"], [])
    data = cast(dict[str, object], raw)
    _unknown_keys(
        out,
        data,
        {
            "schema_version",
            "agreement_uuid",
            "structure_type",
            "features",
            "summary",
            "entities",
            "steps",
            "ownership",
            "actions",
            "consideration",
            "notes",
            "uncertainty",
            "provenance",
        },
        where="chart",
    )

    if data.get("schema_version") != SCHEMA_VERSION:
        out.error(f"schema_version: must be {SCHEMA_VERSION}")

    chart_uuid = data.get("agreement_uuid")
    if not isinstance(chart_uuid, str) or not _UUID_RE.match(chart_uuid):
        out.error("agreement_uuid: must be a lowercase UUID")
        chart_uuid = None
    elif agreement_uuid is not None and chart_uuid != agreement_uuid:
        out.error(f"agreement_uuid: {chart_uuid} does not match {agreement_uuid}")

    structure_type = _enum(
        out, data.get("structure_type"), STRUCTURE_TYPES, where="structure_type"
    )

    features: list[str] = []
    raw_features = data.get("features")
    if raw_features is not None and not isinstance(raw_features, list):
        out.error("features: must be a list")
    elif isinstance(raw_features, list):
        for index, entry in enumerate(cast(list[object], raw_features)):
            feature = _enum(out, entry, FEATURES, where=f"features[{index}]")
            if feature is not None and feature not in features:
                features.append(feature)

    summary = _required_text(out, data.get("summary"), where="summary", limit=MAX_SUMMARY)

    # ── Steps ─────────────────────────────────────────────────────────────
    steps: list[dict[str, object]] = []
    step_index: dict[str, int] = {}
    for index, entry in enumerate(_dict_list(out, data.get("steps"), where="steps")):
        where = f"steps[{index}]"
        # ``order`` is accepted and recomputed, so a cleaned chart validates again.
        _unknown_keys(
            out, entry, {"id", "order", "title", "description", "timing", "sections"}, where=where
        )
        step_id = entry.get("id")
        if not isinstance(step_id, str) or not _ID_RE.match(step_id):
            out.error(f"{where}.id: must match {_ID_RE.pattern}")
            continue
        if step_id in step_index:
            out.error(f"{where}.id: duplicate id {step_id!r}")
            continue
        if step_id == "post":
            # The page uses this name for the post-closing panel.
            out.error(f"{where}.id: 'post' is reserved")
            continue
        sections: list[str] = []
        raw_sections = entry.get("sections")
        if raw_sections is not None and not isinstance(raw_sections, list):
            out.error(f"{where}.sections: must be a list of section UUIDs")
        elif isinstance(raw_sections, list):
            for item in cast(list[object], raw_sections):
                if not isinstance(item, str) or not _UUID_RE.match(item):
                    out.error(f"{where}.sections: {item!r} is not a section UUID")
                elif known_section_uuids is not None and item not in known_section_uuids:
                    out.error(f"{where}.sections: {item} is not a section of this agreement")
                elif item not in sections:
                    sections.append(item)
        if not sections:
            out.warn(f"{where}: cites no section of the agreement")
        step_index[step_id] = len(steps)
        steps.append(
            {
                "id": step_id,
                "order": len(steps) + 1,
                "title": _required_text(out, entry.get("title"), where=f"{where}.title", limit=MAX_TITLE),
                "description": _required_text(
                    out, entry.get("description"), where=f"{where}.description", limit=MAX_DESCRIPTION
                ),
                "timing": _optional_text(out, entry.get("timing"), where=f"{where}.timing", limit=MAX_TITLE),
                "sections": sections,
            }
        )
    if not steps:
        out.error("steps: at least one step is required")
    if len(steps) > MAX_STEPS:
        out.error(f"steps: {len(steps)} steps, limit {MAX_STEPS}")

    def step_ref(value: object, *, where: str, required: bool) -> str | None:
        if value is None:
            if required:
                out.error(f"{where}: a step id is required")
            return None
        if not isinstance(value, str) or value not in step_index:
            out.error(f"{where}: unknown step {value!r}")
            return None
        return value

    # ── Entities ──────────────────────────────────────────────────────────
    entities: list[dict[str, object]] = []
    entity_by_id: dict[str, dict[str, object]] = {}
    for index, entry in enumerate(_dict_list(out, data.get("entities"), where="entities")):
        where = f"entities[{index}]"
        _unknown_keys(
            out,
            entry,
            {"id", "name", "term", "role", "entity_type", "jurisdiction", "note", "formed_in", "ceases_in"},
            where=where,
        )
        entity_id = entry.get("id")
        if not isinstance(entity_id, str) or not _ID_RE.match(entity_id):
            out.error(f"{where}.id: must match {_ID_RE.pattern}")
            continue
        if entity_id in entity_by_id:
            out.error(f"{where}.id: duplicate id {entity_id!r}")
            continue
        entity: dict[str, object] = {
            "id": entity_id,
            "name": _required_text(out, entry.get("name"), where=f"{where}.name", limit=MAX_NAME),
            "term": _optional_text(out, entry.get("term"), where=f"{where}.term", limit=MAX_TERM),
            "role": _enum(out, entry.get("role"), ENTITY_ROLES, where=f"{where}.role"),
            "entity_type": _enum(
                out, entry.get("entity_type"), ENTITY_TYPES, where=f"{where}.entity_type"
            ),
            "jurisdiction": _optional_text(
                out, entry.get("jurisdiction"), where=f"{where}.jurisdiction", limit=MAX_TERM
            ),
            "note": _optional_text(out, entry.get("note"), where=f"{where}.note", limit=MAX_LABEL),
            "formed_in": step_ref(entry.get("formed_in"), where=f"{where}.formed_in", required=False),
            "ceases_in": step_ref(entry.get("ceases_in"), where=f"{where}.ceases_in", required=False),
        }
        entity_by_id[entity_id] = entity
        entities.append(entity)
    if len(entities) < 2:
        out.error("entities: at least two entities are required")
    if len(entities) > MAX_ENTITIES:
        out.error(f"entities: {len(entities)} entities, limit {MAX_ENTITIES}")

    def entity_ref(value: object, *, where: str) -> str | None:
        if not isinstance(value, str) or value not in entity_by_id:
            out.error(f"{where}: unknown entity {value!r}")
            return None
        return value

    # ── Actions ───────────────────────────────────────────────────────────
    actions: list[dict[str, object]] = []
    for index, entry in enumerate(_dict_list(out, data.get("actions"), where="actions")):
        where = f"actions[{index}]"
        _unknown_keys(
            out, entry, {"step", "kind", "from", "to", "label", "survivor_term", "becomes"}, where=where
        )
        step_id = step_ref(entry.get("step"), where=f"{where}.step", required=True)
        kind = _enum(out, entry.get("kind"), ACTION_KINDS, where=f"{where}.kind")
        source = entity_ref(entry.get("from"), where=f"{where}.from")
        target = entity_ref(entry.get("to"), where=f"{where}.to")
        label = _required_text(out, entry.get("label"), where=f"{where}.label", limit=MAX_LABEL)
        survivor_term = _optional_text(
            out, entry.get("survivor_term"), where=f"{where}.survivor_term", limit=MAX_TERM
        )
        if survivor_term is not None and kind != "merger":
            out.error(f"{where}.survivor_term: only a merger has a survivor")
        if source is not None and source == target and kind != "conversion":
            out.error(f"{where}: from and to are the same entity; only a conversion may do that")
        if kind == "conversion" and source != target:
            out.error(f"{where}: a conversion has the same entity as from and to")
        becomes = _becomes(out, entry.get("becomes"), where=f"{where}.becomes")
        if becomes is not None and kind != "conversion":
            out.error(f"{where}.becomes: only a conversion changes an entity")
        if becomes is None and kind == "conversion" and "becomes" not in entry:
            out.warn(f"{where}: a conversion without becomes; later steps show the entity unchanged")
        if None in (step_id, kind, source, target, label):
            continue
        action: dict[str, object] = {
            "step": step_id,
            "kind": kind,
            "from": source,
            "to": target,
            "label": label,
            "survivor_term": survivor_term,
            "becomes": becomes,
        }
        if action in actions:
            out.error(f"{where}: repeats an earlier action")
            continue
        actions.append(action)

    # A merger ends the merging entity. Derive ``ceases_in`` from it, and
    # reject a chart that says otherwise.
    for action in actions:
        if action["kind"] != "merger":
            continue
        merged = entity_by_id[cast(str, action["from"])]
        step_id = cast(str, action["step"])
        stated = merged["ceases_in"]
        if stated is None:
            merged["ceases_in"] = step_id
        elif stated != step_id:
            out.error(
                f"entities.{merged['id']}: ceases_in is {stated!r} but it merges out in step {step_id!r}"
            )

    def first_step(entity_id: str) -> int:
        formed = entity_by_id[entity_id]["formed_in"]
        return step_index[cast(str, formed)] if isinstance(formed, str) else 0

    def last_step(entity_id: str) -> int | None:
        ceases = entity_by_id[entity_id]["ceases_in"]
        return step_index[cast(str, ceases)] if isinstance(ceases, str) else None

    for entity in entities:
        entity_id = cast(str, entity["id"])
        last = last_step(entity_id)
        if last is not None and last < first_step(entity_id):
            out.error(f"entities.{entity_id}: ceases before it is formed")

    def exists_in_step(entity_id: str, index: int) -> bool:
        last = last_step(entity_id)
        return first_step(entity_id) <= index and (last is None or index <= last)

    for index, action in enumerate(actions):
        at = step_index[cast(str, action["step"])]
        for end in ("from", "to"):
            entity_id = cast(str, action[end])
            if not exists_in_step(entity_id, at):
                out.error(
                    f"actions[{index}].{end}: {entity_id!r} does not exist in step {action['step']!r}"
                )

    # ── Consideration ─────────────────────────────────────────────────────
    consideration: list[dict[str, object]] = []
    for index, entry in enumerate(
        _dict_list(out, data.get("consideration"), where="consideration")
    ):
        where = f"consideration[{index}]"
        _unknown_keys(out, entry, {"step", "kind", "from", "to", "label"}, where=where)
        step_id = step_ref(entry.get("step"), where=f"{where}.step", required=True)
        kind = _enum(out, entry.get("kind"), CONSIDERATION_KINDS, where=f"{where}.kind")
        source = entity_ref(entry.get("from"), where=f"{where}.from")
        target = entity_ref(entry.get("to"), where=f"{where}.to")
        label = _required_text(out, entry.get("label"), where=f"{where}.label", limit=MAX_LABEL)
        if source is not None and source == target:
            out.error(f"{where}: from and to are the same entity")
        if None in (step_id, kind, source, target, label):
            continue
        at = step_index[cast(str, step_id)]
        for end, entity_id in (("from", source), ("to", target)):
            if not exists_in_step(cast(str, entity_id), at):
                out.error(f"{where}.{end}: {entity_id!r} does not exist in step {step_id!r}")
        consideration.append(
            {"step": step_id, "kind": kind, "from": source, "to": target, "label": label}
        )

    for step in steps:
        step_id = step["id"]
        count = sum(1 for a in actions if a["step"] == step_id) + sum(
            1 for c in consideration if c["step"] == step_id
        )
        if not any(a["step"] == step_id for a in actions):
            out.error(f"steps.{step_id}: has no action; every step must do something")
        if count > MAX_FLOWS_PER_STEP:
            out.error(
                f"steps.{step_id}: {count} actions and consideration flows, limit {MAX_FLOWS_PER_STEP}"
            )

    # ── Ownership ─────────────────────────────────────────────────────────
    ownership: list[dict[str, object]] = []
    for index, entry in enumerate(_dict_list(out, data.get("ownership"), where="ownership")):
        where = f"ownership[{index}]"
        _unknown_keys(out, entry, {"parent", "child", "label", "from_step", "until_step"}, where=where)
        parent = entity_ref(entry.get("parent"), where=f"{where}.parent")
        child = entity_ref(entry.get("child"), where=f"{where}.child")
        label = _optional_text(out, entry.get("label"), where=f"{where}.label", limit=MAX_TERM)
        from_step = step_ref(entry.get("from_step"), where=f"{where}.from_step", required=False)
        until_step = step_ref(entry.get("until_step"), where=f"{where}.until_step", required=False)
        if parent is None or child is None:
            continue
        if parent == child:
            out.error(f"{where}: an entity cannot own itself")
            continue
        if entry.get("from_step") is not None and from_step is None:
            continue
        if entry.get("until_step") is not None and until_step is None:
            continue
        # The edge is drawn in step panels ``start .. end`` (zero-based) and in
        # the post-closing panel when ``until_step`` is null.
        start = step_index[from_step] + 1 if from_step is not None else 0
        end = step_index[until_step] if until_step is not None else None
        if end is not None and end < start:
            out.error(f"{where}: until_step is not after from_step")
            continue
        for end_name, entity_id in (("parent", parent), ("child", child)):
            formed = first_step(entity_id)
            last = last_step(entity_id)
            if start < formed:
                out.error(
                    f"{where}.{end_name}: {entity_id!r} is formed in a later step; set from_step"
                )
            if last is not None and (end is None or end > last):
                out.error(
                    f"{where}.{end_name}: {entity_id!r} ceases in step "
                    f"{entity_by_id[entity_id]['ceases_in']!r}; set until_step to that step or an earlier one"
                )
        ownership.append(
            {
                "parent": parent,
                "child": child,
                "label": label,
                "from_step": from_step,
                "until_step": until_step,
            }
        )
    if len(ownership) > MAX_OWNERSHIP:
        out.error(f"ownership: {len(ownership)} edges, limit {MAX_OWNERSHIP}")

    def edges_in_panel(panel: int) -> list[tuple[str, str]]:
        """Ownership pairs in step panel ``panel``; ``len(steps)`` is post-closing."""
        pairs: list[tuple[str, str]] = []
        for edge in ownership:
            start = step_index[cast(str, edge["from_step"])] + 1 if edge["from_step"] else 0
            end = step_index[cast(str, edge["until_step"])] if edge["until_step"] else None
            if start <= panel and (end is None or panel <= end):
                pairs.append((cast(str, edge["parent"]), cast(str, edge["child"])))
        return pairs

    for panel in range(len(steps) + 1):
        pairs = edges_in_panel(panel)
        name = f"step {steps[panel]['id']!r}" if panel < len(steps) else "the post-closing structure"
        if len(set(pairs)) != len(pairs):
            out.error(f"ownership: the same parent and child appear twice in {name}")
        if _has_cycle(pairs):
            out.error(f"ownership: a cycle of ownership in {name}")

    if entities and all(entity["ceases_in"] is not None for entity in entities):
        out.error("entities: no entity survives closing, so there is no post-closing structure")

    # Every entity that survives closing should sit in the post-closing picture.
    post_pairs = edges_in_panel(len(steps))
    in_post = {entity_id for pair in post_pairs for entity_id in pair}
    for entity in entities:
        entity_id = cast(str, entity["id"])
        if entity["ceases_in"] is None and entity_id not in in_post:
            out.warn(
                f"entities.{entity_id}: survives closing but has no ownership edge in the post-closing structure"
            )

    # ── Structure-type checks ─────────────────────────────────────────────
    if structure_type is not None:
        required_kind = _REQUIRED_ACTION_KIND.get(structure_type)
        if required_kind and not any(a["kind"] == required_kind for a in actions):
            out.error(f"structure_type {structure_type}: needs at least one {required_kind} action")
        min_steps = _MIN_STEPS.get(structure_type, 1)
        if len(steps) < min_steps:
            out.error(f"structure_type {structure_type}: needs at least {min_steps} steps")
        if structure_type == "tender_offer_and_merger" and not any(
            a["kind"] == "share_transfer" for a in actions
        ):
            out.error("structure_type tender_offer_and_merger: needs a share_transfer action for the offer")
    if not consideration:
        out.warn("consideration: no consideration flow is recorded")

    notes = _text_list(out, data.get("notes"), where="notes", limit=MAX_NOTE, max_items=MAX_LIST_NOTES)
    uncertainty = _text_list(
        out, data.get("uncertainty"), where="uncertainty", limit=MAX_NOTE, max_items=MAX_LIST_NOTES
    )

    provenance: dict[str, object] | None = None
    raw_provenance = data.get("provenance")
    if raw_provenance is not None:
        if not isinstance(raw_provenance, dict):
            out.error("provenance: must be an object")
        else:
            prov = cast(dict[str, object], raw_provenance)
            _unknown_keys(out, prov, {"generator", "brief_version", "generated_at"}, where="provenance")
            provenance = {
                "generator": _optional_text(out, prov.get("generator"), where="provenance.generator", limit=MAX_TITLE),
                "brief_version": _optional_text(
                    out, prov.get("brief_version"), where="provenance.brief_version", limit=MAX_TERM
                ),
                "generated_at": _optional_text(
                    out, prov.get("generated_at"), where="provenance.generated_at", limit=MAX_TERM
                ),
            }

    if out.errors:
        return ChartValidation(None, out.errors, out.warnings)
    chart: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "agreement_uuid": chart_uuid,
        "structure_type": structure_type,
        "features": features,
        "summary": summary,
        "entities": entities,
        "steps": steps,
        "ownership": ownership,
        "actions": actions,
        "consideration": consideration,
        "notes": notes,
        "uncertainty": uncertainty,
        "provenance": provenance,
    }
    return ChartValidation(chart, [], out.warnings)


__all__ = [
    "ACTION_KINDS",
    "CONSIDERATION_KINDS",
    "ChartValidation",
    "ENTITY_ROLES",
    "ENTITY_TYPES",
    "FEATURES",
    "SCHEMA_VERSION",
    "STRUCTURE_TYPES",
    "validate_chart",
]
