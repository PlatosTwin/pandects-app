"""suggest_clause_families against the taxonomy that the site serves.

The tree is built from the pack files in etl/taxonomy, the source of the served
taxonomy tables, so a renamed or removed node fails here before it is released.
"""

import unittest
from functools import cache
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch

import yaml

from backend.mcp.tools import shared
from backend.mcp.tools.shared import _TaxonomyEntry, _match_form
from backend.mcp.tools.taxonomy_aliases import NARROWER_ALIASES, TAXONOMY_ALIASES, UNLABELED_GROUP_IDS

_PACK_ROOT = Path(__file__).resolve().parents[2] / "etl" / "taxonomy"
_PACK_BY_TAXONOMY = {"clauses": "ma", "tax_clauses": "tax"}

# (concept, the node that must rank first). A group ranks first where its label is the
# concept: a filter on a group includes every node below it.
_CLAUSE_CASES = (
    ("termination fee", "ma.termination.fee.target"),
    ("break-up fee", "ma.termination.fee.target"),
    ("reverse termination fee", "ma.termination.fee.reverse"),
    ("Reverse Termination Fees", "ma.termination.fee.reverse"),
    ("MAE", "ma.mae.definition"),
    ("material adverse effect", "ma.mae.definition"),
    ("MAE carveouts", "ma.mae.carveout"),
    ("disproportionate effects", "ma.mae.disproportionate_effect"),
    ("no-shop", "ma.noshop.non_solicitation"),
    ("go-shop", "ma.noshop.go_shop"),
    ("matching rights", "ma.recommendation.match_right"),
    ("fiduciary out", "ma.recommendation.change_superior_proposal"),
    ("intervening event", "ma.recommendation.change_intervening_event"),
    ("earnout", "ma.consideration.earnout"),
    ("earn-out", "ma.consideration.earnout"),
    ("escrow", "ma.indemn.escrow"),
    ("R&W insurance", "ma.nav.indemnification.insurance"),
    ("representations and warranties insurance", "ma.indemn.rwi"),
    ("specific performance", "ma.specific_performance"),
    ("outside date", "ma.termination.outside_date"),
    ("drop-dead date", "ma.termination.outside_date"),
    ("drag-along", "ma.approval.voting_agreements"),
    ("appraisal rights", "ma.exchange.dissenting_shares"),
    ("HSR", "ma.regulatory.antitrust_filings"),
    ("HSR filing", "ma.regulatory.antitrust_filings"),
    ("hell or high water", "ma.regulatory.remedies"),
    ("CFIUS", "ma.regulatory.cfius"),
    ("non-compete", "ma.restrictive.non_compete"),
    ("D&O indemnification", "ma.dando.indemnification"),
    ("D&O tail insurance", "ma.dando.tail_insurance"),
    ("sandbagging", "ma.indemn.sandbagging"),
    ("fraud carveout", "ma.def.fraud"),
    ("fraud carve-out", "ma.def.fraud"),
    ("fraud exception", "ma.def.fraud"),
    ("fiduciary termination right", "ma.termination.right.superior_proposal"),
    ("benefit of the bargain", "ma.termination.willful_breach_liability"),
    ("working capital adjustment", "ma.price_adjustment.mechanism"),
    ("debt financing cooperation", "ma.financing.cooperation"),
    ("guaranties", "ma.financing.limited_guarantee"),
    ("limited guaranty", "ma.financing.limited_guarantee"),
    ("listing", "ma.listing.stock_exchange"),
    ("governing law", "ma.governing_law"),
    ("choice of law", "ma.governing_law"),
    ("definitions", "ma.nav.definitions"),
    ("release", "ma.release"),
    ("indemnification cap", "ma.indemn.cap"),
    ("materiality scrape", "ma.indemn.materiality_scrape"),
    ("reasonable best efforts", "ma.efforts.general"),
    ("anti-assignment", "ma.assignment"),
    ("cash on hand", "ma.financing.structure"),
    ("Rights Agreement", "ma.takeover.rights_plan"),
    ("cap on indemnification", "ma.indemn.cap"),
    ("registration rights", "ma.consideration.buyer_securities"),
    ("registration rights agreement", "ma.consideration.buyer_securities"),
    ("cap on indemnity", "ma.indemn.cap"),
    ("indemnity cap", "ma.indemn.cap"),
)
_TAX_CASES = (
    ("338(h)(10)", "tax.election.338h10"),
    ("338(h)(10) election", "tax.election.338h10"),
    ("336(e)", "tax.election.338h10"),
    ("section 336(e) election", "tax.election.338h10"),
    ("transfer taxes", "tax.nav.transfer_withholding.transfer"),
    ("straddle periods", "tax.nav.indemnity.straddle"),
    ("tax contests", "tax.nav.compliance.contests"),
    ("FIRPTA", "tax.rep.firpta"),
    ("FIRPTA certificate", "tax.withholding.form_delivery"),
    ("Section 382", "tax.attribute.section_382"),
    ("tax-free reorganization", "tax.treatment.reorganization"),
    ("purchase price allocation", "tax.nav.deal.allocation"),
    ("tax refunds", "tax.refund.ownership"),
    ("net operating losses", "tax.attribute.nol"),
)
# The cases above whose label covers more than the concept.
_PROXY_CONCEPTS = frozenset(
    {
        "specific performance",
        "drag-along",
        "HSR",
        "HSR filing",
        "hell or high water",
        "CFIUS",
        "fraud carveout",
        "fraud carve-out",
        "fraud exception",
        "benefit of the bargain",
        "working capital adjustment",
        "limited guaranty",
        "reasonable best efforts",
        "338(h)(10)",
        "338(h)(10) election",
        "336(e)",
        "section 336(e) election",
        "FIRPTA certificate",
        "anti-assignment",
        "cash on hand",
        "registration rights",
        "registration rights agreement",
    }
)


@cache
def pack_entries(taxonomy: str) -> tuple[_TaxonomyEntry, ...]:
    """The pack's nodes as the backend reads them from the three level tables."""
    labels: dict[str, str] = {}
    parents: dict[str, str] = {}
    for path in sorted((_PACK_ROOT / _PACK_BY_TAXONOMY[taxonomy]).glob("*.yaml")):
        document = cast(dict[str, object], yaml.safe_load(path.read_text(encoding="utf-8")))
        nodes = [
            document["branch"],
            *cast(list[object], document.get("groups") or []),
            *cast(list[object], document.get("concepts") or []),
        ]
        for node in cast(list[dict[str, object]], nodes):
            node_id = cast(str, node["id"])
            labels[node_id] = cast(str, node["label"])
            if node.get("nav_parent"):
                parents[node_id] = cast(str, node["nav_parent"])

    def label_path(node_id: str) -> tuple[str, ...]:
        parent = parents.get(node_id)
        above = label_path(parent) if parent else ()
        return (*above, labels[node_id])

    entries = [_TaxonomyEntry(node_id, label, label_path(node_id)) for node_id, label in labels.items()]
    return tuple(sorted(entries, key=lambda entry: (len(entry.path), entry.path)))


def suggest(concept: str, taxonomy: str) -> list[dict[str, object]]:
    with patch.object(shared, "_taxonomy_entries", return_value=list(pack_entries(taxonomy))):
        return shared._ranked_taxonomy_matches(
            deps=MagicMock(), concept=concept, taxonomy=taxonomy, top_k=5
        )


class TaxonomyAliasTests(unittest.TestCase):
    def test_common_concepts_rank_the_right_node_first(self) -> None:
        for taxonomy, cases in (("clauses", _CLAUSE_CASES), ("tax_clauses", _TAX_CASES)):
            for concept, expected in cases:
                with self.subTest(concept=concept):
                    matches = suggest(concept, taxonomy)
                    ranked = [match["standard_id"] for match in matches]
                    self.assertEqual(ranked[0], expected, ranked)
                    self.assertEqual(matches[0]["fit"], "proxy" if concept in _PROXY_CONCEPTS else "canonical")
                    self.assertEqual(matches[0]["confidence"], "high")

    def test_a_label_broader_than_the_concept_says_so(self) -> None:
        for concept, taxonomy, expected in (
            ("section 338(h)(10) election", "tax_clauses", "tax.election.338h10"),
            ("Section 338", "tax_clauses", "tax.election.338h10"),
            ("W-9", "tax_clauses", "tax.withholding.form_delivery"),
            ("reasonable best efforts", "clauses", "ma.efforts.general"),
            # The label of another node holds the word too, and does not come first.
            ("waiver", "clauses", "ma.amendment"),
        ):
            with self.subTest(concept=concept):
                matches = suggest(concept, taxonomy)
                self.assertEqual((matches[0]["standard_id"], matches[0]["fit"]), (expected, "proxy"))
                self.assertIn("broader than the concept", str(matches[0]["scope_note"]))
                coverage, note = shared._taxonomy_coverage(matches)
                self.assertEqual(coverage, "proxy")
                self.assertIn("broader than the concept", note)

    def test_a_concept_inside_one_part_of_a_combined_label_is_a_proxy(self) -> None:
        for concept, taxonomy, expected in (
            ("paying agent", "clauses", "ma.exchange.procedures"),
            ("fractional shares", "clauses", "ma.exchange.procedures"),
            ("counterparts", "clauses", "ma.severability"),
            ("severability", "clauses", "ma.severability"),
            ("compliance with laws", "clauses", "ma.rep.compliance_permits"),
            ("permits", "clauses", "ma.rep.compliance_permits"),
            ("remedies cumulative", "clauses", "ma.specific_performance"),
            ("sanctions", "clauses", "ma.rep.anti_corruption_sanctions"),
            ("trade controls", "clauses", "ma.rep.anti_corruption_sanctions"),
            ("holdback", "clauses", "ma.indemn.escrow"),
            ("NCTI", "tax_clauses", "tax.international.cfc"),
            ("Subpart F", "tax_clauses", "tax.international.cfc"),
        ):
            with self.subTest(concept=concept):
                first = suggest(concept, taxonomy)[0]
                self.assertEqual((first["standard_id"], first["fit"]), (expected, "proxy"))
        # The whole label, and a part that names all of it, are still a direct fit.
        for concept, expected in (
            ("Severability; Counterparts", "ma.severability"),
            ("dissenting shares", "ma.exchange.dissenting_shares"),
            ("merger consideration", "ma.consideration.merger_consideration"),
        ):
            with self.subTest(concept=concept):
                first = suggest(concept, "clauses")[0]
                self.assertEqual((first["standard_id"], first["fit"]), (expected, "canonical"))

    def test_no_narrower_alias_repeats_a_part_of_its_label(self) -> None:
        for taxonomy in _PACK_BY_TAXONOMY:
            for entry in pack_entries(taxonomy):
                parts = {_match_form(part) for part in shared._label_parts(entry)}
                repeated = [
                    alias
                    for alias in NARROWER_ALIASES.get(entry.standard_id, ())
                    if _match_form(alias) in parts
                ]
                self.assertEqual(repeated, [], entry.standard_id)

    def test_the_other_taxonomy_is_named_when_its_label_is_broader(self) -> None:
        from backend.mcp.tools import handlers

        deps = MagicMock()

        def entries(*, l1_model: object, **_: object) -> list[_TaxonomyEntry]:
            return list(pack_entries("tax_clauses" if l1_model is deps.TaxClauseTaxonomyL1 else "clauses"))

        with patch.object(shared, "_taxonomy_entries", side_effect=entries):
            result = handlers._suggest_clause_families(
                deps,
                principal=MagicMock(scopes=frozenset({"sections:search"})),
                payload={"concept": "338(h)(10) election"},
            )
        content = cast(dict[str, object], result.structured_content)
        self.assertIn("call again with taxonomy='tax_clauses'", str(content["coverage_note"]))
        self.assertIn("tax.election.338h10", str(content["coverage_note"]))

    def test_no_alias_is_the_label_of_another_node(self) -> None:
        # Only an equal name scores 1.0, so each label ranks its own node first
        # as long as no other node claims that name as an alias.
        for taxonomy in _PACK_BY_TAXONOMY:
            entries = pack_entries(taxonomy)
            node_by_label = {_match_form(entry.label): entry.standard_id for entry in entries}
            for entry in entries:
                for alias in shared._taxonomy_alias_terms(entry):
                    owner = node_by_label.get(_match_form(alias), entry.standard_id)
                    self.assertEqual(owner, entry.standard_id, alias)

    def test_canonical_coverage_means_that_the_first_match_is_canonical(self) -> None:
        concepts = [concept for concept, _ in (*_CLAUSE_CASES, *_TAX_CASES)]
        for taxonomy in _PACK_BY_TAXONOMY:
            labels = [entry.label for entry in pack_entries(taxonomy)]
            words = {word for label in labels for word in label.split() if len(word) > 3}
            for concept in (*concepts, *labels, *sorted(words)):
                matches = suggest(concept, taxonomy)
                is_canonical = shared._taxonomy_coverage(matches)[0] == "canonical"
                first_fit = matches[0]["fit"] if matches else None
                self.assertEqual(is_canonical, first_fit == "canonical", (taxonomy, concept))

    def test_a_word_of_a_longer_label_is_not_a_direct_fit(self) -> None:
        for concept, expected in (
            ("damages", "ma.damages_waiver"),
            ("vote", "ma.approval.force_the_vote"),
            ("remedies", "ma.regulatory.remedies"),
            ("antitrust efforts", "ma.regulatory.antitrust_filings"),
        ):
            with self.subTest(concept=concept):
                matches = suggest(concept, "clauses")
                self.assertEqual(matches[0]["standard_id"], expected)
                self.assertNotIn("canonical", [match["fit"] for match in matches])
                self.assertEqual(shared._taxonomy_coverage(matches)[0], "proxy")
        self.assertEqual(
            [match["standard_id"] for match in suggest("stockholder vote", "clauses") if match["fit"] == "canonical"],
            ["ma.rep.required_vote"],
        )

    def test_the_concept_notes_agree_with_the_suggestions(self) -> None:
        from backend.mcp.tools import _concept_notes_payload

        notes = [note for note in _concept_notes_payload() if note["representation"] == "taxonomy_assignment"]
        self.assertGreaterEqual(len(notes), 6)
        for note in notes:
            concept = cast(str, note["concept"])
            with self.subTest(concept=concept):
                self.assertEqual(suggest(concept, "clauses")[0]["fit"], note["canonical_or_proxy"])

    def test_a_group_without_labels_is_not_suggested(self) -> None:
        self.assertNotIn(
            "ma.nav.covenants.tax", [match["standard_id"] for match in suggest("tax matters", "clauses")]
        )
        self.assertNotEqual(shared._taxonomy_coverage(suggest("tax matters", "clauses"))[0], "canonical")
        self.assertEqual(suggest("transfer taxes", "tax_clauses")[0]["fit"], "canonical")

    def test_the_groups_without_labels_are_the_groups_without_children(self) -> None:
        groups: set[str] = set()
        parents: set[str] = set()
        for pack in _PACK_BY_TAXONOMY.values():
            for path in (_PACK_ROOT / pack).glob("*.yaml"):
                document = cast(dict[str, object], yaml.safe_load(path.read_text(encoding="utf-8")))
                document_groups = cast(list[dict[str, object]], document.get("groups") or [])
                concepts = cast(list[dict[str, object]], document.get("concepts") or [])
                groups.update(cast(str, node["id"]) for node in document_groups)
                parents.update(cast(str, node.get("nav_parent")) for node in (*document_groups, *concepts))
        self.assertEqual(groups - parents, UNLABELED_GROUP_IDS)

    def test_a_concept_outside_the_taxonomy_is_reported_as_weak(self) -> None:
        coverage, _ = shared._taxonomy_coverage(suggest("zzzq unrelated xyzzy", "clauses"))
        self.assertEqual(coverage, "weak")

    def test_every_alias_key_is_a_node(self) -> None:
        node_ids = {entry.standard_id for name in _PACK_BY_TAXONOMY for entry in pack_entries(name)}
        self.assertEqual(sorted({*TAXONOMY_ALIASES, *NARROWER_ALIASES} - node_ids), [])

    def test_an_alias_belongs_to_one_node(self) -> None:
        owners: dict[str, set[str]] = {}
        for aliases_by_node in (TAXONOMY_ALIASES, NARROWER_ALIASES):
            for node_id, aliases in aliases_by_node.items():
                for alias in aliases:
                    self.assertEqual(alias, alias.lower())
                    owners.setdefault(_match_form(alias), set()).add(node_id)
        self.assertEqual({alias: ids for alias, ids in owners.items() if len(ids) > 1}, {})
        for node_id, aliases in NARROWER_ALIASES.items():
            self.assertFalse(set(aliases) & set(TAXONOMY_ALIASES.get(node_id, ())), node_id)

    def test_the_tree_has_at_most_three_levels(self) -> None:
        # The served tables hold three levels, and the site and the API read no more.
        for taxonomy in _PACK_BY_TAXONOMY:
            self.assertLessEqual(max(len(entry.path) for entry in pack_entries(taxonomy)), 3)


if __name__ == "__main__":
    unittest.main()
