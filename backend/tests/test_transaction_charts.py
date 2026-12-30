"""Stored transaction structure charts: validator, stores and the API route.

The example charts in ``backend/transaction_charts/examples`` are the fixtures.
No test calls a model or touches the main database.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest import mock

from flask import Flask
from flask_smorest import Api
from flask_sqlalchemy import SQLAlchemy

from backend.core.errors import register_error_handlers
from backend.routes.transaction_charts import (
    TransactionChartsDeps,
    register_transaction_charts_routes,
)
from backend.services.transaction_chart_schema import SCHEMA_VERSION, validate_chart
from backend.services.transaction_charts_service import (
    preview_chart,
    DirectoryChartStore,
    NullChartStore,
    TableChartStore,
    chart_store_from_env,
    get_chart_response,
    transaction_charts_enabled,
)

_EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "transaction_charts" / "examples"
_TWITTER_UUID = "d6c15dc7-cda7-5d37-8117-b09110544323"
_BEACON_UUID = "fd3a5351-fcb4-5a47-8635-76b0aafe998d"


def _load(uuid: str) -> dict[str, Any]:
    with (_EXAMPLES_DIR / f"{uuid}.json").open(encoding="utf-8") as handle:
        return cast(dict[str, Any], json.load(handle))


def _changed(uuid: str, change: Any) -> dict[str, Any]:
    chart = _load(uuid)
    change(chart)
    return chart


def _example_uuids() -> list[str]:
    return sorted(path.stem for path in _EXAMPLES_DIR.glob("*.json"))


class ChartValidatorTests(unittest.TestCase):
    def test_every_example_chart_is_valid(self) -> None:
        uuids = _example_uuids()
        self.assertGreaterEqual(len(uuids), 8)
        for uuid in uuids:
            with self.subTest(uuid=uuid):
                result = validate_chart(_load(uuid), agreement_uuid=uuid)
                self.assertEqual(result.errors, [])
                self.assertTrue(result.ok)
                assert result.chart is not None
                self.assertEqual(result.chart["schema_version"], SCHEMA_VERSION)
                self.assertEqual(result.chart["agreement_uuid"], uuid)

    def test_a_cleaned_chart_validates_again_unchanged(self) -> None:
        # The API validates the stored (cleaned) chart on every read.
        for uuid in _example_uuids():
            with self.subTest(uuid=uuid):
                first = validate_chart(_load(uuid), agreement_uuid=uuid)
                assert first.chart is not None
                second = validate_chart(copy.deepcopy(first.chart), agreement_uuid=uuid)
                self.assertEqual(second.errors, [])
                self.assertEqual(second.chart, first.chart)

    def test_steps_are_numbered_in_order(self) -> None:
        result = validate_chart(_load(_TWITTER_UUID), agreement_uuid=_TWITTER_UUID)
        assert result.chart is not None
        steps = cast(list[dict[str, Any]], result.chart["steps"])
        self.assertEqual([step["order"] for step in steps], list(range(1, len(steps) + 1)))

    def _errors_after(self, change: Any) -> list[str]:
        chart = _load(_TWITTER_UUID)
        change(chart)
        result = validate_chart(chart, agreement_uuid=_TWITTER_UUID)
        self.assertFalse(result.ok)
        self.assertIsNone(result.chart)
        return result.errors

    def test_rejects_a_chart_that_is_not_an_object(self) -> None:
        self.assertFalse(validate_chart([], agreement_uuid=_TWITTER_UUID).ok)
        self.assertFalse(validate_chart("chart", agreement_uuid=_TWITTER_UUID).ok)

    def test_rejects_unknown_fields(self) -> None:
        errors = self._errors_after(lambda chart: chart.update({"levels": [["parent"]]}))
        self.assertTrue(any("levels" in error for error in errors), errors)

    def test_rejects_an_unknown_structure_type(self) -> None:
        errors = self._errors_after(
            lambda chart: chart.update({"structure_type": "sideways_merger"})
        )
        self.assertTrue(any("structure_type" in error for error in errors), errors)

    def test_rejects_the_wrong_schema_version(self) -> None:
        errors = self._errors_after(lambda chart: chart.update({"schema_version": 1}))
        self.assertTrue(any("schema_version" in error for error in errors), errors)

    def test_rejects_a_chart_for_another_agreement(self) -> None:
        result = validate_chart(
            _load(_TWITTER_UUID), agreement_uuid="00000000-0000-0000-0000-000000000000"
        )
        self.assertFalse(result.ok)
        self.assertTrue(any("agreement_uuid" in error for error in result.errors))

    def test_rejects_a_reference_to_a_missing_entity(self) -> None:
        def change(chart: dict[str, Any]) -> None:
            chart["ownership"][0]["parent"] = "nobody"

        errors = self._errors_after(change)
        self.assertTrue(any("nobody" in error for error in errors), errors)

    def test_rejects_duplicate_entity_ids(self) -> None:
        def change(chart: dict[str, Any]) -> None:
            chart["entities"].append(copy.deepcopy(chart["entities"][0]))

        errors = self._errors_after(change)
        self.assertTrue(any("duplicate" in error.lower() for error in errors), errors)

    def test_rejects_an_ownership_cycle(self) -> None:
        def change(chart: dict[str, Any]) -> None:
            edge = chart["ownership"][0]
            chart["ownership"].append(
                {**copy.deepcopy(edge), "parent": edge["child"], "child": edge["parent"]}
            )

        errors = self._errors_after(change)
        self.assertTrue(any("cycle" in error.lower() for error in errors), errors)

    def test_rejects_a_merger_chart_without_a_merger(self) -> None:
        def change(chart: dict[str, Any]) -> None:
            chart["actions"] = [a for a in chart["actions"] if a["kind"] != "merger"]

        errors = self._errors_after(change)
        self.assertTrue(any("merger" in error for error in errors), errors)

    def test_rejects_a_chart_with_no_post_closing_structure(self) -> None:
        def change(chart: dict[str, Any]) -> None:
            last = chart["steps"][-1]["id"]
            for entity in chart["entities"]:
                entity["ceases_in"] = entity.get("ceases_in") or last

        errors = self._errors_after(change)
        self.assertTrue(any("survives closing" in error for error in errors), errors)

    def test_rejects_a_repeated_action_and_a_step_named_post(self) -> None:
        def repeat(chart: dict[str, Any]) -> None:
            chart["actions"].append(copy.deepcopy(chart["actions"][0]))

        errors = self._errors_after(repeat)
        self.assertTrue(any("repeats" in error for error in errors), errors)

        def rename(chart: dict[str, Any]) -> None:
            old = chart["steps"][0]["id"]
            text = json.dumps(chart).replace(f'"{old}"', '"post"')
            chart.clear()
            chart.update(json.loads(text))

        errors = self._errors_after(rename)
        self.assertTrue(any("reserved" in error for error in errors), errors)

    def test_a_conversion_states_what_the_entity_becomes(self) -> None:
        uuid = "fd3a5351-fcb4-5a47-8635-76b0aafe998d"
        result = validate_chart(_load(uuid), agreement_uuid=uuid)
        assert result.chart is not None
        actions = cast(list[dict[str, Any]], result.chart["actions"])
        conversion = next(a for a in actions if a["kind"] == "conversion")
        self.assertEqual(
            conversion["becomes"],
            {
                "name": "Beacon Street Group, Inc.",
                "term": None,
                "entity_type": "corporation",
                "jurisdiction": "Delaware",
            },
        )
        self.assertTrue(all(a["becomes"] is None for a in actions if a["kind"] != "conversion"))

        def bad(chart: dict[str, Any]) -> None:
            conv = next(a for a in chart["actions"] if a["kind"] == "conversion")
            conv["becomes"] = {"entity_type": "spaceship", "color": "red"}
            other = next(a for a in chart["actions"] if a["kind"] != "conversion")
            other["becomes"] = {"name": "New Name"}

        errors = validate_chart(_changed(uuid, bad), agreement_uuid=uuid).errors
        self.assertTrue(any("becomes: unknown field(s) color" in e for e in errors), errors)
        self.assertTrue(any("becomes.entity_type" in e for e in errors), errors)
        self.assertTrue(any("only a conversion changes" in e for e in errors), errors)
        # The invalid type has its own error; it is not reported a second time.
        self.assertFalse(any("at least one of" in e for e in errors), errors)

        def empty(chart: dict[str, Any]) -> None:
            conv = next(a for a in chart["actions"] if a["kind"] == "conversion")
            conv["becomes"] = {}

        errors = validate_chart(_changed(uuid, empty), agreement_uuid=uuid).errors
        self.assertTrue(any("at least one of" in e for e in errors), errors)

        def blank(chart: dict[str, Any]) -> None:
            conv = next(a for a in chart["actions"] if a["kind"] == "conversion")
            conv["becomes"] = {"name": "   ", "term": ""}

        errors = validate_chart(_changed(uuid, blank), agreement_uuid=uuid).errors
        self.assertTrue(any("at least one of" in e for e in errors), errors)

        def missing(chart: dict[str, Any]) -> None:
            conv = next(a for a in chart["actions"] if a["kind"] == "conversion")
            del conv["becomes"]

        warned = validate_chart(_changed(uuid, missing), agreement_uuid=uuid)
        self.assertTrue(warned.ok)
        self.assertTrue(any("without becomes" in w for w in warned.warnings), warned.warnings)

    def test_repeated_notes_are_kept_once(self) -> None:
        chart = _load(_TWITTER_UUID)
        chart["notes"] = ["Same note.", "Same note."]
        result = validate_chart(chart, agreement_uuid=_TWITTER_UUID)
        assert result.chart is not None
        self.assertEqual(result.chart["notes"], ["Same note."])

    def test_rejects_a_section_the_agreement_does_not_have(self) -> None:
        chart = _load(_TWITTER_UUID)
        cited = [uuid for step in chart["steps"] for uuid in step.get("sections", [])]
        self.assertTrue(cited)
        known = validate_chart(
            chart, agreement_uuid=_TWITTER_UUID, known_section_uuids=set(cited)
        )
        self.assertTrue(known.ok)
        unknown = validate_chart(
            chart, agreement_uuid=_TWITTER_UUID, known_section_uuids=set(cited[1:])
        )
        self.assertFalse(unknown.ok)
        self.assertTrue(any(cited[0] in error for error in unknown.errors))


class ChartStoreTests(unittest.TestCase):
    def test_directory_store_serves_a_valid_chart(self) -> None:
        payload = get_chart_response(
            DirectoryChartStore(_EXAMPLES_DIR), agreement_uuid=_TWITTER_UUID
        )
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["agreement_uuid"], _TWITTER_UUID)
        chart = cast(dict[str, Any], payload["chart"])
        self.assertEqual(chart["structure_type"], "reverse_triangular_merger")

    def test_missing_chart_is_not_available(self) -> None:
        missing = "00000000-0000-0000-0000-000000000000"
        for store in (NullChartStore(), DirectoryChartStore(_EXAMPLES_DIR)):
            payload = get_chart_response(store, agreement_uuid=missing)
            self.assertEqual(payload["status"], "not_available")
            self.assertIsNone(payload["chart"])

    def test_invalid_or_unreadable_file_is_not_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            broken = _load(_TWITTER_UUID)
            broken["structure_type"] = "sideways_merger"
            (directory / f"{_TWITTER_UUID}.json").write_text(json.dumps(broken), "utf-8")
            other = "11111111-1111-1111-1111-111111111111"
            (directory / f"{other}.json").write_text("{not json", "utf-8")
            not_utf8 = "44444444-4444-4444-4444-444444444444"
            (directory / f"{not_utf8}.json").write_bytes(b"\xff\xfe{}")
            store = DirectoryChartStore(directory)
            with self.assertLogs(
                "backend.services.transaction_charts_service", level="WARNING"
            ):
                self.assertEqual(
                    get_chart_response(store, agreement_uuid=_TWITTER_UUID)["status"],
                    "not_available",
                )
                for uuid in (other, not_utf8):
                    self.assertEqual(
                        get_chart_response(store, agreement_uuid=uuid)["status"],
                        "not_available",
                    )

    def test_table_store_reads_a_row_and_survives_a_missing_table(self) -> None:
        app = Flask(__name__)
        app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
        db = SQLAlchemy()
        db.init_app(app)
        store = TableChartStore(db=db)
        with app.app_context():
            # The serving database may not have the table: no chart, no error.
            with self.assertLogs(
                "backend.services.transaction_charts_service", level="WARNING"
            ):
                self.assertIsNone(store.load(_TWITTER_UUID))

            from sqlalchemy import text

            db.session.execute(
                text(
                    "CREATE TABLE transaction_charts ("
                    "agreement_uuid CHAR(36) PRIMARY KEY, chart_json TEXT NOT NULL)"
                )
            )
            db.session.execute(
                text("INSERT INTO transaction_charts VALUES (:uuid, :chart)"),
                {"uuid": _TWITTER_UUID, "chart": json.dumps(_load(_TWITTER_UUID))},
            )
            db.session.execute(
                text("INSERT INTO transaction_charts VALUES (:uuid, :chart)"),
                {"uuid": "11111111-1111-1111-1111-111111111111", "chart": "{not json"},
            )
            self.assertEqual(
                get_chart_response(store, agreement_uuid=_TWITTER_UUID)["status"], "ok"
            )
            with self.assertLogs(
                "backend.services.transaction_charts_service", level="WARNING"
            ):
                self.assertIsNone(store.load("11111111-1111-1111-1111-111111111111"))
            self.assertIsNone(store.load("22222222-2222-2222-2222-222222222222"))

    def test_store_and_flag_come_from_the_environment(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            for name in (
                "TRANSACTION_CHARTS_ENABLED",
                "TRANSACTION_CHARTS_SOURCE",
                "TRANSACTION_CHARTS_DIR",
            ):
                os.environ.pop(name, None)
            self.assertFalse(transaction_charts_enabled())
            self.assertIsInstance(chart_store_from_env(db=None), NullChartStore)

            os.environ["TRANSACTION_CHARTS_ENABLED"] = "1"
            self.assertTrue(transaction_charts_enabled())
            os.environ["TRANSACTION_CHARTS_SOURCE"] = "table"
            self.assertIsInstance(chart_store_from_env(db=None), TableChartStore)
            os.environ["TRANSACTION_CHARTS_SOURCE"] = "dir"
            with self.assertLogs(
                "backend.services.transaction_charts_service", level="WARNING"
            ):
                self.assertIsInstance(chart_store_from_env(db=None), NullChartStore)
            os.environ["TRANSACTION_CHARTS_DIR"] = str(_EXAMPLES_DIR)
            store = chart_store_from_env(db=None)
            self.assertEqual(store, DirectoryChartStore(_EXAMPLES_DIR))


class ChartRouteTests(unittest.TestCase):
    # Whether the fake access context reports a signed-in reader.
    signed_in: bool

    def setUp(self) -> None:
        app = Flask(__name__)
        app.config.update(
            API_TITLE="test", API_VERSION="v1", OPENAPI_VERSION="3.0.3", TESTING=True
        )
        public = {
            _TWITTER_UUID: {
                "target": "Twitter, Inc.",
                "acquirer": "X Holdings I, Inc.",
                "filing_date": "2022-04-26",
                "deal_type": "merger",
            },
            # Public agreement that has no stored chart.
            "33333333-3333-3333-3333-333333333333": {"target": "No Chart Co."},
        }
        public[_BEACON_UUID] = {"target": "Beacon Street Group, LLC"}
        self.signed_in = True
        deps = TransactionChartsDeps(
            chart_store=DirectoryChartStore(_EXAMPLES_DIR),
            agreement_metadata=lambda uuid: cast("dict[str, object] | None", public.get(uuid)),
            is_authenticated=lambda: self.signed_in,
        )
        Api(app).register_blueprint(register_transaction_charts_routes(deps=deps))
        register_error_handlers(app)
        self.client = app.test_client()

    def test_returns_the_chart_with_agreement_metadata(self) -> None:
        response = self.client.get(f"/v1/agreements/{_TWITTER_UUID}/transaction-chart")
        self.assertEqual(response.status_code, 200)
        body = cast(dict[str, Any], response.get_json())
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["agreement"]["target"], "Twitter, Inc.")
        self.assertEqual(body["chart"]["structure_type"], "reverse_triangular_merger")
        self.assertTrue(body["chart"]["entities"])

    def test_a_signed_in_reader_gets_the_whole_chart(self) -> None:
        response = self.client.get(f"/v1/agreements/{_BEACON_UUID}/transaction-chart")
        body = cast(dict[str, Any], response.get_json())
        stored = json.loads((_EXAMPLES_DIR / f"{_BEACON_UUID}.json").read_text())
        self.assertFalse(body["is_redacted"])
        self.assertEqual(body["hidden_steps"], 0)
        self.assertEqual(len(body["chart"]["steps"]), len(stored["steps"]))
        self.assertTrue(body["chart"]["notes"])
        self.assertIn("private", response.headers["Cache-Control"])

    def test_a_signed_out_reader_gets_only_the_first_step(self) -> None:
        self.signed_in = False
        response = self.client.get(f"/v1/agreements/{_BEACON_UUID}/transaction-chart")
        self.assertEqual(response.status_code, 200)
        self.assertIn("private", response.headers["Cache-Control"])
        self.assertIn("Cookie", response.headers["Vary"])
        body = cast(dict[str, Any], response.get_json())
        stored = json.loads((_EXAMPLES_DIR / f"{_BEACON_UUID}.json").read_text())
        chart = body["chart"]
        first = stored["steps"][0]["id"]
        later = {step["id"] for step in stored["steps"][1:]}
        self.assertTrue(later)
        self.assertTrue(body["is_redacted"])
        self.assertEqual(body["hidden_steps"], len(later))
        self.assertEqual([step["id"] for step in chart["steps"]], [first])
        self.assertEqual(chart["summary"], "")
        self.assertTrue(all(entity["note"] is None for entity in chart["entities"]))
        self.assertEqual(chart["notes"], [])
        self.assertEqual(chart["uncertainty"], [])
        # Nothing about a later step leaves the server.
        text = json.dumps(chart)
        for step_id in later:
            self.assertNotIn(f'"{step_id}"', text)
        self.assertTrue(all(a["step"] == first for a in chart["actions"]))
        self.assertTrue(all(c["step"] == first for c in chart["consideration"]))
        self.assertTrue(all(e["from_step"] is None for e in chart["ownership"]))
        # Every entity the preview names is one it draws.
        ids = {entity["id"] for entity in chart["entities"]}
        for edge in chart["ownership"]:
            self.assertLessEqual({edge["parent"], edge["child"]}, ids)
        for entry in [*chart["actions"], *chart["consideration"]]:
            self.assertLessEqual({entry["from"], entry["to"]}, ids)

    def test_a_one_step_preview_leaves_out_the_structure_after_closing(self) -> None:
        self.signed_in = False
        body = cast(
            dict[str, Any],
            self.client.get(f"/v1/agreements/{_TWITTER_UUID}/transaction-chart").get_json(),
        )
        stored = json.loads((_EXAMPLES_DIR / f"{_TWITTER_UUID}.json").read_text())
        self.assertEqual(len(stored["steps"]), 1)
        self.assertTrue(body["is_redacted"])
        self.assertEqual(body["hidden_steps"], 0)
        self.assertEqual(len(body["chart"]["steps"]), 1)
        self.assertTrue(any(e["from_step"] for e in stored["ownership"]))
        self.assertTrue(all(e["from_step"] is None for e in body["chart"]["ownership"]))

    def test_no_preview_names_a_step_it_leaves_out(self) -> None:
        for path in sorted(_EXAMPLES_DIR.glob("*.json")):
            stored = json.loads(path.read_text())
            uuid = stored["agreement_uuid"]
            with self.subTest(uuid=uuid):
                chart = validate_chart(stored, agreement_uuid=uuid).chart
                preview, hidden = preview_chart(chart)
                self.assertEqual(hidden, len(stored["steps"]) - 1)
                text = json.dumps(preview)
                for step in stored["steps"][1:]:
                    self.assertNotIn(f'"{step["id"]}"', text)
                # Free text that can describe the whole deal is not sent.
                self.assertEqual(preview["summary"], "")
                entities = cast("list[dict[str, Any]]", preview["entities"])
                self.assertTrue(all(e["note"] is None for e in entities))
                for entity in stored["entities"]:
                    if entity.get("note"):
                        self.assertNotIn(entity["note"], text)

    def test_accepts_an_uppercase_uuid(self) -> None:
        response = self.client.get(
            f"/v1/agreements/{_TWITTER_UUID.upper()}/transaction-chart"
        )
        self.assertEqual(response.status_code, 200)

    def test_public_agreement_without_a_chart_is_not_available(self) -> None:
        response = self.client.get(
            "/v1/agreements/33333333-3333-3333-3333-333333333333/transaction-chart"
        )
        self.assertEqual(response.status_code, 200)
        body = cast(dict[str, Any], response.get_json())
        self.assertEqual(body["status"], "not_available")
        self.assertIsNone(body["chart"])
        self.assertEqual(body["agreement"]["target"], "No Chart Co.")

    def test_unknown_agreement_and_bad_uuid_are_404(self) -> None:
        # An example chart exists for this uuid, but the agreement is not public.
        hidden = "e1bb572c-7064-51f3-9e8c-7b4dbecfe4b9"
        for path in (
            f"/v1/agreements/{hidden}/transaction-chart",
            "/v1/agreements/not-a-uuid/transaction-chart",
        ):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 404)
                self.assertIn("No agreement has this agreement_uuid.", response.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
