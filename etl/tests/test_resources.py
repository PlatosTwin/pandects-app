# pyright: reportAny=false
import unittest
from enum import Enum
from typing import cast
from unittest.mock import patch

import dagster as dg

from etl.defs.resources import (
    AIRepairAttemptPriority,
    DBResource,
    PipelineConfig,
    QueueRunMode,
    TaggingModel,
    TaxonomyMode,
    get_resources,
    load_pipeline_config,
)


class DBResourceTests(unittest.TestCase):
    def _db(self, password: str = "password") -> DBResource:
        return DBResource(
            host="127.0.0.1",
            port="3306",
            user="user",
            password=password,
            database="pdx",
        )

    def test_get_engine_enables_stale_connection_protection(self) -> None:
        with patch("etl.defs.resources.create_engine") as mock_create_engine:
            _ = self._db().get_engine()

        mock_create_engine.assert_called_once()
        self.assertEqual(
            mock_create_engine.call_args.kwargs,
            {"pool_pre_ping": True, "pool_recycle": 3600},
        )

    def test_get_engine_keeps_special_characters_in_password(self) -> None:
        engine = self._db(password="p@ss/w:rd%1").get_engine()

        self.assertEqual(engine.url.drivername, "mariadb+mysqldb")
        self.assertEqual(engine.url.username, "user")
        self.assertEqual(engine.url.password, "p@ss/w:rd%1")
        self.assertEqual(engine.url.host, "127.0.0.1")
        self.assertEqual(engine.url.port, 3306)
        self.assertEqual(engine.url.database, "pdx")

    def test_get_engine_returns_one_engine_per_resource(self) -> None:
        db = self._db()

        with patch("etl.defs.resources.create_engine") as mock_create_engine:
            first = db.get_engine()
            second = db.get_engine()

        self.assertIs(first, second)
        mock_create_engine.assert_called_once()

    def test_teardown_disposes_the_engine(self) -> None:
        db = self._db()

        with patch("etl.defs.resources.create_engine") as mock_create_engine:
            engine = db.get_engine()
            db.teardown_after_execution(cast(dg.InitResourceContext, cast(object, None)))
            replacement = db.get_engine()

        engine.dispose.assert_called_once_with()
        self.assertEqual(mock_create_engine.call_count, 2)
        self.assertIsNot(replacement, None)


class TaggingModelTests(unittest.TestCase):
    def test_model_is_cached(self) -> None:
        model = TaggingModel()
        fake_inference = object()

        with patch("etl.defs.resources.NERInference", return_value=fake_inference) as inference_cls:
            first = model.model()
            second = model.model()

        self.assertIs(first, fake_inference)
        self.assertIs(second, fake_inference)
        inference_cls.assert_called_once()
        self.assertEqual(inference_cls.call_args.kwargs["review_threshold"], 0.80)


class PipelineConfigResourceTests(unittest.TestCase):
    def test_get_resources_accepts_new_queue_and_openai_batch_keys(self) -> None:
        with patch(
            "etl.defs.resources._load_yaml_config",
            return_value={
                "queue_run_mode": "drain",
                "resume_openai_batches": False,
                "xml_enable_llm_verification": True,
                "ai_repair_attempt_priority": "attempted_first",
                "enable_section_taxonomy": True,
                "taxonomy_mode": "ml",
                "taxonomy_section_title_regex": "^governing",
                "taxonomy_llm_model": "gpt-5.4-mini",
                "taxonomy_llm_sections_per_request": 7,
                "tax_module_agreement_batch_size": 11,
                "enable_tax_taxonomy": True,
                "tax_module_llm_model": "gpt-5.4-mini",
                "tax_module_llm_clauses_per_request": 3,
                "tax_module_relabel_on_model_change": True,
            },
        ):
            resources = get_resources()

        pipeline_config = cast(PipelineConfig, resources["pipeline_config"])
        self.assertEqual(pipeline_config.queue_run_mode, QueueRunMode.DRAIN)
        self.assertFalse(pipeline_config.resume_openai_batches)
        self.assertTrue(pipeline_config.xml_enable_llm_verification)
        self.assertEqual(
            pipeline_config.ai_repair_attempt_priority,
            AIRepairAttemptPriority.ATTEMPTED_FIRST,
        )
        self.assertTrue(pipeline_config.enable_section_taxonomy)
        self.assertEqual(pipeline_config.taxonomy_mode, TaxonomyMode.ML)
        self.assertEqual(pipeline_config.taxonomy_section_title_regex, "^governing")
        self.assertEqual(pipeline_config.taxonomy_llm_model, "gpt-5.4-mini")
        self.assertEqual(pipeline_config.taxonomy_llm_sections_per_request, 7)
        self.assertEqual(pipeline_config.tax_module_agreement_batch_size, 11)
        self.assertTrue(pipeline_config.enable_tax_taxonomy)
        self.assertEqual(pipeline_config.tax_module_llm_model, "gpt-5.4-mini")
        self.assertEqual(pipeline_config.tax_module_llm_clauses_per_request, 3)
        self.assertTrue(pipeline_config.tax_module_relabel_on_model_change)

    def test_pipeline_config_defaults_taxonomy_to_llm(self) -> None:
        config = PipelineConfig()
        self.assertFalse(config.xml_enable_llm_verification)
        self.assertTrue(config.enable_section_taxonomy)
        self.assertEqual(config.taxonomy_mode, TaxonomyMode.LLM)
        self.assertIsNone(config.taxonomy_section_title_regex)
        self.assertEqual(config.taxonomy_llm_model, "gpt-5.4-mini")
        self.assertEqual(config.taxonomy_llm_sections_per_request, 5)
        self.assertEqual(config.tax_module_agreement_batch_size, 25)
        self.assertFalse(config.enable_tax_taxonomy)
        self.assertEqual(config.tax_module_llm_model, "gpt-5.4-mini")
        self.assertEqual(config.tax_module_llm_clauses_per_request, 5)
        self.assertFalse(config.tax_module_relabel_on_model_change)

    def test_get_resources_accepts_repo_pipeline_config_yaml(self) -> None:
        # Loads the real etl/configs/pipeline_config.yaml — the exact path the
        # Dagster code server takes at startup. Catches yaml keys the parsing
        # layer does not accept before they can crash a running deployment.
        resources = get_resources()

        self.assertIsInstance(resources["pipeline_config"], PipelineConfig)

    def test_get_resources_supports_every_pipeline_config_field(self) -> None:
        defaults = PipelineConfig()
        yaml_like: dict[str, object] = {}
        for name in PipelineConfig.model_fields:
            value = getattr(defaults, name)
            yaml_like[name] = value.value if isinstance(value, Enum) else value

        with patch("etl.defs.resources._load_yaml_config", return_value=yaml_like):
            resources = get_resources()

        pipeline_config = cast(PipelineConfig, resources["pipeline_config"])
        for name in PipelineConfig.model_fields:
            self.assertEqual(getattr(pipeline_config, name), getattr(defaults, name), name)

    def test_get_resources_parses_web_search_verify_recent_pending(self) -> None:
        with patch(
            "etl.defs.resources._load_yaml_config",
            return_value={"tx_metadata_web_search_verify_recent_pending": True},
        ):
            resources = get_resources()

        pipeline_config = cast(PipelineConfig, resources["pipeline_config"])
        self.assertTrue(pipeline_config.tx_metadata_web_search_verify_recent_pending)

    def test_get_resources_rejects_legacy_scope_keys(self) -> None:
        with patch(
            "etl.defs.resources._load_yaml_config",
            return_value={
                "scope": "batched",
                "resume_open_batches": True,
            },
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Unknown keys in resources.pipeline_config.config: resume_open_batches, scope",
            ):
                _ = get_resources()

    def test_require_single_batch_rejects_drain_mode(self) -> None:
        PipelineConfig(queue_run_mode=QueueRunMode.SINGLE_BATCH).require_single_batch("tx_metadata_asset")

        with self.assertRaises(ValueError) as raised:
            PipelineConfig(queue_run_mode=QueueRunMode.DRAIN).require_single_batch("tx_metadata_asset")

        self.assertEqual(
            str(raised.exception),
            "tx_metadata_asset requires pipeline_config.queue_run_mode='single_batch'.",
        )


if __name__ == "__main__":
    _ = unittest.main()


class LoadPipelineConfigTests(unittest.TestCase):
    def test_overrides_win_over_the_yaml_defaults(self) -> None:
        with patch(
            "etl.defs.resources._load_yaml_config",
            return_value={"queue_run_mode": "single_batch", "xml_agreement_batch_size": 10},
        ):
            config = load_pipeline_config(queue_run_mode=QueueRunMode.DRAIN, refresh=False)

        self.assertEqual(config.queue_run_mode, QueueRunMode.DRAIN)
        self.assertEqual(config.xml_agreement_batch_size, 10)
        self.assertFalse(config.refresh)

    def test_an_unknown_override_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "no_such_field"):
            _ = load_pipeline_config(no_such_field=1)
