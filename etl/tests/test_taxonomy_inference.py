# pyright: reportPrivateUsage=false, reportAny=false
import io
import json
import os
import pickle
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import torch

from etl.models.taxonomy.ml.inference import TaxonomyInference
from etl.models.taxonomy.ml import taxonomy as trainer_module
from etl.models.taxonomy.ml.taxonomy import (
    TaxonomyConfig,
    TaxonomyTrainer,
    _artifact_path,
    _parse_cli_args,
    promote_candidate,
)
from etl.models.taxonomy.ml.taxonomy_constants import (
    MODEL_FILES_DIR,
    TAXONOMY_CKPT_PATH,
    TAXONOMY_EVAL_METRICS_PATH,
    TAXONOMY_TITLE_RULES_PATH,
    TAXONOMY_VECTORIZER_PATH,
)
from etl.models.taxonomy.ml.taxonomy_classes import TaxonomyClassifier
from etl.models.taxonomy.ml.title_rules import resolve_title_rule_label, sort_prefix_rules


class _FakeModel:
    def __init__(
        self,
        mode: str = "tfidf",
        id2label: dict[object, object] | None = None,
        decision_thresholds: list[float] | None = None,
    ) -> None:
        self.mode = mode
        self.id2label = id2label if id2label is not None else {0: "a", 1: "b"}
        self.hparams = SimpleNamespace(
            decision_thresholds=decision_thresholds,
            decision_threshold=0.4,
        )

    def eval(self) -> "_FakeModel":
        return self

    def to(self, _device: str) -> "_FakeModel":
        return self


class TaxonomyInferenceInitTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.vectorizer_path = self.tmp / "vectorizer.pkl"
        with self.vectorizer_path.open("wb") as f:
            pickle.dump({"fake": "vectorizer"}, f)
        self.missing_rules_path = str(self.tmp / "no-rules.json")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build(
        self,
        model: _FakeModel,
        *,
        label_list: list[str] | None = None,
        title_rules_path: str | None = None,
        decision_thresholds: list[float] | None = None,
    ) -> TaxonomyInference:
        with patch.object(TaxonomyClassifier, "load_from_checkpoint", return_value=model):
            return TaxonomyInference(
                ckpt_path="unused.ckpt",
                label_list=label_list,
                mode="tfidf",
                vectorizer_path=str(self.vectorizer_path),
                title_rules_path=title_rules_path or self.missing_rules_path,
                decision_thresholds=decision_thresholds,
            )

    def test_checkpoint_label_map_and_thresholds_load(self) -> None:
        inference = self._build(
            _FakeModel(id2label={"1": "b", "0": "a"}, decision_thresholds=[0.3, 0.6])
        )
        self.assertEqual(inference.id2label, {0: "a", 1: "b"})
        self.assertEqual(inference.label2id, {"a": 0, "b": 1})
        self.assertEqual(inference.decision_thresholds, [0.3, 0.6])
        self.assertAlmostEqual(inference.decision_threshold, 0.45)
        self.assertEqual(inference.vectorizer, {"fake": "vectorizer"})
        self.assertEqual(inference.section_title_rules, {})
        self.assertEqual(inference.title_rule_boost_probability, 0.995)

    def test_single_threshold_from_checkpoint_is_repeated_per_label(self) -> None:
        inference = self._build(_FakeModel())
        self.assertEqual(inference.decision_thresholds, [0.4, 0.4])

    def test_non_contiguous_id2label_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "contiguous"):
            _ = self._build(_FakeModel(id2label={0: "a", 2: "c"}))

    def test_non_integer_id2label_key_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "not integer-like"):
            _ = self._build(_FakeModel(id2label={"x": "a"}))

    def test_label_list_that_differs_from_checkpoint_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not match"):
            _ = self._build(_FakeModel(), label_list=["b", "a"])

    def test_thresholds_length_mismatch_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not match number of labels"):
            _ = self._build(_FakeModel(), decision_thresholds=[0.5])

    def test_threshold_out_of_range_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, r"must be in \(0, 1\)"):
            _ = self._build(_FakeModel(), decision_thresholds=[0.5, 1.0])

    def test_wrong_checkpoint_mode_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "not a TF-IDF"):
            _ = self._build(_FakeModel(mode="transformer"))

    def test_mode_none_loads_the_checkpoint_once_and_uses_its_mode(self) -> None:
        model = _FakeModel(decision_thresholds=[0.3, 0.6])
        with (
            patch.object(
                TaxonomyClassifier, "load_from_checkpoint", return_value=model
            ) as load,
            patch("torch.load", side_effect=AssertionError("checkpoint read twice")),
        ):
            inference = TaxonomyInference(
                ckpt_path="served.ckpt",
                label_list=None,
                mode=None,
                vectorizer_path=str(self.vectorizer_path),
                title_rules_path=self.missing_rules_path,
            )
        load.assert_called_once_with("served.ckpt", map_location=inference.device)
        self.assertIs(inference.model, model)
        self.assertEqual(inference.mode, "tfidf")
        self.assertEqual(inference.decision_thresholds, [0.3, 0.6])

    def test_mode_none_rejects_an_unknown_checkpoint_mode(self) -> None:
        with patch.object(
            TaxonomyClassifier, "load_from_checkpoint", return_value=_FakeModel(mode="crf")
        ):
            with self.assertRaisesRegex(ValueError, "'served.ckpt': mode must be .*got 'crf'"):
                _ = TaxonomyInference(
                    ckpt_path="served.ckpt",
                    label_list=None,
                    mode=None,
                    vectorizer_path=str(self.vectorizer_path),
                    title_rules_path=self.missing_rules_path,
                )

    def _build_mode_none_with_failing_load(
        self, exc: Exception, checkpoint: object
    ) -> TaxonomyInference:
        with (
            patch.object(TaxonomyClassifier, "load_from_checkpoint", side_effect=exc),
            patch("torch.load", return_value=checkpoint) as torch_load,
        ):
            try:
                return TaxonomyInference(
                    ckpt_path="served.ckpt",
                    label_list=None,
                    mode=None,
                    vectorizer_path=str(self.vectorizer_path),
                    title_rules_path=self.missing_rules_path,
                )
            finally:
                torch_load.assert_called_once_with("served.ckpt", map_location="cpu")

    def test_mode_none_names_a_missing_mode_in_a_value_error(self) -> None:
        missing = TypeError("__init__() missing 1 required positional argument: 'mode'")
        with self.assertRaisesRegex(ValueError, "'served.ckpt': mode must be .*got None"):
            _ = self._build_mode_none_with_failing_load(
                missing, {"hyper_parameters": {"num_labels": 2}}
            )

    def test_mode_none_names_an_invalid_mode_in_a_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "'served.ckpt': mode must be .*got 'crf'"):
            _ = self._build_mode_none_with_failing_load(
                AssertionError("input_dim must be provided for tfidf mode"),
                {"hyper_parameters": {"mode": "crf"}},
            )

    def test_mode_none_reports_missing_hyper_parameters(self) -> None:
        with self.assertRaisesRegex(ValueError, "'served.ckpt' is missing a valid `hyper_parameters`"):
            _ = self._build_mode_none_with_failing_load(TypeError("missing"), {"state_dict": {}})

    def test_mode_none_keeps_other_load_errors(self) -> None:
        with self.assertRaisesRegex(TypeError, "unrelated"):
            _ = self._build_mode_none_with_failing_load(
                TypeError("unrelated"), {"hyper_parameters": {"mode": "tfidf"}}
            )

    def test_title_rules_json_loads(self) -> None:
        rules_path = self.tmp / "rules.json"
        rules_path.write_text(
            json.dumps(
                {
                    "title_rule_config": {"boost_probability": 0.9},
                    "section_title_rules": {"notices": "b", "bad": 3},
                    "section_title_prefix_rules": {"gov": "a", "governing law": "b"},
                    "article_section_title_rules": {
                        "miscellaneous": {"notices": "a"},
                        "broken": "not a mapping",
                    },
                }
            )
        )
        inference = self._build(_FakeModel(), title_rules_path=str(rules_path))
        self.assertEqual(inference.section_title_rules, {"notices": "b"})
        self.assertEqual(
            inference.article_section_title_rules, {("miscellaneous", "notices"): "a"}
        )
        self.assertEqual(
            inference.section_title_prefix_rules_sorted,
            [("governing law", "b"), ("gov", "a")],
        )
        self.assertEqual(inference.title_rule_boost_probability, 0.9)
        self.assertEqual(
            inference._resolve_title_rule_label("Article I Miscellaneous", "Section 9.1 Notices."),
            "a",
        )
        self.assertEqual(inference._resolve_title_rule_label("Other", "Notices"), "b")
        self.assertEqual(
            inference._resolve_title_rule_label("Other", "Governing Law and Venue"), "b"
        )
        self.assertIsNone(inference._resolve_title_rule_label("Other", "Survival"))


class TitleRulesTests(unittest.TestCase):
    def _resolve(self, article_title: str, section_title: str) -> str | None:
        return resolve_title_rule_label(
            article_title,
            section_title,
            article_section_rules={("miscellaneous", "notices"): "pair"},
            section_rules={"notices": "exact"},
            prefix_rules_sorted=sort_prefix_rules({"gov": "short", "governing law": "long"}),
        )

    def test_pair_rule_wins_over_exact_section_rule(self) -> None:
        self.assertEqual(self._resolve("ARTICLE IX Miscellaneous.", "Section 9.2 Notices"), "pair")
        self.assertEqual(self._resolve("General", "Notices"), "exact")

    def test_longest_prefix_wins_and_needs_a_word_break(self) -> None:
        self.assertEqual(self._resolve("General", "Governing Law; Venue"), "long")
        self.assertEqual(self._resolve("General", "Gov approvals"), "short")
        self.assertIsNone(self._resolve("General", "Governing"))
        self.assertIsNone(self._resolve("General", "Governing Law"))

    def test_empty_section_title_has_no_rule(self) -> None:
        self.assertIsNone(self._resolve("Miscellaneous", ""))
        self.assertIsNone(self._resolve("Miscellaneous", "Section 9.2"))


class ModelScoreParityTests(unittest.TestCase):
    def test_trainer_and_classifier_compute_the_same_score(self) -> None:
        weights: dict[str, Any] = {
            "model_score_macro_weight": 0.5,
            "model_score_weighted_weight": 0.3,
            "model_score_micro_weight": 0.15,
            "model_score_subset_weight": 0.3,
            "model_score_recall_floor": 0.8,
            "model_score_recall_penalty": 0.4,
        }
        trainer = TaxonomyTrainer(
            TaxonomyConfig(
                data_parquet="unused.parquet",
                model_name="unused",
                label_list=["a", "b"],
                mode="tfidf",
                num_trials=1,
                max_epochs=1,
                **weights,
            )
        )
        classifier = TaxonomyClassifier(
            mode="tfidf",
            num_labels=2,
            id2label={0: "a", 1: "b"},
            input_dim=4,
            hidden_dim=8,
            **weights,
        )
        summary = {
            "f1_macro": 0.6,
            "f1_weighted": 0.7,
            "f1_micro": 0.65,
            "subset_accuracy": 0.4,
            "recall_micro": 0.5,
        }
        score, raw, penalty = trainer._model_score_components(summary)
        t_score, t_raw, t_penalty = classifier._compose_model_score(
            f1_macro=torch.tensor(summary["f1_macro"], dtype=torch.float64),
            f1_weighted=torch.tensor(summary["f1_weighted"], dtype=torch.float64),
            f1_micro=torch.tensor(summary["f1_micro"], dtype=torch.float64),
            subset_accuracy=torch.tensor(summary["subset_accuracy"], dtype=torch.float64),
            recall_micro=torch.tensor(summary["recall_micro"], dtype=torch.float64),
        )
        self.assertAlmostEqual(score, float(t_score), places=12)
        self.assertAlmostEqual(raw, float(t_raw), places=12)
        self.assertAlmostEqual(penalty, float(t_penalty), places=12)
        self.assertAlmostEqual(penalty, 0.4 * 0.3, places=12)
        self.assertIn("0.400*val_f1_macro", trainer._build_objective_formula_text())

    def test_both_reject_negative_weights_with_the_same_message(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative"):
            _ = TaxonomyClassifier(
                mode="tfidf",
                num_labels=1,
                id2label={0: "a"},
                input_dim=2,
                model_score_micro_weight=-0.1,
            )
        with self.assertRaisesRegex(ValueError, "non-negative"):
            _ = TaxonomyTrainer(
                TaxonomyConfig(
                    data_parquet="unused.parquet",
                    model_name="unused",
                    label_list=["a"],
                    mode="tfidf",
                    num_trials=1,
                    max_epochs=1,
                    model_score_micro_weight=-0.1,
                )
            )


class TrainerOutputDirTests(unittest.TestCase):
    def _trainer(self, output_dir: str | None) -> TaxonomyTrainer:
        return TaxonomyTrainer(
            TaxonomyConfig(
                data_parquet="unused.parquet",
                model_name="unused",
                label_list=["a", "b"],
                mode="tfidf",
                num_trials=1,
                max_epochs=1,
                output_dir=output_dir,
            )
        )

    def _run(self, trainer: TaxonomyTrainer) -> MagicMock:
        study = MagicMock(best_value=0.5, best_trial=SimpleNamespace(params={"batch_size": 8}))
        copy_checkpoint = MagicMock()
        with (
            patch.object(trainer, "_load_data"),
            patch("etl.models.taxonomy.ml.taxonomy.create_study", return_value=study),
            patch.object(trainer, "_build", return_value=(object(), object())),
            patch.object(
                trainer,
                "_get_callbacks",
                return_value=(SimpleNamespace(best_model_path="best.ckpt"), None, None, None, []),
            ),
            patch("etl.models.taxonomy.ml.taxonomy.pl.Trainer"),
            patch("etl.models.taxonomy.ml.taxonomy.TensorBoardLogger"),
            patch.object(
                trainer,
                "_tune_per_class_thresholds",
                return_value={
                    "decision_thresholds": [0.4, 0.6],
                    "val_scores_at_selected_thresholds": {
                        "val_model_score": 0.5,
                        "f1_macro": 0.5,
                        "f1_weighted": 0.5,
                        "f1_micro": 0.5,
                    },
                },
            ),
            patch.object(trainer, "_copy_checkpoint_with_thresholds", copy_checkpoint),
            patch.object(trainer, "_save_title_rules") as save_rules,
            patch.object(
                trainer, "_evaluate_test_and_save_metrics", return_value=Path("m.json")
            ) as evaluate,
        ):
            trainer.run()
        save_rules.assert_called_once_with()
        self.assertEqual(
            evaluate.call_args.kwargs["checkpoint_path"],
            copy_checkpoint.call_args.kwargs["destination_checkpoint"],
        )
        return copy_checkpoint

    def test_default_output_is_a_new_candidate_folder_not_the_served_files(self) -> None:
        with patch(
            "etl.models.taxonomy.ml.taxonomy._utc_stamp", return_value="20261214T000000Z"
        ):
            trainer = self._trainer(None)
        candidate = Path(cast(str, trainer.cfg.output_dir))
        self.assertEqual(candidate.parent, MODEL_FILES_DIR / "candidates")
        self.assertTrue(candidate.name.startswith(f"20261214T000000Z-{os.getpid()}-"))
        self.assertEqual(
            trainer._resolve_title_rules_path(), candidate / "taxonomy-title-rules.json"
        )
        self.assertEqual(
            trainer._resolve_eval_metrics_path(), candidate / "taxonomy-eval-metrics.json"
        )
        with patch.object(Path, "mkdir"):
            copy_checkpoint = self._run(trainer)
        destination = copy_checkpoint.call_args.kwargs["destination_checkpoint"]
        self.assertEqual(destination, str(candidate / "dev-taxonomy-model.ckpt"))
        self.assertNotEqual(destination, TAXONOMY_CKPT_PATH)

    def test_trainers_in_the_same_second_get_their_own_folder_and_keep_the_caller_config(
        self,
    ) -> None:
        cfg = TaxonomyConfig(
            data_parquet="unused.parquet",
            model_name="unused",
            label_list=["a", "b"],
            mode="tfidf",
            num_trials=1,
            max_epochs=1,
        )
        with patch(
            "etl.models.taxonomy.ml.taxonomy._utc_stamp", return_value="20261214T000000Z"
        ):
            first = TaxonomyTrainer(cfg)
            second = TaxonomyTrainer(cfg)
        self.assertIsNone(cfg.output_dir)
        self.assertIsNot(first.cfg, cfg)
        self.assertNotEqual(first.cfg.output_dir, second.cfg.output_dir)

    def test_output_dir_keeps_every_artifact_out_of_model_files(self) -> None:
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "candidate"
            trainer = self._trainer(str(out))
            self.assertEqual(
                trainer._resolve_title_rules_path(), out / "taxonomy-title-rules.json"
            )
            self.assertEqual(
                trainer._resolve_eval_metrics_path(), out / "taxonomy-eval-metrics.json"
            )
            trainer.vectorizer = {"fake": "vectorizer"}  # pyright: ignore[reportAttributeAccessIssue]
            copy_checkpoint = self._run(trainer)
            self.assertEqual(
                copy_checkpoint.call_args.kwargs["destination_checkpoint"],
                str(out / "dev-taxonomy-model.ckpt"),
            )
            with (out / "taxonomy-tfidf.pkl").open("rb") as f:
                self.assertEqual(pickle.load(f), {"fake": "vectorizer"})

    def test_explicit_rules_and_metrics_paths_win_over_output_dir(self) -> None:
        trainer = self._trainer("/candidate")
        trainer.cfg.title_rules_path = "/rules.json"
        trainer.cfg.eval_metrics_path = "/metrics.json"
        self.assertEqual(trainer._resolve_title_rules_path(), Path("/rules.json"))
        self.assertEqual(trainer._resolve_eval_metrics_path(), Path("/metrics.json"))

    def test_artifact_path_and_cli_default(self) -> None:
        self.assertEqual(_artifact_path(None, TAXONOMY_CKPT_PATH), TAXONOMY_CKPT_PATH)
        self.assertEqual(
            _artifact_path("/out", TAXONOMY_CKPT_PATH), "/out/dev-taxonomy-model.ckpt"
        )
        with patch.object(sys, "argv", ["taxonomy"]):
            self.assertIsNone(_parse_cli_args().output_dir)
        with patch.object(sys, "argv", ["taxonomy", "--output-dir", "/out"]):
            self.assertEqual(_parse_cli_args().output_dir, "/out")
        with patch.object(sys, "argv", ["taxonomy"]):
            self.assertFalse(_parse_cli_args().promote)


class PromoteCandidateTests(unittest.TestCase):
    NAMES = (
        "dev-taxonomy-model.ckpt",
        "taxonomy-title-rules.json",
        "taxonomy-eval-metrics.json",
        "taxonomy-tfidf.pkl",
    )

    def _layout(self, tmp: str) -> tuple[Path, Path, list[str], Path]:
        root = Path(tmp)
        served_dir = root / "served"
        candidate = root / "candidate"
        served_dir.mkdir()
        candidate.mkdir()
        served_paths = [str(served_dir / name) for name in self.NAMES]
        return served_dir, candidate, served_paths, root / "backup"

    def test_served_paths_default_to_the_files_production_loads(self) -> None:
        self.assertEqual(
            set(trainer_module._SERVED_PATHS),
            {
                TAXONOMY_CKPT_PATH,
                TAXONOMY_TITLE_RULES_PATH,
                TAXONOMY_EVAL_METRICS_PATH,
                TAXONOMY_VECTORIZER_PATH,
            },
        )
        self.assertEqual(
            {Path(path).name for path in trainer_module._SERVED_PATHS}, set(self.NAMES)
        )

    def _served(self, served_dir: Path) -> None:
        for name in self.NAMES:
            _ = (served_dir / name).write_text(f"old {name}")

    def _candidate(self, candidate: Path, *, mode: str, with_vectorizer: bool) -> None:
        torch.save({"hyper_parameters": {"mode": mode}}, candidate / "dev-taxonomy-model.ckpt")
        for name in self.NAMES[1:]:
            if name != "taxonomy-tfidf.pkl" or with_vectorizer:
                _ = (candidate / name).write_text(f"new {name}")

    def _assert_all_old(self, served_dir: Path) -> None:
        self.assertEqual(
            {path.name for path in served_dir.iterdir()}, set(self.NAMES), "temp files left"
        )
        for name in self.NAMES:
            self.assertEqual((served_dir / name).read_text(), f"old {name}")

    def test_promote_backs_up_then_copies_the_candidate(self) -> None:
        with TemporaryDirectory() as tmp:
            served_dir, candidate, served_paths, backup = self._layout(tmp)
            self._served(served_dir)
            self._candidate(candidate, mode="tfidf", with_vectorizer=True)

            result = promote_candidate(str(candidate), served_paths=served_paths, backup_dir=str(backup))

            self.assertEqual(result, backup)
            for name in self.NAMES:
                self.assertEqual(
                    (served_dir / name).read_bytes(), (candidate / name).read_bytes()
                )
                self.assertEqual((backup / name).read_text(), f"old {name}")
            self.assertEqual({path.name for path in served_dir.iterdir()}, set(self.NAMES))

    def test_transformer_candidate_moves_the_old_vectorizer_to_the_backup(self) -> None:
        with TemporaryDirectory() as tmp:
            served_dir, candidate, served_paths, backup = self._layout(tmp)
            self._served(served_dir)
            self._candidate(candidate, mode="transformer", with_vectorizer=False)

            _ = promote_candidate(str(candidate), served_paths=served_paths, backup_dir=str(backup))

            self.assertFalse((served_dir / "taxonomy-tfidf.pkl").exists())
            self.assertEqual((backup / "taxonomy-tfidf.pkl").read_text(), "old taxonomy-tfidf.pkl")
            self.assertEqual(
                (served_dir / "dev-taxonomy-model.ckpt").read_bytes(),
                (candidate / "dev-taxonomy-model.ckpt").read_bytes(),
            )

    def test_tfidf_candidate_without_a_vectorizer_changes_nothing(self) -> None:
        with TemporaryDirectory() as tmp:
            served_dir, candidate, served_paths, backup = self._layout(tmp)
            self._served(served_dir)
            self._candidate(candidate, mode="tfidf", with_vectorizer=False)

            with self.assertRaisesRegex(FileNotFoundError, "taxonomy-tfidf.pkl"):
                _ = promote_candidate(str(candidate), served_paths=served_paths, backup_dir=str(backup))

            self.assertFalse(backup.exists())
            self._assert_all_old(served_dir)

    def test_incomplete_candidate_changes_nothing(self) -> None:
        with TemporaryDirectory() as tmp:
            served_dir, candidate, served_paths, backup = self._layout(tmp)
            self._served(served_dir)
            _ = (candidate / "dev-taxonomy-model.ckpt").write_text("new")

            with self.assertRaisesRegex(FileNotFoundError, "taxonomy-title-rules.json"):
                _ = promote_candidate(str(candidate), served_paths=served_paths, backup_dir=str(backup))

            self.assertFalse(backup.exists())
            self._assert_all_old(served_dir)

    def test_a_failed_copy_puts_every_served_file_back(self) -> None:
        real_replace = os.replace
        # Promote renames rules, metrics, vectorizer, then the checkpoint. Fail at
        # the second rename (one file already new) and at the checkpoint (three new).
        for failing_call in (2, 4):
            with self.subTest(failing_call=failing_call), TemporaryDirectory() as tmp:
                served_dir, candidate, served_paths, backup = self._layout(tmp)
                self._served(served_dir)
                self._candidate(candidate, mode="tfidf", with_vectorizer=True)
                calls: list[str] = []

                def _replace(src: str | Path, dst: str | Path) -> None:
                    calls.append(str(dst))
                    if len(calls) == failing_call:
                        raise OSError(28, "No space left on device")
                    real_replace(src, dst)

                with (
                    patch("etl.models.taxonomy.ml.taxonomy.os.replace", side_effect=_replace),
                    self.assertRaisesRegex(OSError, "No space left"),
                ):
                    _ = promote_candidate(
                        str(candidate), served_paths=served_paths, backup_dir=str(backup)
                    )

                failed_name = "taxonomy-eval-metrics.json" if failing_call == 2 else "dev-taxonomy-model.ckpt"
                self.assertEqual(Path(calls[failing_call - 1]).name, failed_name)
                self._assert_all_old(served_dir)

    def test_candidate_folder_that_holds_the_served_files_is_refused(self) -> None:
        with TemporaryDirectory() as tmp:
            served_dir, _, served_paths, backup = self._layout(tmp)
            self._served(served_dir)

            with self.assertRaisesRegex(ValueError, "holds the served files"):
                _ = promote_candidate(str(served_dir), served_paths=served_paths, backup_dir=str(backup))

            self.assertFalse(backup.exists())
            self._assert_all_old(served_dir)


class TrainerCliPromoteTests(unittest.TestCase):
    def _main(self, argv: list[str]) -> tuple[MagicMock, MagicMock]:
        trainer = MagicMock()
        trainer.cfg.output_dir = "/candidates/x"
        with (
            patch.object(sys, "argv", ["taxonomy", *argv]),
            patch("etl.models.taxonomy.ml.taxonomy.logging.basicConfig"),
            patch("etl.models.taxonomy.ml.taxonomy._seed_and_set_matmul_precision"),
            patch("etl.models.taxonomy.ml.taxonomy.TaxonomyTrainer", return_value=trainer),
            patch(
                "etl.models.taxonomy.ml.taxonomy.promote_candidate", return_value=Path("/backup/x")
            ) as promote,
        ):
            trainer_module.main()
        return trainer, promote

    def test_train_without_promote_leaves_the_served_files(self) -> None:
        trainer, promote = self._main(["--mode", "train"])
        trainer.run.assert_called_once_with()
        promote.assert_not_called()

    def test_train_with_promote_promotes_the_new_candidate(self) -> None:
        trainer, promote = self._main(["--mode", "train", "--promote"])
        trainer.run.assert_called_once_with()
        promote.assert_called_once_with("/candidates/x")

    def test_promote_rejects_test_mode_and_split_output_paths(self) -> None:
        for argv in (
            ["--mode", "test", "--promote"],
            ["--promote", "--title-rules-path", "/rules.json"],
            ["--promote", "--eval-metrics-path", "/metrics.json"],
            ["--promote", "--output-dir", str(Path(TAXONOMY_CKPT_PATH).parent)],
        ):
            with self.subTest(argv=argv):
                with (
                    patch.object(sys, "argv", ["taxonomy", *argv]),
                    patch("sys.stderr", new_callable=io.StringIO),
                    self.assertRaises(SystemExit),
                ):
                    _ = _parse_cli_args()


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        timeout=600,
        check=False,
    )


class ModuleImportSideEffectTests(unittest.TestCase):
    """Run in a fresh interpreter: this test process has already imported the trainer."""

    def test_importing_inference_skips_optuna_and_rng_seeding(self) -> None:
        result = _run_python(
            """
            import random, sys
            import numpy as np
            import torch

            def rng_state():
                return (
                    random.getstate(),
                    np.random.get_state()[1].tobytes(),
                    torch.random.get_rng_state().numpy().tobytes(),
                    torch.get_float32_matmul_precision(),
                )

            before = rng_state()
            import etl.models.taxonomy.ml.inference
            assert rng_state() == before, "importing inference changed RNG or matmul state"
            assert "optuna" not in sys.modules, "importing inference imported optuna"
            assert "etl.models.taxonomy.ml.taxonomy" not in sys.modules, "inference imported the trainer"
            """
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])

    def test_importing_the_trainer_skips_rng_seeding(self) -> None:
        result = _run_python(
            """
            import random
            import numpy as np
            import torch

            def rng_state():
                return (
                    random.getstate(),
                    np.random.get_state()[1].tobytes(),
                    torch.random.get_rng_state().numpy().tobytes(),
                    torch.get_float32_matmul_precision(),
                )

            before = rng_state()
            import etl.models.taxonomy.ml.taxonomy
            assert rng_state() == before, "importing the trainer changed RNG or matmul state"
            """
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])

    def test_creating_a_trainer_seeds_and_sets_matmul_precision(self) -> None:
        result = _run_python(
            """
            import torch
            from etl.models.taxonomy.ml.taxonomy import TaxonomyConfig, TaxonomyTrainer

            torch.manual_seed(7)
            torch.set_float32_matmul_precision("highest")
            _ = TaxonomyTrainer(
                TaxonomyConfig(
                    data_parquet="unused.parquet",
                    model_name="unused",
                    label_list=["a"],
                    mode="tfidf",
                    num_trials=1,
                    max_epochs=1,
                )
            )
            assert torch.initial_seed() == 42, torch.initial_seed()
            assert torch.get_float32_matmul_precision() == "high"
            """
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])


if __name__ == "__main__":
    _ = unittest.main()
