import hashlib
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from typing import cast
from unittest import mock

import requests
from requests.adapters import HTTPAdapter

from etl.models.page_classifier_revamp import typesafe_judgments as tj
from etl.models.page_classifier_revamp.page_types import AgreementDocument, FeatureDict
from etl.models.page_classifier_revamp.inference import _coerce_typesafe_features


def _judgment(main_sig: float = 0.1, attachment_start: float = 0.1) -> tj.PageJudgment:
    return {
        "part_probs": {"front_matter": 0.1, "toc": 0.1, "body": 0.6, "sig": 0.1, "back_matter": 0.1},
        "main_sig": main_sig,
        "attachment_start": attachment_start,
    }


def _response(status_code: int, payload: dict[str, object] | None = None) -> mock.Mock:
    response = mock.Mock()
    response.status_code = status_code
    response.json.return_value = payload or {}
    response.text = "error body"
    return response


_OK_PAYLOAD: dict[str, object] = {
    "answers": {
        "part": {"type": "choice", "probabilities": {"body": 0.9, "sig": 0.1}},
        "main_sig": {"type": "noul", "noul": 0.2},
        "attachment_start": {"type": "noul", "noul": 0.05},
    }
}


class BuildPageStateTests(unittest.TestCase):
    def test_first_middle_and_last_pages(self) -> None:
        texts = ["cover page", "x" * 20000, "end text"]

        first = tj.build_page_state(texts, 0)
        middle = tj.build_page_state(texts, 1)
        last = tj.build_page_state(texts, 2)

        self.assertEqual(first["position"], "page 1 of 3 (33% of the way through the document)")
        self.assertEqual(first["previous_page_end"], "(none: this is the first page)")
        self.assertEqual(len(middle["page"]), tj.TYPESAFE_MAX_PAGE_CHARS)
        self.assertEqual(middle["previous_page_end"], "cover page")
        self.assertEqual(last["next_page_start"], "(none: this is the last page)")
        self.assertEqual(len(last["previous_page_end"]), tj.TYPESAFE_NEIGHBOR_EXCERPT_CHARS)


class AppendTypesafeFeaturesTests(unittest.TestCase):
    def test_adds_page_and_neighbor_features(self) -> None:
        sequences: list[list[FeatureDict]] = [[{"relative_page": 0.3}, {"relative_page": 0.6}, {"relative_page": 1.0}]]
        judgments = [[_judgment(), _judgment(main_sig=0.9), _judgment(attachment_start=0.8)]]

        _ = tj.append_typesafe_features(sequences, judgments)

        pages = sequences[0]
        self.assertEqual(pages[0]["ts_p_body"], 0.6)
        self.assertEqual(pages[0]["ts_prev_main_sig"], 0.0)
        self.assertEqual(pages[0]["ts_next_att_start"], 0.1)
        self.assertEqual(pages[2]["ts_prev_main_sig"], 0.9)
        self.assertEqual(pages[2]["ts_next_att_start"], 0.0)
        self.assertEqual([page["ts_seen_main_sig"] for page in pages], [0.0, 1.0, 1.0])

    def test_rejects_page_count_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            _ = tj.append_typesafe_features([[{"relative_page": 1.0}]], [[_judgment(), _judgment()]])


DOCUMENT = AgreementDocument("a1", ["page one", "page two"], [])


class FetchPageJudgmentsTests(unittest.TestCase):
    def test_fully_cached_pages_need_no_api_key(self) -> None:
        keys = [tj._cache_key(tj.build_page_state(DOCUMENT.page_texts, index)) for index in range(2)]
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "judgments.jsonl"
            tj.JudgmentCache(cache_path).put_many([(keys[0], _judgment(main_sig=0.3)), (keys[1], _judgment())])

            with mock.patch.dict(os.environ, {}, clear=True):
                judgments = tj.fetch_page_judgments([DOCUMENT], cache_path=cache_path)

        self.assertEqual([judgment["main_sig"] for judgment in judgments[0]], [0.3, 0.1])

    def test_the_cache_path_comes_from_the_environment(self) -> None:
        with mock.patch.dict(os.environ, {"TYPESAFE_JUDGMENT_CACHE_PATH": " ~/j.jsonl "}):
            self.assertEqual(tj.judgment_cache_path_from_env(), Path("~/j.jsonl").expanduser())
        with mock.patch.dict(os.environ, {"TYPESAFE_JUDGMENT_CACHE_PATH": " "}):
            self.assertIsNone(tj.judgment_cache_path_from_env())

    def test_missing_api_key_raises(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                _ = tj.fetch_page_judgments([DOCUMENT])

    def test_retries_overload_then_caches_answers(self) -> None:
        responses = [_response(529), _response(200, _OK_PAYLOAD), _response(200, _OK_PAYLOAD)]
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "judgments.jsonl"
            with mock.patch.object(requests.Session, "post", side_effect=responses) as post, mock.patch.object(
                time, "sleep"
            ):
                judgments = tj.fetch_page_judgments([DOCUMENT], cache_path=cache_path, api_key="k")
            cached_lines = cache_path.read_text(encoding="utf-8").splitlines()

        self.assertEqual(post.call_count, 3)
        self.assertEqual(judgments[0][0]["part_probs"]["body"], 0.9)
        self.assertEqual(judgments[0][0]["part_probs"]["toc"], 0.0)
        self.assertEqual(judgments[0][1]["main_sig"], 0.2)
        self.assertEqual(len(cached_lines), 2)

    def test_a_failed_request_keeps_the_judgments_already_paid_for(self) -> None:
        def post(*_args: object, **kwargs: object) -> mock.Mock:
            state = cast(dict[str, dict[str, str]], kwargs["json"])["state"]
            return _response(402) if state["page"] == "page two" else _response(200, _OK_PAYLOAD)

        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "judgments.jsonl"
            with mock.patch.object(requests.Session, "post", side_effect=post), mock.patch.object(time, "sleep"):
                with self.assertRaises(tj.TypeSafeError):
                    _ = tj.fetch_page_judgments([DOCUMENT], cache_path=cache_path, api_key="k")
            first_key = tj._cache_key(tj.build_page_state(DOCUMENT.page_texts, 0))
            cached = tj.JudgmentCache(cache_path)

        self.assertEqual(cast(tj.PageJudgment, cached.get(first_key))["main_sig"], 0.2)

    def test_a_failed_cache_write_still_collects_every_paid_judgment(self) -> None:
        stored: list[str] = []

        def append(_self: tj.JudgmentCache, data: bytes) -> None:
            stored.append(data.decode("utf-8"))
            raise OSError("read-only file")

        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "judgments.jsonl"
            with mock.patch.object(requests.Session, "post", return_value=_response(200, _OK_PAYLOAD)), mock.patch.object(
                tj.JudgmentCache, "_append", append
            ):
                with self.assertRaises(OSError):
                    _ = tj.fetch_page_judgments([DOCUMENT], cache_path=cache_path, api_key="k")

        # The first failed write does not stop the loop: every page's judgment reaches the cache.
        self.assertEqual(len(stored), len(DOCUMENT.page_texts))

    def test_the_shared_session_pools_one_connection_per_worker(self) -> None:
        sessions: list[requests.Session] = []

        def request(session: requests.Session, _api_key: str, _state: dict[str, str]) -> tj.PageJudgment:
            sessions.append(session)
            return _judgment()

        with mock.patch.object(tj, "_request_judgment", side_effect=request):
            _ = tj.fetch_page_judgments([DOCUMENT], api_key="k")

        adapter = sessions[0].get_adapter(tj.TYPESAFE_API_URL)
        assert isinstance(adapter, HTTPAdapter)
        self.assertEqual(adapter.poolmanager.connection_pool_kw["maxsize"], tj.TYPESAFE_CONCURRENCY)

    def test_non_retryable_status_raises(self) -> None:
        with mock.patch.object(requests.Session, "post", return_value=_response(402)), mock.patch.object(
            time, "sleep"
        ):
            with self.assertRaises(tj.TypeSafeError):
                _ = tj.fetch_page_judgments([DOCUMENT], api_key="k")


class JudgmentCacheFileTests(unittest.TestCase):
    def test_an_unreadable_line_is_skipped_with_a_warning(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "judgments.jsonl"
            good = json.dumps({"key": "a", "judgment": _judgment(main_sig=0.4)})
            _ = cache_path.write_text(f'{good}\n{{"key": "b", "judg\n{{"no_key": 1}}\n', encoding="utf-8")
            with self.assertLogs(tj.logger, level="WARNING") as logs:
                cache = tj.JudgmentCache(cache_path)

        self.assertEqual(cast(tj.PageJudgment, cache.get("a"))["main_sig"], 0.4)
        self.assertIsNone(cache.get("b"))
        self.assertEqual(len(logs.output), 2)
        self.assertIn(f"{cache_path}:2", logs.output[0])
        self.assertIn(f"{cache_path}:3", logs.output[1])

    def test_a_line_with_missing_judgment_fields_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "judgments.jsonl"
            lines = [
                json.dumps({"key": "a", "judgment": {}}),
                json.dumps({"key": "b", "judgment": {"part_probs": {}, "main_sig": 0.1}}),
                json.dumps({"key": "c", "judgment": "text"}),
                json.dumps({"key": "d", "judgment": _judgment(main_sig=0.4)}),
            ]
            _ = cache_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertLogs(tj.logger, level="WARNING") as logs:
                cache = tj.JudgmentCache(cache_path)

        self.assertEqual(len(logs.output), 3)
        for key in ("a", "b", "c"):
            self.assertIsNone(cache.get(key))
        self.assertEqual(cast(tj.PageJudgment, cache.get("d"))["main_sig"], 0.4)

    def test_an_append_after_a_cut_off_line_starts_a_new_line(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "judgments.jsonl"
            _ = cache_path.write_text('{"key": "b", "judg', encoding="utf-8")
            with self.assertLogs(tj.logger, level="WARNING"):
                tj.JudgmentCache(cache_path).put_many([("a", _judgment(main_sig=0.4))])
            with self.assertLogs(tj.logger, level="WARNING"):
                cache = tj.JudgmentCache(cache_path)

        self.assertEqual(cast(tj.PageJudgment, cache.get("a"))["main_sig"], 0.4)

    def test_each_put_appends_complete_lines(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "judgments.jsonl"
            tj.JudgmentCache(cache_path).put_many([("a", _judgment()), ("b", _judgment())])
            tj.JudgmentCache(cache_path).put_many([("c", _judgment())])
            lines = cache_path.read_text(encoding="utf-8").splitlines()

        self.assertEqual([json.loads(line)["key"] for line in lines], ["a", "b", "c"])


class QuestionsVersionTests(unittest.TestCase):
    def test_questions_match_the_prompt_version(self) -> None:
        digest = hashlib.sha256(json.dumps(tj.QUESTIONS, sort_keys=True).encode("utf-8")).hexdigest()
        self.assertEqual(
            digest,
            tj.TYPESAFE_QUESTIONS_SHA256,
            "QUESTIONS changed. Cached judgments are keyed by TYPESAFE_PROMPT_VERSION, not the question "
            + "text: set a new TYPESAFE_PROMPT_VERSION, then set TYPESAFE_QUESTIONS_SHA256 to the new hash.",
        )


class CoerceTypesafeFeaturesTests(unittest.TestCase):
    def test_absent_metadata_means_no_typesafe_features(self) -> None:
        self.assertIsNone(_coerce_typesafe_features(None))

    def test_matching_metadata_is_accepted(self) -> None:
        self.assertEqual(
            _coerce_typesafe_features(tj.typesafe_artifact_metadata()),
            tj.typesafe_artifact_metadata(),
        )

    def test_mismatched_prompt_version_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _ = _coerce_typesafe_features({"model": tj.TYPESAFE_MODEL, "prompt_version": "v1"})


if __name__ == "__main__":
    _ = unittest.main()
