import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from etl.domain.a_staging import AgreementCandidateResult, StagingFetchSettings
from etl.utils import staging_cli


def _result(url: str, probability: float, is_ma: bool) -> AgreementCandidateResult:
    return AgreementCandidateResult(
        candidate_url=url,
        is_ma_agreement=is_ma,
        ma_probability=probability,
        form_type="8-K",
        filing_company_name="ACME",
        filing_company_cik="1",
        filing_date="20260312",
        exhibit_type="2",
        page_count=20,
        auto_status_verified=False,
        signature=None,
        cover_identity=None,
    )


class StagingCliTests(unittest.TestCase):
    def _run(self, argv: list[str], cwd: str) -> tuple[dict[str, object], str]:
        results = [_result("https://a/ex2.htm", 0.91, True), _result("https://b/ex10.htm", 0.1, False)]
        previous = os.getcwd()
        os.chdir(cwd)
        try:
            with (
                patch.object(staging_cli.ExhibitClassifier, "load", return_value=object()) as load,
                patch.object(staging_cli, "classify_exhibit_candidates", return_value=results) as classify,
                patch("builtins.print") as printed,
            ):
                staging_cli.main(argv)
        finally:
            os.chdir(previous)
        load.assert_called_once()
        return dict(classify.call_args.kwargs), str(printed.call_args.args[0])

    def test_writes_every_candidate_to_the_output_file(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "out.txt"

            kwargs, printed = self._run(
                ["--start-date", "2026-03-11", "--days", "2", "--output", str(output)], folder
            )

            self.assertEqual(
                output.read_text(),
                "Found 2 classified exhibit(s).\n"
                + "https://a/ex2.htm prob=0.910 is_ma=True\n"
                + "https://b/ex10.htm prob=0.100 is_ma=False\n",
            )
        self.assertEqual(printed, f"Results written to {output}")
        self.assertEqual(kwargs["start_date"], "2026-03-11")
        self.assertEqual(kwargs["days_override"], 2)
        self.assertEqual(
            kwargs["fetch_settings"],
            StagingFetchSettings(
                rate_limit_max_requests=10,
                rate_limit_window_seconds=1.025,
                max_workers=8,
                use_keyword_filter=True,
            ),
        )

    def test_default_output_is_in_the_current_folder(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            _ = self._run(["--start-date", "2026-03-11", "--days", "1"], folder)

            self.assertEqual(os.listdir(folder), ["staging_data_2026-03-11_1.txt"])


if __name__ == "__main__":
    _ = unittest.main()
