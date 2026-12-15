"""Run staging exhibit discovery and classification for a date range.

No Dagster and no database: the command reads SEC and writes every classified
candidate to a text file. From etl/:

    uv run python -m etl.utils.staging_cli --start-date YYYY-MM-DD --days N [--output FILE]

The default output file is staging_data_<start>_<days>.txt in the current folder.
"""

import argparse
from pathlib import Path
from typing import cast

from etl.defs.resources import PipelineConfig
from etl.domain.a_staging import StagingFetchSettings, classify_exhibit_candidates
from etl.domain.protocols import PrintLogger
from etl.models.exhibit_classifier.exhibit_classifier import ExhibitClassifier


class _CliContext:
    log: PrintLogger = PrintLogger()


def _default_model_path() -> Path:
    base_dir = Path(__file__).resolve().parents[1]
    return base_dir / "models" / "exhibit_classifier" / "model_files" / "exhibit-classifier.joblib"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run staging exhibit discovery and classification."
    )
    _ = parser.add_argument(
        "--start-date",
        required=True,
        help="Start date in YYYY-MM-DD format.",
    )
    _ = parser.add_argument(
        "--days",
        type=int,
        required=True,
        help="Number of days after start-date to scan.",
    )
    _ = parser.add_argument(
        "--model-path",
        default=str(_default_model_path()),
        help="Path to the trained exhibit classifier model.",
    )
    _ = parser.add_argument(
        "--output",
        help="File to write. Default: staging_data_<start>_<days>.txt in the current folder.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    start_date = cast(str, args.start_date)
    days = cast(int, args.days)
    output = cast(str | None, args.output)
    output_file = Path(output) if output else Path(f"staging_data_{start_date}_{days}.txt")
    classifier = ExhibitClassifier.load(Path(cast(str, args.model_path)))
    config = PipelineConfig()
    results = classify_exhibit_candidates(
        exhibit_classifier=classifier,
        context=_CliContext(),
        start_date=start_date,
        fetch_settings=StagingFetchSettings(
            rate_limit_max_requests=config.staging_rate_limit_max_requests,
            rate_limit_window_seconds=config.staging_rate_limit_window_seconds,
            max_workers=config.staging_max_workers,
            use_keyword_filter=config.staging_use_keyword_filter,
        ),
        days_override=days,
    )

    # Every candidate, not only the ones classified as agreements.
    with open(output_file, "w") as f:
        _ = f.write(f"Found {len(results)} classified exhibit(s).\n")
        for result in results:
            _ = f.write(
                f"{result.candidate_url} prob={result.ma_probability:.3f} is_ma={result.is_ma_agreement}\n"
            )
    print(f"Results written to {output_file}")


if __name__ == "__main__":
    main()
