"""Train, validation and test split manifests for page classifier training (training only)."""
# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownLambdaType=false

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import TypedDict, cast

import pandas as pd

AGREEMENT_TYPE_LABELS = [
    "no_sig",
    "no_back_matter",
    "sig_plus_normal_back_matter",
    "sig_plus_massive_back_matter",
]
NORMAL_BACK_MATTER_MAX_PAGES = 30


class SplitMeta(TypedDict):
    n_splits: int
    test_fold_index: int
    val_fold_index: int
    split_seed: int
    stratification_strategy: str


class SplitManifest(TypedDict):
    train: list[str]
    val: list[str]
    test: list[str]
    meta: SplitMeta
    details: dict[str, object]


def _coerce_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Split manifest field `{field_name}` must be an integer.")
    return value


def _coerce_str(value: object, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Split manifest field `{field_name}` must be a string.")
    return value


def _coerce_dict(value: object, *, field_name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"Split manifest field `{field_name}` must be a mapping.")
    return {str(key): item for key, item in value.items()}


def _split_targets(count: int, *, n_splits: int) -> dict[str, int]:
    if n_splits < 3:
        raise ValueError("n_splits must be at least 3 to build train/val/test splits.")
    train_fraction = float(n_splits - 2) / float(n_splits)
    holdout_fraction = 1.0 / float(n_splits)
    split_names = ["train", "val", "test"]
    raw_targets = {
        "train": count * train_fraction,
        "val": count * holdout_fraction,
        "test": count * holdout_fraction,
    }
    floor_targets = {split_name: int(math.floor(raw_targets[split_name])) for split_name in split_names}
    remainder = count - sum(floor_targets.values())
    if remainder > 0:
        split_order = sorted(
            split_names,
            key=lambda split_name: (raw_targets[split_name] - floor_targets[split_name], split_name),
            reverse=True,
        )
        for index in range(remainder):
            floor_targets[split_order[index % len(split_order)]] += 1
    return floor_targets


def _agreement_type_from_counts(*, sig_pages: int, back_pages: int) -> str:
    if sig_pages == 0:
        return "no_sig"
    if back_pages == 0:
        return "no_back_matter"
    if back_pages <= NORMAL_BACK_MATTER_MAX_PAGES:
        return "sig_plus_normal_back_matter"
    return "sig_plus_massive_back_matter"


def build_agreement_split_frame(df: pd.DataFrame) -> pd.DataFrame:
    announcement_dates = pd.to_datetime(df["date_announcement"], errors="raise")
    if announcement_dates.isna().any():
        raise ValueError("Found missing or invalid date_announcement values.")

    working = df[["agreement_uuid", "label"]].copy()
    working["agreement_uuid"] = working["agreement_uuid"].astype(str)
    working["announcement_year"] = announcement_dates.dt.year
    working["is_sig"] = (working["label"] == "sig").astype(int)
    working["is_back_matter"] = (working["label"] == "back_matter").astype(int)
    agreement_year_counts = cast(
        pd.Series,
        working.groupby("agreement_uuid")["announcement_year"].nunique(),
    )
    inconsistent = cast(pd.Series, agreement_year_counts[agreement_year_counts > 1])
    if not inconsistent.empty:
        raise ValueError(
            "Found agreements spanning multiple announcement years; cannot stratify by year."
        )

    agreement_meta = cast(
        pd.DataFrame,
        working.groupby("agreement_uuid", sort=True).agg(
            announcement_year=("announcement_year", "first"),
            sig_pages=("is_sig", "sum"),
            back_pages=("is_back_matter", "sum"),
            total_pages=("label", "size"),
        ),
    ).reset_index()
    agreement_meta["agreement_type"] = [
        _agreement_type_from_counts(sig_pages=int(sig_pages), back_pages=int(back_pages))
        for sig_pages, back_pages in zip(
            agreement_meta["sig_pages"],
            agreement_meta["back_pages"],
            strict=True,
        )
    ]
    return agreement_meta.sort_values("agreement_uuid").reset_index(drop=True)


def create_split_manifest(
    df: pd.DataFrame,
    *,
    split_path: Path,
    n_splits: int,
    test_fold_index: int,
    val_fold_index: int | None,
    split_seed: int,
) -> SplitManifest:
    agreement_meta = build_agreement_split_frame(df)
    agreement_count = len(agreement_meta)
    if agreement_count < n_splits:
        raise ValueError(
            f"Cannot create {n_splits} folds from only {agreement_count} agreements."
        )
    if test_fold_index < 0 or test_fold_index >= n_splits:
        raise ValueError(f"fold_index must be in [0, {n_splits - 1}].")
    resolved_val_fold_index = (
        (test_fold_index + 1) % n_splits
        if val_fold_index is None
        else val_fold_index
    )
    if resolved_val_fold_index < 0 or resolved_val_fold_index >= n_splits:
        raise ValueError(f"val_fold_index must be in [0, {n_splits - 1}].")
    if resolved_val_fold_index == test_fold_index:
        raise ValueError("val_fold_index must differ from fold_index.")

    rng = random.Random(split_seed)
    global_targets = _split_targets(agreement_count, n_splits=n_splits)

    year_counts_series = cast(pd.Series, agreement_meta["announcement_year"].value_counts())
    year_target_map = {
        int(year): _split_targets(int(count), n_splits=n_splits)
        for year, count in zip(
            year_counts_series.index.tolist(),
            year_counts_series.tolist(),
            strict=True,
        )
    }
    type_counts_series = cast(pd.Series, agreement_meta["agreement_type"].value_counts())
    type_target_map = {
        str(agreement_type): _split_targets(int(count), n_splits=n_splits)
        for agreement_type, count in zip(
            type_counts_series.index.tolist(),
            type_counts_series.tolist(),
            strict=True,
        )
    }

    split_names = ["train", "val", "test"]
    split_lists: dict[str, list[str]] = {split_name: [] for split_name in split_names}
    global_counts = {split_name: 0 for split_name in split_names}
    year_counts = {
        (int(year), split_name): 0
        for year in agreement_meta["announcement_year"].tolist()
        for split_name in split_names
    }
    type_counts = {
        (agreement_type, split_name): 0
        for agreement_type in agreement_meta["agreement_type"].tolist()
        for split_name in split_names
    }

    type_frequency = {
        str(agreement_type): int(count)
        for agreement_type, count in zip(
            type_counts_series.index.tolist(),
            type_counts_series.tolist(),
            strict=True,
        )
    }
    year_frequency = {
        int(year): int(count)
        for year, count in zip(
            year_counts_series.index.tolist(),
            year_counts_series.tolist(),
            strict=True,
        )
    }

    split_tiebreak = {
        "train": n_splits,
        "val": resolved_val_fold_index,
        "test": test_fold_index,
    }

    year_groups = [group.copy() for _, group in agreement_meta.groupby("announcement_year", sort=True)]
    year_groups.sort(
        key=lambda group: (len(group), int(cast(int, group["announcement_year"].iloc[0]))),
    )

    for year_group in year_groups:
        year_rows = [
            {
                "agreement_uuid": str(row["agreement_uuid"]),
                "announcement_year": int(row["announcement_year"]),
                "agreement_type": str(row["agreement_type"]),
                "back_pages": int(row["back_pages"]),
                "total_pages": int(row["total_pages"]),
            }
            for row in year_group.to_dict("records")
        ]
        rng.shuffle(year_rows)
        year_rows.sort(
            key=lambda row: (
                type_frequency[str(row["agreement_type"])],
                year_frequency[int(row["announcement_year"])],
                -int(row["back_pages"]),
                -int(row["total_pages"]),
                str(row["agreement_uuid"]),
            ),
        )

        for row in year_rows:
            agreement_uuid = str(row["agreement_uuid"])
            year = int(row["announcement_year"])
            agreement_type = str(row["agreement_type"])
            candidate_splits = [
                split_name
                for split_name in split_names
                if year_counts[(year, split_name)] < year_target_map[year][split_name]
            ]
            if not candidate_splits:
                candidate_splits = split_names

            def _score(split_name: str) -> tuple[int, int, int]:
                return (
                    type_counts[(agreement_type, split_name)] - type_target_map[agreement_type][split_name],
                    global_counts[split_name] - global_targets[split_name],
                    split_tiebreak[split_name],
                )

            chosen_split = min(candidate_splits, key=_score)
            split_lists[chosen_split].append(agreement_uuid)
            global_counts[chosen_split] += 1
            year_counts[(year, chosen_split)] += 1
            type_counts[(agreement_type, chosen_split)] += 1

    train_ids = sorted(split_lists["train"])
    val_ids = sorted(split_lists["val"])
    test_ids = sorted(split_lists["test"])
    split_map = {
        agreement_uuid: split_name
        for split_name, split_ids in (
            ("train", train_ids),
            ("val", val_ids),
            ("test", test_ids),
        )
        for agreement_uuid in split_ids
    }
    agreement_details = [
        {
            "agreement_uuid": str(row["agreement_uuid"]),
            "split": split_map[str(row["agreement_uuid"])],
            "announcement_year": int(row["announcement_year"]),
            "agreement_type": str(row["agreement_type"]),
            "sig_pages": int(row["sig_pages"]),
            "back_pages": int(row["back_pages"]),
            "total_pages": int(row["total_pages"]),
        }
        for row in agreement_meta.to_dict("records")
    ]
    agreement_type_counts_by_split = {
        split_name: {
            agreement_type: int(
                cast(
                    int,
                    (
                        (agreement_meta["agreement_type"] == agreement_type)
                        & (agreement_meta["agreement_uuid"].isin(split_lists[split_name]))
                    ).sum(),
                )
            )
            for agreement_type in AGREEMENT_TYPE_LABELS
        }
        for split_name in ("train", "val", "test")
    }
    split_series = pd.Series(
        [split_map[str(agreement_uuid)] for agreement_uuid in agreement_meta["agreement_uuid"].tolist()],
        index=agreement_meta.index,
    )
    year_counts_table = pd.crosstab(
        agreement_meta["announcement_year"],
        split_series,
    )
    year_counts_by_split: dict[str, dict[str, int]] = {}
    for row_index, year_value in enumerate(year_counts_table.index.tolist()):
        year_key = str(int(year_value))
        year_row = cast(pd.Series, year_counts_table.iloc[row_index])
        year_counts_by_split[year_key] = {}
        for split_name in ("train", "val", "test"):
            if split_name in year_row.index:
                year_counts_by_split[year_key][split_name] = int(cast(int, year_row[split_name]))
            else:
                year_counts_by_split[year_key][split_name] = 0

    manifest: SplitManifest = {
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
        "meta": {
            "n_splits": n_splits,
            "test_fold_index": test_fold_index,
            "val_fold_index": resolved_val_fold_index,
            "split_seed": split_seed,
            "stratification_strategy": "announcement_year_and_agreement_type",
        },
        "details": {
            "split_counts": {
                "train": len(train_ids),
                "val": len(val_ids),
                "test": len(test_ids),
            },
            "agreement_type_counts_by_split": agreement_type_counts_by_split,
            "year_counts_by_split": year_counts_by_split,
            "agreement_details": agreement_details,
        },
    }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    _ = split_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest


def load_split_manifest(split_path: Path) -> SplitManifest:
    manifest_raw = json.loads(split_path.read_text(encoding="utf-8"))
    if not isinstance(manifest_raw, dict):
        raise ValueError("Split manifest must be a mapping.")
    required_keys = {"train", "val", "test", "meta", "details"}
    missing = required_keys - set(manifest_raw)
    if missing:
        raise ValueError(f"Split manifest missing keys: {sorted(missing)}")

    train_ids = [str(agreement_id) for agreement_id in cast(list[object], manifest_raw["train"])]
    val_ids = [str(agreement_id) for agreement_id in cast(list[object], manifest_raw["val"])]
    test_ids = [str(agreement_id) for agreement_id in cast(list[object], manifest_raw["test"])]
    meta_raw = cast(dict[str, object], manifest_raw["meta"])
    details_raw = _coerce_dict(manifest_raw["details"], field_name="details")
    return {
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
        "meta": {
            "n_splits": _coerce_int(meta_raw["n_splits"], field_name="n_splits"),
            "test_fold_index": _coerce_int(
                meta_raw["test_fold_index"],
                field_name="test_fold_index",
            ),
            "val_fold_index": _coerce_int(
                meta_raw["val_fold_index"],
                field_name="val_fold_index",
            ),
            "split_seed": _coerce_int(meta_raw["split_seed"], field_name="split_seed"),
            "stratification_strategy": _coerce_str(
                meta_raw["stratification_strategy"],
                field_name="stratification_strategy",
            ),
        },
        "details": details_raw,
    }


def load_or_create_split_manifest(
    df: pd.DataFrame,
    *,
    split_path: Path,
    n_splits: int,
    test_fold_index: int,
    val_fold_index: int | None,
    split_seed: int,
) -> SplitManifest:
    if split_path.exists():
        manifest = load_split_manifest(split_path)
        manifest_meta = manifest["meta"]
        expected_val_fold_index = (
            (test_fold_index + 1) % manifest_meta["n_splits"]
            if val_fold_index is None
            else val_fold_index
        )
        if (
            manifest_meta["n_splits"] != n_splits
            or manifest_meta["test_fold_index"] != test_fold_index
            or manifest_meta["val_fold_index"] != expected_val_fold_index
            or manifest_meta["split_seed"] != split_seed
            or manifest_meta["stratification_strategy"] != "announcement_year_and_agreement_type"
        ):
            raise ValueError(
                f"Existing split manifest at {split_path} does not match the requested fold "
                + "configuration. Delete the file to regenerate it."
            )
    else:
        manifest = create_split_manifest(
            df,
            split_path=split_path,
            n_splits=n_splits,
            test_fold_index=test_fold_index,
            val_fold_index=val_fold_index,
            split_seed=split_seed,
        )

    current_agreement_ids = set(
        str(agreement_id) for agreement_id in df["agreement_uuid"].drop_duplicates().tolist()
    )
    split_id_sets = {
        split_name: set(manifest[split_name])
        for split_name in ("train", "val", "test")
    }
    if split_id_sets["train"] & split_id_sets["val"]:
        raise ValueError("Split manifest has overlap between train and val agreements.")
    if split_id_sets["train"] & split_id_sets["test"]:
        raise ValueError("Split manifest has overlap between train and test agreements.")
    if split_id_sets["val"] & split_id_sets["test"]:
        raise ValueError("Split manifest has overlap between val and test agreements.")

    manifest_ids = split_id_sets["train"] | split_id_sets["val"] | split_id_sets["test"]
    if manifest_ids != current_agreement_ids:
        raise ValueError(
            f"Split manifest at {split_path} does not cover the current dataset exactly."
        )
    return manifest


def split_dataframe_from_manifest(
    df: pd.DataFrame,
    manifest: SplitManifest,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = cast(pd.DataFrame, df[df["agreement_uuid"].isin(manifest["train"])].copy())
    val_df = cast(pd.DataFrame, df[df["agreement_uuid"].isin(manifest["val"])].copy())
    test_df = cast(pd.DataFrame, df[df["agreement_uuid"].isin(manifest["test"])].copy())
    return train_df, val_df, test_df
