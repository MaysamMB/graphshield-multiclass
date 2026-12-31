"""Checks on the saved split files. Run from the repository root: python -m pytest"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cleaning import CLASSES, removal_reason  # noqa: E402
from split import RATIOS, assign_parts, twin_groups  # noqa: E402


@pytest.fixture(scope="module")
def saved():
    return pd.concat([pd.read_csv(ROOT / f"data/splits/{part}.csv", low_memory=False)
                     .assign(part=part) for part in RATIOS], ignore_index=True)


def test_every_type_is_in_every_part(saved):
    for part in RATIOS:
        assert set(saved.loc[saved["part"] == part, "type"]) == set(CLASSES)


def test_every_row_connects_two_devices(saved):
    assert (removal_reason(saved) == "").all()


def test_no_row_is_repeated(saved):
    assert not saved.drop(columns="part").duplicated().any()


def test_twins_are_never_separated(saved):
    groups = twin_groups(saved.drop(columns="part"))
    assert saved["part"].groupby(groups).nunique().max() == 1


def test_ratios_are_close_to_target_for_every_type(saved):
    shares = pd.crosstab(saved["type"], saved["part"], normalize="index")
    for part, ratio in RATIOS.items():
        assert (shares[part] - ratio).abs().max() < 0.01


def test_no_row_was_lost(saved):
    report = json.loads((ROOT / "reports/split_report.json").read_text(encoding="utf-8"))
    cleaning = report["cleaning"]
    removed = (sum(cleaning["removed_not_between_two_devices"].values())
               + cleaning["removed_exact_duplicates"])
    assert len(saved) == cleaning["clean_rows"] == cleaning["raw_rows"] - removed


def test_split_is_repeatable(saved):
    sample = saved.drop(columns="part").groupby("type").head(300).reset_index(drop=True)
    assert assign_parts(sample).equals(assign_parts(sample))
