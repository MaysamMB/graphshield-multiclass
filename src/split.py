"""Clean the file and split the connections into train, validation and test (70/15/15).

Run from the repository root:
    python src/split.py

Two rules are applied:
1. Stratified: every traffic type is split 70/15/15 on its own, so all ten types
   appear in the three parts.
2. Twins stay together: connections that are identical except for the source port
   are placed in the same part. Otherwise the model could be tested on copies of
   what it saw in training.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from cleaning import CLASSES, clean, load_raw

RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
ROOT = Path(__file__).resolve().parents[1]


def twin_groups(data: pd.DataFrame) -> pd.Series:
    """Give the same number to connections that differ only in src_port."""
    columns = [column for column in data.columns if column != "src_port"]
    return data.groupby(columns, sort=False, dropna=False).ngroup()


def assign_parts(data: pd.DataFrame, seed: int = SEED) -> pd.Series:
    """Return the part (train, val or test) of every row."""
    groups = twin_groups(data)
    part_of_group: dict[int, str] = {}
    for name in CLASSES:
        rows = groups[data["type"] == name]
        # Shuffle, then place the largest groups first so the ratios stay accurate.
        sizes = rows.value_counts(sort=False).sample(frac=1, random_state=seed)
        sizes = sizes.sort_values(ascending=False, kind="stable")
        target = {part: ratio * len(rows) for part, ratio in RATIOS.items()}
        free = dict(target)
        for group, size in sizes.items():
            fitting = [part for part in RATIOS if free[part] >= size] or list(RATIOS)
            part = max(fitting, key=lambda p: free[p] / target[p])
            part_of_group[group] = part
            free[part] -= size
    return groups.map(part_of_group)


def summarise(cleaning: dict, data: pd.DataFrame, parts: pd.Series) -> tuple[pd.DataFrame, dict]:
    counts = pd.crosstab(data["type"], parts).reindex(index=CLASSES, columns=list(RATIOS))
    counts["total"] = counts.sum(axis=1)
    counts.loc["total"] = counts.sum()
    groups = twin_groups(data)
    report = {
        "seed": SEED,
        "target_ratios": RATIOS,
        "cleaning": cleaning,
        "twin_groups": int(groups.nunique()),
        "twin_groups_in_more_than_one_part": int((parts.groupby(groups).nunique() > 1).sum()),
        "actual_ratios": {part: round(float((parts == part).mean()), 4) for part in RATIOS},
        "rows_per_type": {str(k): {c: int(v) for c, v in row.items()}
                          for k, row in counts.iterrows()},
    }
    return counts, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/train_test_network.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/splits")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    args = parser.parse_args()

    raw = load_raw(args.input)
    data, cleaning = clean(raw)
    parts = assign_parts(data)
    counts, report = summarise(cleaning, data, parts)

    args.output.mkdir(parents=True, exist_ok=True)
    args.reports.mkdir(parents=True, exist_ok=True)
    for part in RATIOS:
        # Shuffle: the original file is sorted by traffic type.
        rows = data[parts == part].sample(frac=1, random_state=SEED)
        rows.to_csv(args.output / f"{part}.csv", index=False, lineterminator="\n")
    counts.to_csv(args.reports / "split_counts.csv", lineterminator="\n")
    (args.reports / "split_report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                    encoding="utf-8")
    print("Cleaning:", json.dumps(cleaning, indent=2))
    print(counts.to_string())
    print("Actual ratios:", report["actual_ratios"])


if __name__ == "__main__":
    main()
