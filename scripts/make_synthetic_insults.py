#!/usr/bin/env python3
"""Create a deterministic, non-claim synthetic binary text control dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


NEUTRAL = [
    "I disagree with this point but appreciate the discussion",
    "The article could explain the evidence in more detail",
    "Thank you for sharing a thoughtful and clear response",
    "This proposal needs another review before we decide",
]
INSULT = [
    "You are a foolish person and this comment is ridiculous",
    "Only an ignorant bully would write such a nasty response",
    "That is a stupid argument from a rude and careless writer",
    "Your ridiculous claim makes you sound completely foolish",
]


def make_rows(n_rows: int) -> pd.DataFrame:
    rows = []
    for index in range(n_rows):
        is_insult = int(index % 5 == 0)
        source = INSULT if is_insult else NEUTRAL
        text = source[index % len(source)]
        rows.append(
            {
                "id": f"synthetic-{index:05d}",
                "Insult": is_insult,
                "Date": f"2020{(index % 12) + 1:02d}{(index % 28) + 1:02d}",
                "Comment": f"{text}. unique marker sample{index:05d}",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("tmp/synthetic_insults"))
    parser.add_argument("--train-rows", type=int, default=200)
    parser.add_argument("--test-rows", type=int, default=40)
    args = parser.parse_args()
    if args.train_rows < 25 or args.test_rows < 1:
        raise ValueError("need at least 25 train rows and one test row")
    args.output.mkdir(parents=True, exist_ok=True)
    make_rows(args.train_rows).to_csv(args.output / "train.csv", index=False)
    test = make_rows(args.test_rows).drop(columns="Insult")
    test["id"] = [f"synthetic-test-{index:05d}" for index in range(len(test))]
    test.to_csv(args.output / "test.csv", index=False)
    print(f"wrote {args.train_rows} train and {args.test_rows} test rows to {args.output}")


if __name__ == "__main__":
    main()
