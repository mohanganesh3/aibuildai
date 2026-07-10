#!/usr/bin/env python3
"""Create deterministic, non-benchmark text data for the full pipeline rehearsal."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


AUTHOR_WORDS = {
    "EAP": "raven chamber midnight telltale shadow",
    "HPL": "eldritch cosmic abyss ancient cyclopean",
    "MWS": "creature science human life arctic",
}


def build(output: Path) -> None:
    rows = []
    for author, vocabulary in AUTHOR_WORDS.items():
        for index in range(30):
            if index % 10 == 0:
                text = f"{vocabulary} brief specimen {author} {index}"
            elif index % 11 == 0:
                text = (
                    f"{vocabulary} long synthetic specimen {author} {index} "
                    + "measured lexical extension " * 14
                )
            else:
                spacer = "   " if index % 7 == 0 else " "
                text = (
                    f"{vocabulary}{spacer}synthetic sentence {index} for class {author}; "
                    f"this row has immutable identity and fold-local transformations."
                )
            rows.append({"id": f"{author}-{index:03d}", "text": text, "author": author})
    test = [
        {
            "id": f"test-{author}-{index:02d}",
            "text": f"{vocabulary} unseen synthetic test sentence {index}",
        }
        for author, vocabulary in AUTHOR_WORDS.items()
        for index in range(5)
    ]
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "train.csv", index=False)
    pd.DataFrame(test).to_csv(output / "test.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("tmp/synthetic_spooky"))
    args = parser.parse_args()
    build(args.out)
    print(f"synthetic rehearsal data written to {args.out}")


if __name__ == "__main__":
    main()
