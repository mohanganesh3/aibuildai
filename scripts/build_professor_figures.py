#!/usr/bin/env python3
"""Build deterministic professor-facing figures from frozen result artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


NAVY = "#17324D"
BLUE = "#2F6BFF"
TEAL = "#169C8C"
ORANGE = "#E47B31"
RED = "#C94C4C"
INK = "#17202A"
MUTED = "#667085"
GRID = "#D9E0E8"
PAPER = "#F7F9FC"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def add_box(ax, x, y, width, height, title, body, color, *, linewidth=1.5):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor="white",
        edgecolor=color,
        linewidth=linewidth,
    )
    ax.add_patch(patch)
    ax.text(x + 0.025, y + height - 0.055, title, fontsize=12, fontweight="bold", color=color, va="top")
    ax.text(x + 0.025, y + height - 0.115, body, fontsize=9.5, color=INK, va="top", linespacing=1.3)


def arrow(ax, start, end, color=NAVY, style="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=14,
            linewidth=1.6,
            color=color,
            connectionstyle="arc3,rad=0",
        )
    )


def architecture(output: Path) -> None:
    figure, ax = plt.subplots(figsize=(13, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    figure.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    ax.text(0.04, 0.95, "Auditable joint model–data search", fontsize=22, fontweight="bold", color=NAVY, va="top")
    ax.text(0.04, 0.905, "External coordination; parent systems remain hash-pinned and independently attributable", fontsize=11, color=MUTED, va="top")

    add_box(ax, 0.055, 0.57, 0.23, 0.21, "MODEL EDGE", "AIBuildAI artifact adapter\nAlgorithm hash may change\nData hash fixed", BLUE)
    add_box(ax, 0.385, 0.57, 0.23, 0.21, "UNIFIED COORDINATOR", "Chooses model, data, or\ninteraction action\nRecords reason + expected cost", NAVY, linewidth=2.2)
    add_box(ax, 0.715, 0.57, 0.23, 0.21, "DATA EDGE", "DataMaster loader adapter\nData hash may change\nAlgorithm hash fixed", TEAL)
    add_box(ax, 0.22, 0.27, 0.25, 0.18, "IMMUTABLE JUDGE", "Grouped OOF folds · log loss/AUC\nCPU · wall · RSS · leakage checks", ORANGE)
    add_box(ax, 0.53, 0.27, 0.25, 0.18, "APPEND-ONLY MEMORY", "Content-addressed states + OOF\nTyped edges · failures · decisions", NAVY)
    add_box(ax, 0.35, 0.02, 0.30, 0.16, "STRUCTURAL ACQUISITION", "Additive completion · transfer reliability\nInteraction uncertainty", RED)

    arrow(ax, (0.285, 0.675), (0.385, 0.675), BLUE)
    arrow(ax, (0.615, 0.675), (0.715, 0.675), TEAL)
    arrow(ax, (0.50, 0.57), (0.39, 0.45), ORANGE)
    arrow(ax, (0.50, 0.57), (0.655, 0.45), NAVY)
    arrow(ax, (0.47, 0.36), (0.53, 0.36), NAVY)
    arrow(ax, (0.655, 0.27), (0.56, 0.18), RED)
    arrow(ax, (0.44, 0.18), (0.44, 0.27), RED)
    ax.text(0.055, 0.49, "Every evaluated solution is one typed cell  (algorithm_state, data_state)", fontsize=12, fontweight="bold", color=INK)
    save(figure, output / "architecture.png")


def score_matrix(results_path: Path, task: str, ax, title: str, row_order: list[str], col_order: list[str]) -> None:
    frame = pd.read_csv(results_path)
    matrix = (
        frame.groupby(["row", "col"])["cv_logloss"].mean().unstack().reindex(index=row_order, columns=col_order)
    )
    values = matrix.to_numpy()
    image = ax.imshow(values, cmap="Blues_r", aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.4f}", ha="center", va="center", fontsize=9, color=INK, fontweight="bold" if values[i, j] == values.min() else "normal")
    ax.set_xticks(range(len(col_order)), [value.replace("_", "\n") for value in col_order], fontsize=8)
    ax.set_yticks(range(len(row_order)), [value.replace("_", " ") for value in row_order], fontsize=9)
    ax.set_title(title, fontsize=14, fontweight="bold", color=NAVY, loc="left")
    ax.set_xlabel("Data state", color=MUTED)
    ax.set_ylabel("Algorithm state", color=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def matrices(root: Path, output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.7), gridspec_kw={"width_ratios": [1.25, 1]})
    score_matrix(
        root / "out/spooky_results.csv",
        "spooky",
        axes[0],
        "Spooky · mean 5-fold OOF log loss",
        ["anchor", "cnb", "lgbm_svd", "mlp_svd", "tfidf_lr"],
        ["D0_baseline", "D1_clean", "D2_lenfilter", "D3_concat"],
    )
    score_matrix(
        root / "out/sms_open_replication_results.csv",
        "sms",
        axes[1],
        "SMS replication · mean OOF log loss",
        ["anchor", "cnb", "tfidf_lr"],
        ["D0_baseline", "D1_clean", "D2_lenfilter", "D3_rebalance"],
    )
    figure.suptitle("Measured score lattices (lower is better)", fontsize=20, fontweight="bold", color=NAVY, x=0.055, ha="left")
    figure.text(0.055, 0.925, "108 cells total across primary, controlled, and replication arms; the two complete primary lattices are shown", fontsize=10.5, color=MUTED)
    figure.tight_layout(rect=[0.03, 0.03, 0.98, 0.88])
    save(figure, output / "score_matrices.png")


def policy_cost(root: Path, output: Path) -> None:
    replay = load_json(root / "out/spooky_replay_summary.json")
    labels = []
    ratios = []
    costs = []
    for record in replay["summary"]:
        if record["replay_mode"] != "mean":
            continue
        labels.append(
            {
                "uniform_random": "Uniform random",
                "prior_free_ucb1": "Prior-free UCB1",
                "additive_completion_greedy": "Additive completion",
                "sarvam_prior_greedy": "Sarvam-prior greedy",
                "puct_style_hierarchical": "PUCT-style + Sarvam",
            }[record["policy"]]
        )
        ratios.append(record["exact_best_cost_ratio_vs_uniform_random"])
        costs.append(record["exact_best_cost_median_s"])
    order = np.argsort(ratios)[::-1]
    labels = [labels[index] for index in order]
    ratios = [ratios[index] for index in order]
    costs = [costs[index] for index in order]
    colors = [RED if ratio > 1.25 else ORANGE if ratio > 1 else TEAL if ratio < 0.75 else NAVY for ratio in ratios]
    figure, ax = plt.subplots(figsize=(10.5, 5.8))
    y = np.arange(len(labels))
    ax.barh(y, ratios, color=colors, height=0.62)
    ax.axvline(1, color=INK, linewidth=1.2, linestyle="--")
    for yi, ratio, cost in zip(y, ratios, costs):
        ax.text(ratio + 0.025, yi, f"{ratio:.3f}×  ·  {cost:,.0f}s", va="center", fontsize=10, color=INK)
    ax.set_yticks(y, labels, fontsize=10)
    ax.set_xlim(0, 1.65)
    ax.set_xlabel("Median cost to exact best cell, ratio vs uniform random", color=MUTED)
    ax.set_title("Structure beat the LLM prior", fontsize=20, fontweight="bold", color=NAVY, loc="left", pad=18)
    ax.text(0, 1.03, "1,000 frozen-outcome simulations per policy; lower is better", transform=ax.transAxes, fontsize=10.5, color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(figure, output / "policy_cost.png")


def paired_effects(root: Path, output: Path) -> None:
    controlled = load_json(root / "out/spooky_controlled_bridge_comparison.json")
    sms = load_json(root / "out/sms_open_replication_binary_summary.json")
    records = [
        (
            "Spooky data-state ensemble",
            controlled["after"]["paired_vs_before"]["candidate_minus_reference_logloss"],
            controlled["after"]["paired_vs_before"]["paired_stratified_ci95"],
            TEAL,
        ),
        (
            "Released-tree DataMaster loader",
            controlled["frozen_data_agent"]["seed_ensemble_paired_vs_before"]["candidate_minus_reference_logloss"],
            controlled["frozen_data_agent"]["seed_ensemble_paired_vs_before"]["paired_stratified_ci95"],
            ORANGE,
        ),
        (
            "SMS D3 rebalancing",
            sms["column_metrics"]["D3_rebalance"]["logloss_delta_vs_d0"],
            sms["column_metrics"]["D3_rebalance"]["logloss_delta_ci95"],
            BLUE,
        ),
    ]
    figure, ax = plt.subplots(figsize=(10.5, 5.3))
    y = np.arange(len(records))[::-1]
    ax.axvline(0, color=INK, linewidth=1.2)
    for yi, (label, point, interval, color) in zip(y, records):
        ax.errorbar(point, yi, xerr=[[point - interval[0]], [interval[1] - point]], fmt="o", color=color, capsize=6, linewidth=2.2, markersize=8)
        ax.text(interval[1] + 0.0002, yi, f"{point:+.6f}", va="center", fontsize=10, color=INK)
    ax.set_yticks(y, [record[0] for record in records], fontsize=10)
    ax.set_xlabel("Paired change in OOF log loss (negative is better)", color=MUTED)
    ax.set_title("Data effects: small, task-dependent, and uncertainty-bounded", fontsize=18, fontweight="bold", color=NAVY, loc="left", pad=18)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(figure, output / "paired_effects.png")


def transfer_reliability(root: Path, output: Path) -> None:
    spooky = load_json(root / "out/spooky_summary.json")
    sms = load_json(root / "out/sms_open_replication_summary.json")
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.3))
    tasks = ["Spooky", "SMS replication"]
    r2 = [spooky["loocv_r2"], sms["loocv_r2"]]
    axes[0].bar(tasks, r2, color=[NAVY, BLUE], width=0.55)
    for index, value in enumerate(r2):
        axes[0].text(index, value - 0.06, f"{value:.3f}", ha="center", color="white", fontweight="bold", fontsize=13)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Leave-one-cell-out R²", color=MUTED)
    axes[0].set_title("Additive structure replicated", fontsize=15, fontweight="bold", color=NAVY, loc="left")
    axes[0].grid(axis="y", color=GRID)
    shared_rows = ["tfidf_lr", "cnb"]
    x = np.arange(len(shared_rows))
    width = 0.34
    sp = [spooky["anchor_transfer"][row]["pearson"] for row in shared_rows]
    sm = [sms["anchor_transfer"][row]["pearson"] for row in shared_rows]
    axes[1].bar(x - width / 2, sp, width, label="Spooky", color=NAVY)
    axes[1].bar(x + width / 2, sm, width, label="SMS", color=BLUE)
    axes[1].axhline(0, color=INK, linewidth=1)
    axes[1].set_xticks(x, ["TF-IDF", "ComplementNB"])
    axes[1].set_ylim(-0.75, 1.1)
    axes[1].set_ylabel("Anchor-transfer Pearson r", color=MUTED)
    axes[1].set_title("Cheap-anchor transfer did not", fontsize=15, fontweight="bold", color=NAVY, loc="left")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", color=GRID)
    for ax in axes:
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    figure.suptitle("Replication separated the robust mechanism from the fragile shortcut", fontsize=19, fontweight="bold", color=NAVY, x=0.05, ha="left")
    figure.tight_layout(rect=[0.03, 0.02, 0.98, 0.9])
    save(figure, output / "transfer_reliability.png")


def youtube_matrix(root: Path, output: Path) -> None:
    figure, ax = plt.subplots(figsize=(12.4, 5.8))
    score_matrix(
        root / "out/youtube_external_validation_results.csv",
        "youtube",
        ax,
        "Prospective YouTube validation · leave-one-video-out log loss",
        ["anchor", "aibuildai_controlled", "cnb", "lgbm_svd"],
        [
            "D0_baseline",
            "D1_clean",
            "D2_lenfilter",
            "D3_rebalance",
            "D4_external_025",
            "D5_external_075",
        ],
    )
    figure.text(
        0.07,
        0.91,
        "The external effect is interaction-specific: D5 is best for the controlled row and LightGBM, but harms ComplementNB.",
        fontsize=10.5,
        color=MUTED,
    )
    figure.tight_layout(rect=[0.04, 0.03, 0.98, 0.87])
    save(figure, output / "youtube_matrix.png")


def youtube_external_effect(root: Path, output: Path) -> None:
    analysis = load_json(root / "out/youtube_external_validation_analysis.json")
    effect = analysis["primary_external_effect"]
    groups = list(effect["per_group"])
    display = {
        "eminem": "Eminem",
        "katyperry": "Katy Perry",
        "lmfao": "LMFAO",
        "psy": "Psy",
        "shakira": "Shakira",
    }
    labels = [display.get(value, value.title()) for value in groups] + ["Pooled"]
    values = [effect["per_group"][value]["logloss_delta"] for value in groups] + [
        effect["logloss_delta"]
    ]
    colors = [TEAL] * len(groups) + [BLUE]
    figure, ax = plt.subplots(figsize=(10.8, 5.5))
    y = np.arange(len(labels))[::-1]
    ax.axvline(0, color=INK, linewidth=1.2)
    ax.scatter(values, y, s=[70] * len(groups) + [105], color=colors, zorder=3)
    pooled = values[-1]
    interval = effect["bootstrap"]["logloss_delta_ci95"]
    ax.errorbar(
        pooled,
        y[-1],
        xerr=[[pooled - interval[0]], [interval[1] - pooled]],
        fmt="none",
        ecolor=BLUE,
        capsize=6,
        linewidth=2.4,
        zorder=2,
    )
    for yi, value in zip(y, values):
        ax.text(value - 0.00045, yi + 0.18, f"{value:+.4f}", ha="right", fontsize=9.5, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlabel("D5 external-data change in log loss (negative is better)", color=MUTED)
    ax.set_title(
        "External data improved every held-out video domain",
        fontsize=19,
        fontweight="bold",
        color=NAVY,
        loc="left",
        pad=18,
    )
    ax.text(
        0,
        1.03,
        "Pooled paired hierarchical 95% interval: [−0.0243, −0.0080]",
        transform=ax.transAxes,
        fontsize=10.5,
        color=MUTED,
    )
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(figure, output / "youtube_external_effect.png")


def youtube_systems(root: Path, output: Path) -> None:
    analysis = load_json(root / "out/youtube_external_validation_analysis.json")
    systems = analysis["systems"]
    order = ["C0", "A", "D", "ADD", "SEQ", "U2", "X"]
    colors = {
        "C0": MUTED,
        "A": BLUE,
        "D": TEAL,
        "ADD": ORANGE,
        "SEQ": NAVY,
        "U2": RED,
        "X": INK,
    }
    figure, ax = plt.subplots(figsize=(10.8, 5.8))
    for name in order:
        item = systems[name]
        x = item["process_cost_s"]
        y = item["selection_regret_vs_X"]
        size = 45 + 12 * item["cells_evaluated"]
        ax.scatter(x, y, s=size, color=colors[name], edgecolor="white", linewidth=1.2, zorder=3)
        offset_y = 7 if name not in {"SEQ", "U2", "X"} else (9 if name == "U2" else -15)
        ax.annotate(
            f"{name} · {item['cells_evaluated']} cells",
            (x, y),
            xytext=(7, offset_y),
            textcoords="offset points",
            fontsize=9.5,
            color=colors[name],
            fontweight="bold",
        )
    ax.axhline(0.002, color=ORANGE, linestyle="--", linewidth=1.2, label="Frozen regret target")
    ax.set_xscale("log")
    ax.set_xlabel("Measured process CPU cost (s, log scale)", color=MUTED)
    ax.set_ylabel("Selection regret vs exhaustive X", color=MUTED)
    ax.set_title(
        "U2 passed its absolute gate; SEQ was the stronger baseline",
        fontsize=19,
        fontweight="bold",
        color=NAVY,
        loc="left",
        pad=18,
    )
    ax.text(
        0,
        1.03,
        "Both found the oracle cell; SEQ used 9 cells / 86.0s versus U2's 13 cells / 103.7s.",
        transform=ax.transAxes,
        fontsize=10.5,
        color=MUTED,
    )
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(figure, output / "youtube_systems.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    root = args.root.resolve()
    output = (root / args.output).resolve() if not args.output.is_absolute() else args.output
    architecture(output)
    matrices(root, output)
    policy_cost(root, output)
    paired_effects(root, output)
    transfer_reliability(root, output)
    youtube_matrix(root, output)
    youtube_external_effect(root, output)
    youtube_systems(root, output)
    for path in sorted(output.glob("*.png")):
        print(path)


if __name__ == "__main__":
    main()
