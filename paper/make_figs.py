"""Generate evidence-only figures from paper/analysis_out_<date>.json."""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GREY = "#666666"


def latest_analysis() -> str:
    matches = sorted(glob.glob(os.path.join("paper", "analysis_out_*.json")))
    if not matches:
        raise FileNotFoundError("No paper/analysis_out_*.json found")
    return matches[-1]


def ci_error(ci: dict) -> tuple:
    mean = ci["mean"]
    return np.asarray([[max(0.0, mean - ci["ci_low"])], [max(0.0, ci["ci_high"] - mean)]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=None)
    parser.add_argument("--figdir", default=os.path.join("paper", "figs"))
    args = parser.parse_args()
    input_path = args.input or latest_analysis()
    with open(input_path, "r", encoding="utf-8") as handle:
        out = json.load(handle)

    os.makedirs(args.figdir, exist_ok=True)
    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "font.family": "serif",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    fs = sorted(out["sweep_f_k"], key=int)
    fig, axes = plt.subplots(1, len(fs), figsize=(7.1, 2.5), sharey=True)
    if len(fs) == 1:
        axes = [axes]
    for ax, f in zip(axes, fs):
        kmap = out["sweep_f_k"][f]
        ks = sorted(kmap, key=int)
        fed = [kmap[k]["fedavg_concentrated_recall"] for k in ks]
        mk = [kmap[k]["multikrum_concentrated_recall"] for k in ks]
        x = np.asarray([int(k) for k in ks], dtype=float)
        ax.axvline(int(f), color=GREY, linestyle=":", linewidth=1)
        ax.errorbar(
            x - 0.05,
            [v["mean"] for v in fed],
            yerr=[
                [v["mean"] - v["ci_low"] for v in fed],
                [v["ci_high"] - v["mean"] for v in fed],
            ],
            fmt="o-", color=BLUE, capsize=2, ms=4, lw=1.1, label="FedAvg",
        )
        ax.errorbar(
            x + 0.05,
            [v["mean"] for v in mk],
            yerr=[
                [v["mean"] - v["ci_low"] for v in mk],
                [v["ci_high"] - v["mean"] for v in mk],
            ],
            fmt="s-", color=ORANGE, capsize=2, ms=4, lw=1.1, label="Multi-Krum",
        )
        ax.set_title(f"$f={f}$")
        ax.set_xticks(x)
        ax.set_xlabel("$k$")
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Concentrated-class recall")
    axes[-1].legend(frameon=False, loc="best")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(args.figdir, "fig_k_sweep.pdf"))
    fig.savefig(os.path.join(args.figdir, "fig_k_sweep.png"), dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(fs), figsize=(7.1, 2.5), sharey=True)
    if len(fs) == 1:
        axes = [axes]
    for ax, f in zip(axes, fs):
        kmap = out["sweep_f_k"][f]
        ks = sorted(kmap, key=int)
        x = np.asarray([int(k) for k in ks], dtype=float)
        acc = [kmap[k]["holder_acceptance"] for k in ks]
        floor = [
            (
                kmap[k]["worst_case_minimum_acceptance"]
                if "worst_case_minimum_acceptance" in kmap[k]
                else kmap[k]["worst_case_acceptance_line"]
            )
            for k in ks
        ]
        chance = [kmap[k]["chance_acceptance_line"] for k in ks]
        ax.plot(
            x, floor, "--", color=GREY, marker="^", ms=4, lw=1,
            label="Worst-case lower bound",
        )
        ax.plot(x, chance, ":", color=GREEN, marker="x", ms=4, lw=1, label="Chance line")
        ax.errorbar(
            x,
            [v["mean"] for v in acc],
            yerr=[
                [v["mean"] - v["ci_low"] for v in acc],
                [v["ci_high"] - v["mean"] for v in acc],
            ],
            fmt="s-", color=ORANGE, capsize=2, ms=4, lw=1.1, label="Observed",
        )
        ax.axvline(int(f), color=GREY, linestyle=":", linewidth=1)
        ax.set_title(f"$f={f}$")
        ax.set_xticks(x)
        ax.set_xlabel("$k$")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Holder acceptance")
    axes[-1].legend(frameon=False, loc="lower right")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(args.figdir, "fig_holder_acceptance.pdf"))
    fig.savefig(os.path.join(args.figdir, "fig_holder_acceptance.png"), dpi=300)
    plt.close(fig)

    layout = out["single_factor_layout"]
    names = [
        "dirichlet_0_3_background",
        "all_three_rare_classes_concentrated",
    ]
    available_layout = [
        name for name in names
        if name in layout and "paired_vs_confirmatory" in layout[name]
    ]
    if available_layout:
        labels = [
            "Dirichlet 0.3 background",
            "All three rare classes",
        ]
        selected_labels = [
            labels[names.index(name)] for name in available_layout
        ]
        diffs = []
        cis = []
        for name in available_layout:
            paired = layout[name]["paired_vs_confirmatory"]
            diffs.append(paired["mean_difference"])
            cis.append([paired["paired_t_ci_low"], paired["paired_t_ci_high"]])
        fig, ax = plt.subplots(figsize=(3.45, 2.5))
        y = np.arange(len(available_layout))
        ax.axvline(0, color="black", linewidth=0.8)
        ax.errorbar(
            diffs,
            y,
            xerr=[
                [d - c[0] for d, c in zip(diffs, cis)],
                [c[1] - d for d, c in zip(diffs, cis)],
            ],
            fmt="o", color=BLUE, capsize=3, ms=5, lw=1.1,
        )
        ax.set_yticks(y, selected_labels)
        ax.set_xlabel("Paired concentrated-recall difference")
        ax.set_title("Single-factor layout test")
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        fig.savefig(os.path.join(args.figdir, "fig_protocols.pdf"))
        fig.savefig(os.path.join(args.figdir, "fig_protocols.png"), dpi=300)
        plt.close(fig)

    if out.get("poisoning"):
        arms = ("fedavg", "multikrum", "trimmed_mean", "fltrust")
        colors = {"fedavg": BLUE, "multikrum": ORANGE, "trimmed_mean": PURPLE, "fltrust": GREEN}
        markers = {"fedavg": "o", "multikrum": "s", "trimmed_mean": "D", "fltrust": "^"}
        fig, ax = plt.subplots(figsize=(3.45, 2.7))
        for arm in arms:
            if arm not in out["poisoning"]:
                continue
            rows = out["poisoning"][arm]["per_seed"]
            asr = np.asarray([r["asr"] for r in rows if r["asr"] is not None], dtype=float)
            recall = np.asarray([
                r["concentrated_class_recall"] for r in rows if r["asr"] is not None
            ], dtype=float)
            if len(asr) == 0:
                continue
            ax.scatter(
                asr,
                recall,
                s=13,
                color=colors[arm],
                marker=markers[arm],
                alpha=0.3,
                linewidths=0.0,
            )
            ax.errorbar(
                float(np.mean(asr)),
                float(np.mean(recall)),
                xerr=float(np.std(asr, ddof=1)),
                yerr=float(np.std(recall, ddof=1)),
                fmt=markers[arm],
                markersize=6,
                capsize=2,
                color=colors[arm],
                label=arm.replace("_", " ").title(),
            )
        ax.set_xlabel("Backdoor ASR")
        ax.set_ylabel("Concentrated-class recall")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=6.5, loc="lower left")
        fig.tight_layout()
        fig.savefig(os.path.join(args.figdir, "fig_poison.pdf"))
        fig.savefig(os.path.join(args.figdir, "fig_poison.png"), dpi=300)
        plt.close(fig)

    print(input_path)
    print(args.figdir)


if __name__ == "__main__":
    main()
