"""Show reserved-source performance beside exposed cross-provider transfer failure."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserved", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--basic-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output filename stem")
    args = parser.parse_args()
    paths = [args.output.with_suffix(suffix) for suffix in [".png", ".svg", ".json"]]
    if any(path.exists() for path in paths):
        raise FileExistsError("Plot outputs already exist")
    inputs = [args.reserved / "metrics.json", args.external / "metrics.json", args.basic_audit / "summary.json"]
    reserved, external, audit = [json.loads(path.read_text()) for path in inputs]
    primary = "pooled_graph_plus_legacy"
    if external["new_blind_test"] or external["model_tuning"] != "none":
        raise ValueError("This figure requires the exposed, untuned stress diagnostic")
    if reserved["metrics"][primary]["threshold"] != external["model_metrics"][primary]["threshold"]:
        raise ValueError("The same frozen cutoff must be used")
    u = audit["by_label"]["U"]
    composed = u["selected_basic_and_domain"] / u["all_drawn"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.1))
    positions = np.arange(2)
    names = ["V4 reserved\nCoRE2024 / hMOF", "Historical external\n4 other U providers"]
    for offset, key, label, color in [(-.18, primary, "Frozen V4 primary", "#1463a0"),
                                       (.18, "fixed_reference", "Frozen DFT reference", "#dc8b24")]:
        values = [reserved["metrics"][key]["source_ROC_AUC"], external["model_metrics"][key]["source_ROC_AUC"]]
        bars = axes[0].bar(positions + offset, values, .34, color=color, label=label)
        axes[0].bar_label(bars, labels=[f"{value:.4f}" for value in values], padding=4, fontsize=9)
    axes[0].set(xticks=positions, xticklabels=names, ylim=(0, 1.13), ylabel="Source ROC AUC (scored only)",
                title="High AUC does not ensure cutoff transfer")
    axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2, fontsize=8, frameon=False)
    values = [100 * reserved["primary_operation"]["U_selected_and_eligible_all_drawn"], 100 * composed]
    bars = axes[1].bar(positions, values, .55, color=["#168b81", "#b84c4c"])
    axes[1].bar_label(bars, labels=[f"{value:.2f}%" for value in values], padding=5, fontsize=11)
    axes[1].axhline(15, color="#6b7175", linewidth=1.2, linestyle="--")
    axes[1].text(1.42, 16.8, "15% budget", ha="right", fontsize=9)
    axes[1].set(xticks=positions, xticklabels=names, ylim=(0, 96), ylabel="Selected and eligible / all U (%)",
                title="Frozen cutoff fails the external U budget")
    axes[1].text(1, 89, f"{u['selected_basic_and_domain']} / {u['all_drawn']} U\nafter basic CIF checks", ha="center", fontsize=9, color="#8d3333")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("V4 raw-source study: broad deployment withheld", fontsize=14, fontweight="bold", y=.98)
    footer = ("Different populations: reserved 941 (939 scored); historical external 1956 (all scored, already exposed).\n"
              "Same frozen heads/cutoffs; no retuning. U is hypothetical-source data, not experimental failure. No laboratory success claim.")
    fig.text(.5, .025, footer, ha="center", va="bottom", fontsize=8, color="#515b63")
    fig.tight_layout(rect=(0, .13, 1, .93), w_pad=3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths[0], dpi=250)
    fig.savefig(paths[1])
    paths[1].write_text("\n".join(line.rstrip() for line in paths[1].read_text().splitlines()) + "\n")
    plt.close(fig)
    paths[2].write_text(json.dumps({"scope": __doc__, "inputs_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
        "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "external_U_selected_basic_domain": u["selected_basic_and_domain"],
        "external_U_all_drawn": u["all_drawn"], "external_basic_filter_does_not_rescue_budget": composed > .15,
        "new_blind_test": False, "broad_deployment_qualified": False}, indent=2) + "\n")
    print(json.dumps({"outputs": [str(path) for path in paths]}))


if __name__ == "__main__":
    main()
