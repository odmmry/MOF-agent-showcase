"""Display all fixed V5 model AUCs alongside operational coverage and U budgets."""
import argparse
import hashlib
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output filename stem")
    args = parser.parse_args()
    paths = [args.output.with_suffix(suffix) for suffix in [".png", ".svg", ".json"]]
    if any(path.exists() for path in paths):
        raise FileExistsError("Plot outputs already exist")
    source = args.evaluation / "metrics.json"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    result = json.loads(source.read_text())
    names = [("catboost_graph_plus_legacy", "V5 fixed primary", "#24659b"),
             ("catboost_graph_only", "Graph only", "#7c9bae"),
             ("catboost_composition_density", "Composition + density", "#7c9bae"),
             ("logistic_full", "Linear control", "#7c9bae"),
             ("fixed_DFT_reference", "Fixed DFT reference", "#d3953e"),
             ("fixed_V4_reference", "Fixed V4 reference", "#757575"),
             ("original_CLscore", "Original CLscore", "#aa646a")]
    assert set(result["metrics"]) == {key for key, _, _ in names}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 5.2), gridspec_kw={"width_ratios": [1.25, 1, 1.1]})
    values = [result["metrics"][key]["source_ROC_AUC"] for key, _, _ in names]
    bars = axes[0].barh(range(len(names)), values, color=[color for _, _, color in names])
    axes[0].set(yticks=range(len(names)), yticklabels=[name for _, name, _ in names], xlim=(0, 1.13), xlabel="Source ROC AUC (scored only)", title="All fixed models")
    axes[0].invert_yaxis()
    axes[0].bar_label(bars, labels=[f"{value:.4f}" for value in values], padding=4, fontsize=9)
    op = result["primary_operation"]
    coverage_values = [100 * op[key] for key in ["P_eligible_all_drawn", "U_eligible_all_drawn", "P_selected_and_eligible_all_drawn"]]
    bars = axes[1].bar(range(3), coverage_values, width=.56, color=["#24659b" if v >= 80 else "#aa5151" for v in coverage_values])
    axes[1].bar_label(bars, labels=[f"{v:.1f}%" for v in coverage_values], padding=5)
    axes[1].set(xticks=range(3), xticklabels=["P eligible", "U eligible", "P selected\n+ eligible"], ylim=(0, 112), ylabel="% of each source class drawn", title="Coverage and P selection")
    axes[1].axhline(80, color="#995245", linestyle="--", linewidth=1, label="80% minimum")
    axes[1].legend(frameon=False, fontsize=8, loc="upper center")
    providers = result["heldout_U_providers"]
    u_values = [100 * op["U_selected_and_eligible_all_drawn"]] + [100 * providers[key]["selected_and_eligible_all_drawn"] for key in ["ARC-DB7", "ARC-DB15"]]
    bars = axes[2].bar(range(3), u_values, width=.6, color=["#24659b" if v <= 15 else "#aa5151" for v in u_values])
    axes[2].bar_label(bars, labels=[f"{v:.1f}%" for v in u_values], padding=5)
    axes[2].set(xticks=range(3), xticklabels=["All U", "DB7", "DB15"], ylim=(0, 112), ylabel="Selected + eligible (% of all drawn U)", title=f"Hypothetical U: n={result['coverage']['U_drawn']}")
    axes[2].axhline(15, color="#995245", linestyle="--", linewidth=1, label="15% maximum")
    axes[2].legend(frameon=False, fontsize=8, loc="upper center")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    passed = result["statistical_passed"]
    fig.suptitle("V5 first provider holdout | statistical gates " + ("PASS" if passed else "FAIL") + " | runtime NOT qualified", fontsize=14, fontweight="bold", color="#24659b" if passed else "#994545")
    coverage = result["coverage"]
    failed = [key for key, value in result["statistical_gates"].items() if not value]
    footer = (f"{coverage['scored']}/{coverage['drawn']} scored; all failures retained in operational denominators. P/U are source labels, not experimental outcomes.\n"
              + textwrap.fill("Fixed validation cutoffs; no test tuning. Failed gates: " + (", ".join(failed) if failed else "none; runtime and scientific scope restrictions remain"), width=155))
    fig.text(.5, .025, footer, ha="center", va="bottom", fontsize=8, color="#555d65")
    fig.tight_layout(rect=(0, .16, 1, .92), w_pad=2.5)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths[0], dpi=220)
    fig.savefig(paths[1])
    paths[1].write_text("\n".join(line.rstrip() for line in paths[1].read_text().splitlines()) + "\n")
    plt.close(fig)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    paths[2].write_text(json.dumps(dict(scope=__doc__, metrics_sha256=digest,
        program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        data_unchanged=True, experimental_success_claim=False), indent=2) + "\n")
    print(json.dumps(dict(outputs=[str(path) for path in paths])))


if __name__ == "__main__":
    main()
