"""Plot the recorded raw-source benchmark without choosing models or thresholds."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output filename stem")
    args = parser.parse_args()
    paths = [args.output.with_suffix(suffix) for suffix in [".png", ".svg", ".json"]]
    if any(path.exists() for path in paths):
        raise FileExistsError("Plot outputs already exist")
    metric_path, prediction_path = (args.evaluation / name for name in ["metrics.json", "predictions.json"])
    metrics, predictions = json.loads(metric_path.read_text()), json.loads(prediction_path.read_text())
    labels = np.array([row["observed_label"] for row in predictions])
    names = [("pooled_graph_plus_legacy", "Raw fixed primary", "#1463a0", "-"),
             ("pooled_graph_only", "Pooled graph only", "#168b81", "--"),
             ("composition_density_only", "Composition + density", "#767676", "-"),
             ("fixed_reference", "Frozen DFT reference", "#dc8b24", "-"),
             ("original_CLscore", "Original CLscore", "#af4850", "-")]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw={"width_ratios": [1.2, 1]})
    for key, name, color, style in names:
        scores = np.array([row["scores"][key] for row in predictions])
        x, y, _ = roc_curve(labels, scores)
        axes[0].plot(x, y, color=color, linestyle=style, linewidth=1.8,
                     label=name + f" ({metrics['metrics'][key]['source_ROC_AUC']:.4f})")
    axes[0].plot([0, 1], [0, 1], color="#c8c8c8", linewidth=.8, linestyle=":")
    axes[0].set(xlim=(-.02, 1.02), ylim=(-.02, 1.03), xlabel="U selection fraction", ylabel="P recall (scored only)",
                title=f"Source ROC on {metrics['coverage']['scored']} scored candidates")
    axes[0].legend(loc="lower right", fontsize=8, frameon=False, title="Model (source AUC)", title_fontsize=9)
    positions = np.arange(2)
    for offset, field, name, color in [(-.18, "reference_operation", "Frozen DFT reference", "#dc8b24"),
                                       (.18, "primary_operation", "Raw fixed primary", "#1463a0")]:
        values = [100 * metrics[field][key + "_domain_coverage_all_drawn"] for key in ["P", "U"]]
        bars = axes[1].bar(positions + offset, values, .34, color=color, label=name)
        axes[1].bar_label(bars, labels=[f"{value:.1f}%" for value in values], padding=4, fontsize=9)
    axes[1].axhline(80, linestyle="--", linewidth=1, color="#7c8388")
    axes[1].text(1.48, 81.5, "80% gate", ha="right", fontsize=8, color="#626a70")
    axes[1].set(xticks=positions, xticklabels=["Reported P", "Hypothetical U"], ylim=(0, 112),
                ylabel="Domain coverage (% of all drawn)", title="Applicability and abstentions")
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, fontsize=8, frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("V4 reserved P/U source study", fontsize=14, fontweight="bold", y=.98)
    coverage = metrics["coverage"]
    footer = (f"P/U are source labels; U is not experimental failure. ROC: {coverage['scored']}/{coverage['drawn']} scored; "
              f"coverage uses all {coverage['P_drawn']} P and {coverage['U_drawn']} U.\n"
              "Frozen models and cutoffs; source/generator differences may explain separation. Runtime qualification remains pending.")
    fig.text(.5, .025, footer, ha="center", va="bottom", fontsize=8, color="#515b63")
    fig.tight_layout(rect=(0, .12, 1, .93), w_pad=3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths[0], dpi=250)
    fig.savefig(paths[1])
    paths[1].write_text("\n".join(line.rstrip() for line in paths[1].read_text().splitlines()) + "\n")
    plt.close(fig)
    provenance = {"scope": __doc__, "metric_sha256": hashlib.sha256(metric_path.read_bytes()).hexdigest(),
                  "predictions_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
                  "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "data_unchanged": True, "experimental_success_claim": False}
    paths[2].write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"outputs": [str(path) for path in paths], "scope": "Recorded source-task results only"}))


if __name__ == "__main__":
    main()
