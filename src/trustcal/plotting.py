"""Figure helpers. All figures use a colour-blind-friendly (Okabe-Ito) palette."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .calibration import reliability_bins  # noqa: E402

PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#000000"]
METHOD_STYLE = {
    "uncalibrated": dict(color="#7F7F7F", marker="o", linestyle="-"),
    "sigmoid": dict(color="#0072B2", marker="s", linestyle="-"),
    "isotonic": dict(color="#E69F00", marker="^", linestyle="-"),
}

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
    }
)


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _reliability_line(ax, y_true, y_prob, n_bins, label, **style):
    bins = reliability_bins(y_true, y_prob, n_bins=n_bins)
    m = bins.counts > 0
    marker = style.pop("marker", "o")
    colour = style.pop("color")
    ax.plot(bins.mean_predicted[m], bins.observed_frequency[m], color=colour, linewidth=1.2, alpha=0.7, **style)
    # Marker area grows with the number of cases in the bin, so sparse,
    # noisy bins are visibly less important than well-populated ones.
    ax.scatter(bins.mean_predicted[m], bins.observed_frequency[m], s=6 + 8 * np.sqrt(bins.counts[m]),
               color=colour, marker=marker, edgecolor="white", linewidth=0.6, zorder=3, label=label)


def plot_reliability_uncalibrated(y_true, probs: dict[str, np.ndarray], eces: dict[str, float],
                                  path: Path, n_bins: int = 10) -> None:
    fig, (ax, axh) = plt.subplots(
        2, 1, figsize=(6.4, 6.6), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]}
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1, label="Perfect calibration")
    for colour, (name, p) in zip(PALETTE, probs.items()):
        _reliability_line(ax, y_true, p, n_bins, f"{name} (ECE {eces[name]:.3f})",
                          color=colour, marker="o", linestyle="-")
        axh.hist(p, bins=np.linspace(0, 1, n_bins + 1), histtype="step", color=colour, linewidth=1.6)
    ax.set_ylabel("Observed fraction malignant")
    ax.set_title("Reliability of uncalibrated models (out-of-fold predictions)\nmarker area grows with cases per bin",
                 fontsize=10.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8.5, markerscale=0.6)
    axh.set_yscale("log")
    axh.set_xlabel("Predicted probability of malignancy")
    axh.set_ylabel("Cases (log)")
    _save(fig, path)


def plot_calibration_before_after(summary: dict[str, dict[str, dict]], path: Path) -> None:
    """Grouped bars of ECE and Brier score (mean +/- sd across CV repeats) per model and method."""
    names = list(summary)
    methods = list(next(iter(summary.values())))
    x = np.arange(len(names))
    width = 0.8 / len(methods)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, metric, label in zip(axes, ("ece", "brier"), ("Expected calibration error", "Brier score")):
        for i, method in enumerate(methods):
            means = [summary[n][method]["summary"][metric]["mean"] for n in names]
            sds = [summary[n][method]["summary"][metric]["std"] for n in names]
            style = METHOD_STYLE[method]
            ax.bar(x + (i - (len(methods) - 1) / 2) * width, means, width, yerr=sds, capsize=2.5,
                   color=style["color"], label=method, error_kw=dict(linewidth=0.8))
        ax.set_xticks(x, [n.replace(" ", "\n", 1) for n in names])
        ax.set_ylabel(f"{label} (lower is better)")
        ax.set_title(label)
        ax.grid(axis="x", visible=False)
    axes[0].legend(title="Calibration", fontsize=8.5, title_fontsize=8.5)
    fig.suptitle("Before and after post-hoc calibration (mean and sd over repeated cross-validation)",
                 fontsize=11.5)
    _save(fig, path)


def plot_risk_coverage(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for colour, (name, (cov, acc)) in zip(PALETTE, curves.items()):
        ax.plot(cov, acc, color=colour, linewidth=1.8, label=name)
    ax.set_xlabel("Coverage (fraction of cases the model decides)")
    ax.set_ylabel("Model accuracy on covered cases")
    ax.set_title("Coverage-accuracy trade-off: abstaining on low-confidence cases")
    ax.set_xlim(0.0, 1.0)
    lower = min(acc[int(0.5 * len(acc)):].min() for _, acc in curves.values())
    ax.set_ylim(max(0.0, lower - 0.02), 1.005)
    ax.axvline(0.9, color="grey", linewidth=0.8, linestyle=":")
    ax.text(0.895, ax.get_ylim()[0] + 0.004, "defer 10%", ha="right", va="bottom", fontsize=8, color="grey")
    ax.legend(loc="lower left", fontsize=8.5)
    _save(fig, path)


def plot_team_accuracy(defer_fractions, team_curves: dict[float, np.ndarray], model_alone: float,
                       model_name: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    x = np.asarray(defer_fractions) * 100
    for colour, (h, curve) in zip(PALETTE, sorted(team_curves.items())):
        ax.plot(x, curve, color=colour, linewidth=1.8, label=f"Assumed human accuracy {h:.0%}")
    ax.axhline(model_alone, color="black", linestyle="--", linewidth=1, label=f"Model alone ({model_alone:.1%})")
    ax.set_xlabel("Cases deferred to the human reviewer (%)")
    ax.set_ylabel("Expected team accuracy")
    ax.set_title(f"Human-AI team accuracy vs deferral rate\n{model_name}; human performance is assumed, not measured",
                 fontsize=10.5)
    ax.set_xlim(0, x.max())
    ax.legend(loc="lower left", fontsize=8.5)
    _save(fig, path)


def plot_permutation_importance(raw_importances: np.ndarray, feature_names: list[str], model_name: str,
                                path: Path, top_k: int = 10) -> None:
    data = raw_importances[:top_k][::-1]
    labels = list(feature_names[:top_k])[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.boxplot(data.T, orientation="horizontal", tick_labels=labels, widths=0.6,
               medianprops=dict(color="#D55E00"), flierprops=dict(markersize=3))
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Increase in Brier score when the feature is shuffled")
    ax.set_title(f"Permutation importance on held-out test set (top {top_k})\n{model_name}", fontsize=10.5)
    _save(fig, path)
