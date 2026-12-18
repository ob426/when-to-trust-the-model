"""End-to-end analysis: train, evaluate, calibrate, defer, explain, plot."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from . import plotting
from .data import load_data
from .deferral import (
    accuracy_of_deferred,
    confidence,
    predict_labels,
    risk_coverage_curve,
    team_accuracy_curve,
)
from .evaluation import out_of_fold_probabilities, score_probabilities, summarise
from .explain import permutation_importance_table
from .models import CALIBRATION_METHODS, base_models, with_calibration

DEFAULT_HUMAN_ACCURACIES = (0.85, 0.90, 0.95, 0.99)
DEFER_FRACTIONS = np.round(np.arange(0.0, 0.505, 0.01), 2)
REPORTED_DEFER_FRACTIONS = (0.05, 0.10, 0.20)
FIGURE_NAMES = {
    "reliability": "01_reliability_uncalibrated.png",
    "before_after": "02_calibration_before_after.png",
    "risk_coverage": "03_risk_coverage.png",
    "team": "04_team_accuracy.png",
    "importance": "05_permutation_importance.png",
}


def _high_confidence_check(y_true, y_prob, level: float = 0.95) -> dict[str, float]:
    """How often is the model right when it claims at least ``level`` confidence?"""
    conf = confidence(y_prob)
    mask = conf >= level
    if not mask.any():
        return {"share_of_cases": 0.0, "mean_stated_confidence": None, "realised_accuracy": None}
    correct = predict_labels(y_prob)[mask] == np.asarray(y_true)[mask]
    return {
        "share_of_cases": float(mask.mean()),
        "mean_stated_confidence": float(conf[mask].mean()),
        "realised_accuracy": float(correct.mean()),
    }


def run(
    figures_dir: Path,
    results_dir: Path,
    repeats: int = 5,
    n_splits: int = 5,
    human_accuracies=DEFAULT_HUMAN_ACCURACIES,
    n_bins: int = 10,
    fast: bool = False,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    t0 = time.time()
    figures_dir, results_dir = Path(figures_dir), Path(results_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    def log(msg):
        if verbose:
            print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    data = load_data()
    X, y = data.X, data.y
    models = base_models(random_state=seed, fast=fast)

    # 1. Repeated out-of-fold predictions for every model x calibration method.
    oof: dict[str, dict[str, list[np.ndarray]]] = {}
    scores: dict[str, dict[str, dict]] = {}
    for name, model in models.items():
        oof[name], scores[name] = {}, {}
        for method in CALIBRATION_METHODS:
            wrapped = with_calibration(model, method)
            probs = [out_of_fold_probabilities(wrapped, X, y, n_splits=n_splits, seed=seed + r)
                     for r in range(repeats)]
            oof[name][method] = probs
            per_repeat = [score_probabilities(y, p, n_bins=n_bins) for p in probs]
            for row, p in zip(per_repeat, probs):
                row["overconfidence"] = float(confidence(p).mean() - row["accuracy"])
            scores[name][method] = {
                "summary": summarise(per_repeat),
                "high_confidence_0.95": _high_confidence_check(y, probs[0]),
            }
            s = scores[name][method]["summary"]
            log(f"{name:20s} {method:12s} acc={s['accuracy']['mean']:.4f} "
                f"brier={s['brier']['mean']:.4f} ece={s['ece']['mean']:.4f}")

    # Best variant overall = lowest mean Brier score (a proper scoring rule).
    best_name, best_method = min(
        ((n, m) for n in models for m in CALIBRATION_METHODS),
        key=lambda nm: scores[nm[0]][nm[1]]["summary"]["brier"]["mean"],
    )
    best_label = f"{best_name} ({best_method})"
    log(f"Best variant by Brier score: {best_label}")

    # 2. Reliability figures (first repeat's out-of-fold predictions).
    plotting.plot_reliability_uncalibrated(
        y,
        {n: oof[n]["uncalibrated"][0] for n in models},
        {n: score_probabilities(y, oof[n]["uncalibrated"][0], n_bins)["ece"] for n in models},
        figures_dir / FIGURE_NAMES["reliability"], n_bins=n_bins,
    )
    plotting.plot_calibration_before_after(scores, figures_dir / FIGURE_NAMES["before_after"])

    # 3. Selective prediction: each model's best-calibrated variant.
    per_model_best = {
        n: min(CALIBRATION_METHODS, key=lambda m: scores[n][m]["summary"]["brier"]["mean"]) for n in models
    }
    rc_curves, selective = {}, {}
    for n, m in per_model_best.items():
        rc = risk_coverage_curve(y, oof[n][m][0])
        rc_curves[f"{n} ({m})"] = (rc.coverage, rc.accuracy)
        selective[f"{n} ({m})"] = {}
        for f in REPORTED_DEFER_FRACTIONS:
            accs_kept, accs_deferred = [], []
            for p in oof[n][m]:
                rc_r = risk_coverage_curve(y, p)
                k = int(round((1 - f) * len(y)))
                accs_kept.append(rc_r.accuracy[k - 1])
                accs_deferred.append(accuracy_of_deferred(y, p, f))
            selective[f"{n} ({m})"][f"defer_{int(f * 100)}pct"] = {
                "accuracy_on_kept_cases": float(np.mean(accs_kept)),
                "model_accuracy_on_deferred_cases": float(np.mean(accs_deferred)),
            }
    plotting.plot_risk_coverage(rc_curves, figures_dir / FIGURE_NAMES["risk_coverage"])

    # 4. Human-AI team simulation for the best variant, averaged over repeats.
    best_probs = oof[best_name][best_method]
    model_alone = float(np.mean([np.mean(predict_labels(p) == y) for p in best_probs]))
    team_curves = {
        h: np.mean([team_accuracy_curve(y, p, DEFER_FRACTIONS, h) for p in best_probs], axis=0)
        for h in human_accuracies
    }
    plotting.plot_team_accuracy(DEFER_FRACTIONS, team_curves, model_alone, best_label,
                                figures_dir / FIGURE_NAMES["team"])
    team_summary = {}
    for h, curve in team_curves.items():
        i_best = int(np.argmax(curve))
        team_summary[f"human_{h:.2f}"] = {
            "team_accuracy_at": {f"defer_{int(f * 100)}pct": float(curve[np.isclose(DEFER_FRACTIONS, f)][0])
                                 for f in REPORTED_DEFER_FRACTIONS},
            "best_defer_fraction": float(DEFER_FRACTIONS[i_best]),
            "best_team_accuracy": float(curve[i_best]),
            "human_workload_at_best_cases": int(round(DEFER_FRACTIONS[i_best] * len(y))),
        }

    # 5. Permutation importance for the best variant on a held-out split.
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    fitted = clone(with_calibration(models[best_name], best_method)).fit(X_tr, y_tr)
    holdout_scores = score_probabilities(y_te, fitted.predict_proba(X_te)[:, 1], n_bins=n_bins)
    imp_table, imp_raw = permutation_importance_table(fitted, X_te, y_te, n_repeats=30, seed=seed)
    plotting.plot_permutation_importance(imp_raw, list(imp_table["feature"]), best_label,
                                         figures_dir / FIGURE_NAMES["importance"])
    log("Figures written")

    results = {
        "config": {
            "dataset": "sklearn load_breast_cancer (569 cases, 30 features); positive class = malignant",
            "n_cases": int(len(y)),
            "n_malignant": int(y.sum()),
            "evaluation": f"{repeats} x repeated stratified {n_splits}-fold cross-validation, "
                          "out-of-fold probabilities; metrics are mean and sd across repeats",
            "calibration": "CalibratedClassifierCV with internal 5-fold CV, fitted on training folds only",
            "ece_bins": n_bins,
            "human_accuracies_assumed": list(human_accuracies),
            "human_model": "each deferred case answered correctly with fixed probability, "
                           "independent of case difficulty (an assumption, not data)",
            "seed": seed,
            "fast_mode": fast,
        },
        "models": scores,
        "best_variant": {"model": best_name, "calibration": best_method},
        "selective_prediction": selective,
        "team": {"model": best_label, "model_alone_accuracy": model_alone, "by_human_accuracy": team_summary},
        "permutation_importance": {
            "model": best_label,
            "holdout_test_size": int(len(y_te)),
            "holdout_scores": holdout_scores,
            "scoring": "neg_brier_score (importance = increase in Brier score)",
            "top_features": imp_table.head(10).to_dict(orient="records"),
        },
        "figures": [str(Path(figures_dir.name) / f) for f in FIGURE_NAMES.values()],
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(results_dir / "metrics.json", "w") as fh:
        json.dump(results, fh, indent=2, allow_nan=False)
    log(f"Wrote {results_dir / 'metrics.json'}")
    return results
