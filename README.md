# When to trust the model

**Calibration, uncertainty and human-in-the-loop deferral for a medical classifier.**

A classifier that is 97% accurate is not much use to the person working with it unless they know *which* 3% to worry about. This project looks at that question on a small diagnostic dataset: are the models' confidence scores honest, can they be made more honest, and what happens to overall accuracy if the model hands its least certain cases to a human?

![Before and after calibration](figures/02_calibration_before_after.png)

## Overview

- I train four classifiers (logistic regression, random forest, gradient boosting and Gaussian naive Bayes) on the Wisconsin Diagnostic Breast Cancer dataset bundled with scikit-learn.
- I compare them on **accuracy and calibration**: Brier score, log loss, reliability diagrams and expected calibration error (ECE), which I implement and unit-test myself.
- I apply **post-hoc calibration** (Platt/sigmoid scaling and isotonic regression) and measure the before and after.
- I treat the model as one member of a **human-AI team**: it abstains on low-confidence cases and defers them to a simulated reviewer, and I show how team accuracy changes with the share of cases deferred.
- I use **permutation importance** to see which features the best model relies on.
- I finish with **design implications** for showing confidence scores to people.

## Motivation

I came to machine learning from psychology, and the part of AI I care most about is the moment a person decides whether to act on a model's output. People calibrate their trust from the signals they are given. If a system says "99% confident" and is right 95% of the time, users who take it at its word will over-rely on it; if it hedges on cases it almost always gets right, they learn to ignore it. Either way the confidence score stops being useful information.

Accuracy alone hides all of this, so I wanted a project where confidence is the main object of study rather than an afterthought.

## Approach

**Data.** 569 fine-needle aspirate samples with 30 numeric features. I recode the labels so that the positive class is *malignant* (212 cases), which makes the calibrated quantity "probability of malignancy".

**Evaluation.** With only 569 cases a single train/test split gives noisy calibration estimates, so I use **5 × repeated stratified 5-fold cross-validation**. Every case gets an out-of-fold probability in each repeat; I compute each metric on the full set of 569 out-of-fold predictions and report the mean and standard deviation across the five repeats.

**Calibration.** Each model is wrapped in `CalibratedClassifierCV` (sigmoid or isotonic, internal 5-fold CV). The calibrator is fitted inside each outer training fold only, so the cases being scored are never used to fit either the model or its calibrator.

**ECE.** I bin predicted probabilities into 10 equal-width bins and take the case-weighted average of |mean predicted probability − observed malignant rate|. The implementation is in [`src/trustcal/calibration.py`](src/trustcal/calibration.py) and is tested against hand-worked examples and against scikit-learn's `calibration_curve`.

**Deferral.** Confidence is max(p, 1 − p). For a deferral rate *r*, the model keeps the most confident (1 − *r*) of cases and passes the rest to a reviewer. Calibrators such as isotonic regression produce tied scores, so I average over ties rather than letting row order decide which cases are deferred.

**The simulated human.** The reviewer is not real. I *assume* they answer each deferred case correctly with a fixed probability (85%, 90%, 95% or 99%), independently of how hard the case is. I report the analytic expected team accuracy, and a test checks it against a Monte Carlo simulation. These numbers describe what would happen *if* the assumption held; they are not evidence about clinicians.

**Explainability.** For the model with the lowest Brier score I fit on a stratified 75/25 split and compute permutation importance on the 143 held-out cases (30 shuffles per feature), scored by the increase in Brier score.

## Results

All numbers below come from `results/metrics.json`, produced by `scripts/run_analysis.py` (seed 42). Values are mean ± standard deviation over five repeats of 5-fold cross-validation unless stated otherwise.

### 1. Accuracy is not the whole story

| Model (uncalibrated) | Accuracy | ROC AUC | Brier ↓ | Log loss ↓ | ECE ↓ |
|---|---|---|---|---|---|
| Logistic regression | 97.5% ± 0.3 | 0.995 | 0.0204 ± 0.0014 | 0.078 | 0.017 ± 0.003 |
| Random forest | 95.9% ± 0.4 | 0.990 | 0.0317 ± 0.0012 | 0.129 | 0.032 ± 0.004 |
| Gradient boosting | 95.9% ± 0.6 | 0.991 | 0.0306 ± 0.0026 | 0.116 | 0.024 ± 0.003 |
| Naive Bayes | 93.9% ± 0.2 | 0.986 | 0.0565 ± 0.0018 | 0.622 | 0.057 ± 0.002 |

All four models rank cases well (ROC AUC ≥ 0.986), but their probabilities behave very differently. Naive Bayes is the clearest example of over-confidence: on 96.7% of cases it claims at least 95% confidence, with an average stated confidence of 99.96%, yet it is right on only 95.3% of those cases (first CV repeat). Its log loss is eight times that of logistic regression, which is what happens when a model is confidently wrong.

![Reliability of the uncalibrated models](figures/01_reliability_uncalibrated.png)

Most predictions sit near 0 or 1 because this dataset is quite separable, so the middle bins of the reliability diagram contain only a handful of cases each. That is why I scale the markers by bin size and rely on the aggregate metrics rather than on individual bins.

### 2. Calibration helps, but not uniformly

| Model | ECE: none | ECE: sigmoid | ECE: isotonic | Brier: none | Brier: sigmoid | Brier: isotonic |
|---|---|---|---|---|---|---|
| Logistic regression | 0.017 | 0.055 | **0.014** | 0.0204 | 0.0270 | **0.0201** |
| Random forest | 0.032 | 0.034 | **0.017** | 0.0317 | **0.0298** | 0.0300 |
| Gradient boosting | 0.024 | 0.037 | **0.015** | 0.0306 | **0.0294** | 0.0297 |
| Naive Bayes | 0.057 | 0.031 | **0.023** | 0.0565 | 0.0548 | **0.0442** |

Mean over repeats; the standard deviations are in the figure at the top of this page and in `metrics.json`.

What I took from this:

- **Isotonic regression gave the lowest ECE for every model**, and cut naive Bayes's ECE by about 60% (0.057 → 0.023) and its Brier score by 22%.
- **Sigmoid scaling is not a free improvement.** It made logistic regression, which was already well calibrated, noticeably *under*-confident (mean confidence 4.9 points below accuracy, against 0.9 points before). On naive Bayes it squashed every probability into a narrow band, so no case reached 95% confidence, and pooled ROC AUC fell from 0.986 to 0.949.
- **Calibration does not buy accuracy.** Accuracy is essentially unchanged by either method.
- The best variant by Brier score was **logistic regression with isotonic calibration** (0.0201), but its margin over plain logistic regression (0.0204) is well within one standard deviation. In practice, logistic regression was already close to calibrated on this data. Isotonic calibration also raised its log loss (0.078 → 0.137), because a step-function calibrator occasionally outputs probabilities of exactly 0 or 1.

### 3. Abstaining on low-confidence cases

![Coverage-accuracy curves](figures/03_risk_coverage.png)

Each model's best-calibrated variant, accuracy averaged over repeats:

| Model | Accuracy on kept cases (defer 5% / 10% / 20%) | Model accuracy on the deferred cases (5% / 10% / 20%) |
|---|---|---|
| Logistic regression (isotonic) | 98.8% / 99.1% / 99.7% | 71.0% / 83.2% / 88.6% |
| Random forest (sigmoid) | 98.0% / 98.9% / 99.3% | 55.0% / 68.1% / 81.9% |
| Gradient boosting (sigmoid) | 97.8% / 99.2% / 99.3% | 60.0% / 66.3% / 82.3% |
| Naive Bayes (isotonic) | 96.2% / 97.6% / 98.5% | 45.7% / 58.2% / 74.2% |

Confidence is doing useful work: the errors are concentrated in the cases the models are least sure about. For logistic regression, the least confident 5% of cases are answered correctly only 71% of the time, compared with 97.5% overall.

### 4. Human-AI teaming (under stated assumptions)

![Team accuracy against deferral rate](figures/04_team_accuracy.png)

Logistic regression (isotonic) alone: **97.5%**. Expected team accuracy if deferred cases go to a reviewer with the *assumed* accuracy:

| Assumed reviewer accuracy | Defer 5% | Defer 10% | Defer 20% | Best deferral rate (team accuracy) | Team falls below model alone from |
|---|---|---|---|---|---|
| 85% | 98.2% | 97.7% | 96.7% | 3% (98.3%) | 13% deferred |
| 90% | 98.4% | 98.2% | 97.7% | 4% (98.5%) | 23% deferred |
| 95% | 98.7% | 98.7% | 98.7% | 15% (98.9%) | 48% deferred |
| 99% | 98.8% | 99.1% | 99.5% | 20% (99.5%) | not within 50% |

The useful pattern is the shape rather than the exact numbers. Deferring a small slice of the hardest cases helped under every assumption I tried, but deferring more only helps while the reviewer is more accurate than the model is *on the cases being deferred*. A reviewer assumed to be 85% accurate improves the team at 3% deferral and makes it worse than the model alone beyond about 13%. So the right deferral rate depends on how good the humans are, and that has to be measured rather than assumed.

### 5. What the model relies on

![Permutation importance](figures/05_permutation_importance.png)

On the 143-case held-out split, logistic regression (isotonic) reached 97.2% accuracy and a Brier score of 0.0225. Shuffling *worst texture* (+0.018 Brier), *worst symmetry* (+0.018) or *worst concavity* (+0.016) caused the largest damage, followed by concave points and concavity measures. Many features in this dataset are strongly correlated (radius, perimeter and area especially), so permutation importance splits credit between them and understates each one individually. The ranking describes this model's behaviour, not the biology.

## Design implications

**Over-trust.** An uncalibrated model can look authoritative while being wrong. Naive Bayes reported near-certainty on almost every case and was wrong on about one in twenty of them. If a user interface shows that "99.96%" to a clinician, it invites exactly the automation bias it should guard against. Showing a raw score that has not been checked for calibration is a design decision, not a neutral one.

**Under-trust.** Miscalibration in the other direction also has a cost. After sigmoid scaling, logistic regression hedged on cases it almost always got right. Users who see a system hedge constantly tend to stop reading its scores, and then they lose the signal on the cases where the hedge is real.

**Why calibration matters for showing scores.** If a score is calibrated, "80%" means roughly 8 in 10, and a user can reason with it, combine it with their own judgement and explain it to someone else. That only holds if calibration is measured on data like the deployment data, and if it is re-checked when the data shifts.

**Deferral is a team design problem.** The coverage–accuracy curve shows that confidence can route hard cases to people. The team analysis shows that whether this helps depends on the human's accuracy on those specific hard cases, and on how much reviewer time is available. A deferral threshold should be set with the people who will receive the deferred cases, and with evidence about how well they do on them.

**Explanations are not the same as justification.** Permutation importance tells us what the model is sensitive to. It does not tell a user whether a particular prediction is right, and with correlated features it can be misleading. I would pair it with calibrated confidence rather than offer it instead.

## Limitations

- **Small, clean, well-separated dataset.** 569 cases from one source. Real clinical data is messier, and calibration often degrades under distribution shift, which I do not test.
- **The human is simulated.** Reviewer accuracy is a fixed assumption, independent of case difficulty. Real reviewers are probably less accurate on exactly the cases a model finds hard, so the team results are likely optimistic. I also ignore anchoring: in practice a reviewer who sees the model's suggestion is influenced by it.
- **In-sample choice of the best deferral rate.** The "best deferral rate" column is picked on the same predictions it is evaluated on, so it is optimistic. A deployment would choose the threshold on a separate validation set.
- **ECE depends on binning.** With few cases in the middle bins, ECE and especially maximum calibration error are noisy. I use 10 equal-width bins and report variation across repeats, but the numbers are not precise.
- **Symmetric costs.** I treat a missed malignancy and a false alarm as equally bad, which is not how a clinician would weigh them.
- **No hyperparameter tuning.** I used sensible defaults so the comparison is about calibration rather than tuning effort.

## Next steps

- Run a small online study in which participants see calibrated or uncalibrated scores and decide whether to accept the model's suggestion, measuring reliance and agreement directly rather than simulating them.
- Model a reviewer whose accuracy falls with case difficulty, and one who anchors on the model's suggestion.
- Use cost-sensitive deferral that weighs false negatives more heavily than false positives.
- Test calibration under distribution shift, for example by training on one subgroup of cases and testing on another.
- Add conformal prediction sets as an alternative way to express uncertainty.

## How to run

Requires Python 3.10+ (developed on 3.14). No downloads are needed; the dataset ships with scikit-learn.

```bash
pip install -r requirements.txt

# Full analysis: writes results/metrics.json and figures/*.png (about 2.5 minutes)
python scripts/run_analysis.py

# Try different reviewer assumptions or more CV repeats
python scripts/run_analysis.py --human-accuracy 0.8 0.9 0.95 --repeats 10

# Tests
python -m pytest
```

## Project structure

```
when-to-trust-the-model/
├── README.md
├── LICENSE
├── pyproject.toml              # project metadata and pytest config
├── requirements.txt
├── scripts/
│   └── run_analysis.py         # command-line entry point
├── src/trustcal/
│   ├── data.py                 # dataset loading (positive class = malignant)
│   ├── models.py               # the four models and calibration wrappers
│   ├── calibration.py          # reliability bins, ECE, MCE (implemented from scratch)
│   ├── evaluation.py           # repeated out-of-fold predictions and scoring
│   ├── deferral.py             # selective prediction, risk-coverage, team simulation
│   ├── explain.py              # permutation importance
│   ├── plotting.py             # figures
│   └── pipeline.py             # end-to-end analysis
├── tests/
│   ├── test_calibration.py     # ECE on hand-worked toy inputs, sklearn cross-check
│   ├── test_deferral.py        # deferral logic, ties, Monte Carlo check
│   └── test_pipeline.py        # data checks and an end-to-end smoke test
├── results/
│   └── metrics.json
└── figures/
    ├── 01_reliability_uncalibrated.png
    ├── 02_calibration_before_after.png
    ├── 03_risk_coverage.png
    ├── 04_team_accuracy.png
    └── 05_permutation_importance.png
```

## Licence

MIT. See [LICENSE](LICENSE).
