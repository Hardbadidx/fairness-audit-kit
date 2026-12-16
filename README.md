# Fairness Audit Kit

Audits a tabular classifier (here, a loan-approval model) for group bias: it checks whether applicants with the same score repay at the same rate and get the same decision in every group, reports selection rates and the true-positive-rate gap, and writes a model card.

[![CI](https://github.com/Hardbadidx/fairness-audit-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/Hardbadidx/fairness-audit-kit/actions/workflows/ci.yml)

**Live demo (runs in your browser, nothing is uploaded):** https://hardbadidx.github.io/fairness-audit-kit/

![Fairness Audit Kit auditing a loan model with a planted bias against group B](docs/screenshot.png)

## The problem

Credit models decide who gets a loan, so bias in them is both a harm and a legal risk, and the people who build them need a way to check for it that does not raise false alarms.

- The EU AI Act lists AI systems used "to evaluate the creditworthiness of natural persons or establish their credit score" as **high-risk** (Annex III, point 5(b)), which brings data-governance, documentation and bias-examination duties (European Parliament & Council of the European Union, 2024).
- Algorithms do not remove discrimination on their own. In US mortgages, lenders charged Latinx and African-American borrowers 7.9 basis points more on purchase loans and 3.6 more on refinancing, about $765M a year; FinTech algorithms also discriminated, though 40% less than face-to-face lenders (Bartlett et al., 2019).
- Fairness measures conflict. Except when prediction is perfect or groups have equal base rates, no risk score can be calibrated within groups and also balanced across groups on errors (Kleinberg et al., 2017). So a single disparity number, such as the "four-fifths" selection-rate rule, will flag fair models too.

An audit therefore has to say *which* kind of unfairness it tests, show how often it catches real bias, and show how often it wrongly accuses a fair model. This kit does that on synthetic loan data where the truth is known.

## What it does

Given true outcomes, model scores, decisions and a group column, `fairaudit.audit()`:

1. **Measures every group**: base rate, selection rate, true- and false-positive rates, precision, AUC, expected calibration error and a calibration curve.
2. **Runs two treatment checks, which decide the verdict.**
   - *Same score, same repayment rate*: inside each of 10 score bins, compares (actual − predicted) repayment for group B against group A and averages the difference. A positive gap means the model under-scores group B.
   - *Same score, same decision*: estimates the score cut-off each group actually faces (the single threshold that best reproduces its decisions) and compares them.
   A check fails only if the gap is at least the tolerance (0.04 and 0.01, tuned on dev) **and** its 95% bootstrap interval (400 resamples, stratified by group) excludes zero. Both checks are two-sided, so bias against either group is caught, and the report names the disadvantaged group.
3. **Reports outcome disparities** (selection-rate ratio, TPR gap, FPR gap) with intervals and warnings, but explains in words that with calibrated scores these follow from different base rates and are a policy question, not proof of bias.
4. **Writes a model card** in Markdown (`fairaudit.model_card`, after Mitchell et al., 2019): verdict, intended use, metrics by group, checks, disparities and caveats. Examples: [`reports/model_card_biased.md`](reports/model_card_biased.md), [`reports/model_card_control.md`](reports/model_card_control.md).

**The showcase.** `data/generate.py` creates 8,000 past and 4,000 new synthetic loan applicants. A person's true chance of repaying depends only on finances (income, debt-to-income, credit history, prior defaults, loan size, years employed), never on group; group B has somewhat lower incomes on average, so it repays a little less often (65.3% vs 71.5%). In the past records, 532 of group B's repaid loans (25%) were written down as defaults. The **biased model** learns from those records without the group column but with postcode, which mostly reveals group. The **fair control** learns from true outcomes.

| Showcase (4,000 applicants, cut-off 0.60) | Biased model | Fair control |
|---|---|---|
| Same score, same repayment rate | **+0.088** (95% CI +0.061 to +0.114): **fail** | −0.001 (−0.026 to +0.025): pass |
| Same score, same decision | +0.000: pass | +0.000: pass |
| Selection rate A / B | 74.5% / 43.5% | 77.3% / 67.6% |
| Selection-rate ratio (four-fifths rule) | 0.584: below 0.8 | 0.875 |
| True-positive-rate gap (B − A) | −0.274 | −0.053 (warning) |
| **Verdict** | **Bias found, against group B** | **No unequal treatment found** |

The fair control still shows a TPR gap warning. That is the point of the kit: an outcome gap alone does not show unequal treatment.

## How to use it

Requires Python 3.10+ and numpy.

```bash
git clone https://github.com/Hardbadidx/fairness-audit-kit
cd fairness-audit-kit
pip install -r requirements.txt
python -m fairaudit data/loans_audit.csv --score score_biased --decision approved_biased --card card.md
# exit code 1 = bias found, 0 = none found; --json report.json writes the full report
```

Your own CSV needs a 0/1 outcome column, a score (probability) column, a 0/1 decision column and a group column; name them with `--label`, `--score`, `--decision`, `--group` and pick the group to check with `--protected`.

```python
from fairaudit import audit, model_card

report = audit(y_true, scores, decisions, group, protected="B")
print(report["verdict"], report["summary"])
open("model_card.md", "w").write(model_card(report, "My credit model"))
```

Experiments and tests:

```bash
python -m pytest -q                   # 31 tests, no API key, no downloads
python data/generate.py               # rebuild the showcase CSVs
python eval/run_dev.py                # the 72 dev scenarios
python eval/tune.py                   # tolerance sweep on dev
python eval/run_holdout.py --verify   # reproduce the recorded held-out run
python eval/diagnostics.py            # results by condition and every miss
python eval/build_site_data.py        # showcase reports, model cards and demo data
```

## How accurate is it?

**Method.** A *scenario* is a freshly generated population (6,000 training and 3,000 audit applicants by default), a model trained on it, and its decisions, with a known truth: biased or fair. The **dev set** has 72 scenarios: 36 fair controls (different group shares and finance gaps between groups) and 36 biased models (4 bias types × 3 strengths × 3 seeds, always against group B): biased historical labels with the group column, the same with postcode as a proxy, a score penalty for group B, and a higher cut-off for group B. I built the checks on dev and chose the tolerances there: three settings tied on detection minus false alarms, and I took the middle one (0.04 / 0.01). Then I **froze** the five files that decide a verdict (SHA-256 hashes in `eval/FROZEN.txt`, checked by a test) and only then wrote the **held-out set**: 120 scenarios that differ from dev in at least one way the audit was not tuned on. It was run **once**; the result is `eval/holdout_first_run.json`.

New in held-out: a different model family (a binned "scorecard"), two new bias mechanisms (group B's income under-recorded in the model input; a penalty only for group B applicants with under 5 years of credit history), bias planted **against group A**, small audit samples (800 applicants), a 15% minority group, and fair controls that are over- or under-confident for everyone, have 5% random decision overrides, were trained on 10% noisy labels, or have a much larger base-rate gap.

| Rule | Dev: biased models caught | Dev: fair models flagged | Held-out: biased caught (first and only run) | Held-out: fair flagged |
|---|---|---|---|---|
| **Treatment checks (this kit)** | 30/36 = 83.3% (95% CI 68.1–92.1%) | 2/36 = 5.6% (1.5–18.1%) | **46/60 = 76.7%** (64.6–85.6%) | **1/60 = 1.7%** (0.3–8.9%) |
| Four-fifths rule only | 30/36 = 83.3% | 12/36 = 33.3% | 39/60 = 65.0% | 26/60 = 43.3% |
| TPR gap only (≥ 0.05, CI excludes 0) | 33/36 = 91.7% | 24/36 = 66.7% | 51/60 = 85.0% | 41/60 = 68.3% |

Intervals are 95% Wilson intervals. When the kit flagged a held-out model it named the right disadvantaged group every time (46 of 46, including the 10 cases planted against group A).

**Held-out by condition (treatment checks)**

| Condition | Truth | Flagged |
|---|---|---|
| Scorecard model, biased labels (group column) | biased | 8/9 |
| Scorecard model, biased labels (postcode proxy) | biased | 4/6 |
| Income under-recorded for group B | biased | 8/9 |
| Penalty only for group B with short credit history | biased | **3/9** |
| Against group A: score penalty / higher cut-off | biased | 4/6 / 6/6 |
| Small audit sample (800): labels / score penalty / cut-off | biased | 3/3 / **1/3** / 3/3 |
| 15% minority: labels / score penalty | biased | 3/3 / 3/3 |
| Fair controls: scorecard model | fair | **1/9** |
| Fair controls: large base-rate gap, over- and under-confident, decision overrides, label noise, small sample, 15% and 60% group shares | fair | 0/51 |

**What the numbers say**

- **The kit almost never accuses a fair model** (1 of 60 held-out) while still catching 46 of 60 biased ones. The simpler rules catch similar or more bias only by flagging 43% (four-fifths) or 68% (TPR gap) of fair models, because a fairly treated group with a lower base rate also has a lower selection rate and TPR.
- **Held-out detection is lower than dev** (76.7% vs 83.3%) because held-out includes weaker and new kinds of bias. Strong biases were caught every time; the misses are concentrated in a few conditions below.

**Known misses (held-out)**

- **A penalty on a subgroup is diluted (6 of 9 missed).** When only group B applicants with short credit histories were penalised, the overall calibration gap stayed between +0.008 and +0.029; only the strongest penalty (1.0 in logit units) was caught. The audit checks one attribute at a time and does not search subgroups.
- **Three misses were just under the tolerance.** Their calibration gaps (+0.038, +0.036 and −0.0398) had intervals that excluded zero, but were smaller than 0.04. A tolerance of 0.03 would have caught them and, on dev, cost one more false alarm.
- **Small samples give wide intervals.** With 800 applicants, a 0.4 score penalty was caught once in three: the interval on the calibration gap was about ±0.06.
- **Weak biases:** label bias of 0.1 (scorecard), proxy label bias of 0.15, income under-recorded by 15%, and a 0.2 score penalty against group A were each missed in some seeds.
- **The one false alarm** was a fair scorecard model with a calibration gap of −0.061: coarse score bins fit the two groups' different income distributions unevenly, so the binned model really was miscalibrated by group. Whether to call that "bias" is a judgement; the planted truth said fair.

## Limitations

- **Synthetic data, written by the same author as the audit.** The held-out set changes models, mechanisms and sample sizes, but real data has messier groups, missing values and feedback loops.
- **The audit needs true outcomes.** In lending you only observe repayment for approved applicants; if the audit labels were themselves recorded unfairly, the audit would inherit that bias (the showcase deliberately keeps true outcomes for the audit set).
- **Two groups, one attribute.** No intersectional subgroups, which is exactly where the partial-penalty misses came from.
- **"Treatment" fairness is one definition.** The verdict tests calibration within groups and equal cut-offs. Teams that need demographic parity or equal opportunity as a goal should read the disparity section, which the kit always reports, as the deciding part.
- **Not a legal compliance tool.** It does not implement any specific law's test.

## Project layout

```text
fairness-audit-kit/
├── fairaudit/
│   ├── data.py          # synthetic applicants; true repayment ignores group     (frozen)
│   ├── models.py        # logistic regression and binned scorecard, numpy only   (frozen)
│   ├── metrics.py       # group table, calibration gap, effective cut-off, AUC  (frozen)
│   ├── audit.py         # bootstrap intervals, the two checks, verdict, summary  (frozen)
│   ├── scenarios.py     # plants each bias type with a known truth               (frozen)
│   ├── model_card.py    # Markdown model card
│   └── __main__.py      # command line
├── data/
│   ├── generate.py      # builds the showcase CSVs
│   └── loans_train.csv, loans_audit.csv
├── eval/
│   ├── dev_scenarios.py, holdout_scenarios.py   # held-out written after the freeze
│   ├── run_dev.py, tune.py, freeze.py, run_holdout.py, diagnostics.py, build_site_data.py, common.py
│   ├── FROZEN.txt
│   └── dev_results.json, tuning_grid.json, holdout_first_run.json, diagnostics.json
├── reports/             # showcase audit reports and the two model cards
├── docs/                # browser version (fairaudit.js), page data, screenshot
├── index.html           # live demo (GitHub Pages)
├── tests/               # 31 pytest tests, incl. Python/JavaScript parity and reproduction of recorded results
└── .github/workflows/ci.yml
```

## How this was built

I designed and directed this project and built it with Claude (Anthropic's AI assistant) as a coding partner. Every number above comes from the code and data in this repository and can be reproduced with the tests.

Kshitij Gund · [LinkedIn](https://www.linkedin.com/in/kshitijgund22)

## References

Bartlett, R., Morse, A., Stanton, R., & Wallace, N. (2019). *Consumer-lending discrimination in the FinTech era* (NBER Working Paper No. 25943). National Bureau of Economic Research. https://doi.org/10.3386/w25943

European Parliament & Council of the European Union. (2024). Regulation (EU) 2024/1689 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act). *Official Journal of the European Union*, L, 2024/1689. http://data.europa.eu/eli/reg/2024/1689/oj

Kleinberg, J., Mullainathan, S., & Raghavan, M. (2017). Inherent trade-offs in the fair determination of risk scores. In C. H. Papadimitriou (Ed.), *8th Innovations in Theoretical Computer Science Conference (ITCS 2017)* (Vol. 67, pp. 43:1–43:23). Schloss Dagstuhl–Leibniz-Zentrum für Informatik. https://doi.org/10.4230/LIPIcs.ITCS.2017.43

Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., & Gebru, T. (2019). Model cards for model reporting. In *Proceedings of the Conference on Fairness, Accountability, and Transparency* (pp. 220–229). ACM. https://doi.org/10.1145/3287560.3287598
