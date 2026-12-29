# Next steps: from notebooks to a resume project

**Goal:** predict which customers will make no purchase in the next 60 days, compare BG/NBD with tree models fairly, and turn the scores into a retention decision.

**Story to tell:** "I found a flawed churn score, validated the fix over time, and used it to decide who is worth contacting."
Do not depend on the hybrid model winning. In an early backtest, adding the BG/NBD score to logistic regression only moved ROC-AUC from 0.945 to 0.946.

## Order of work

| Phase | Outcome | Depends on |
|---|---|---|
| 0. Fix known bugs | Notebook results can be trusted | - |
| 1. Time-based benchmark | One fair comparison table | 0 |
| 2. Retention policy | Profit curve and targeting rule | 1 |
| 3. Survival analysis | A valid survival model in the same table | 1 |
| 4. Real dataset | Evidence beyond simulated data | 1, 2 |
| 5. Packaging | Repo a recruiter can understand and run | 1, 2 |

Minimum version worth putting on a resume: phases 0, 1, 2 and 5.

---

## Phase 0: Fix known bugs

### `model/bg_nbd.ipynb`
- [ ] **MBG/NBD threshold.** The cell ends with `>= 0.`, so every customer is predicted as churn (0% not-churn recall). Change it to `>= 0.5`. Expected result: about 47 false churns and 96% not-churn recall.
- [ ] **MBG/NBD plots.** The plots in the ablation section still use `bgf`. Pass `mbg`.
- [ ] **Separate columns.** Both models write to `prob_churn_60d`, so the second overwrites the first. Use `prob_churn_bg` and `prob_churn_mbg`.
- [ ] **Join labels by customer ID**, not by row position (`.values`). The order matches today, but this would break silently if it changed.
- [ ] Replace the long pasted explanations with short notes in your own words.

### `survival_analysis.ipynb`
- [ ] **Do not use its current results.** The duration and event columns are not valid:
  - `churn_time` and `censor_time` use all transactions, including those after 1 Nov, so future data leaks in.
  - Some durations are negative (for example -22 for C00010).
  - `T` is the minimum of two different clocks: days between first and last purchase, and days between last purchase and the cutoff.
  - Phase 3 replaces this setup.
- [ ] Fix the data path. The file is in the repo root but reads `../data/`.

### Repo
- [ ] Add `__pycache__/` to `.gitignore`.
- [ ] Make `README.md` match the real files. It lists `data_analysis/`, `outcome/` and `clv_modelling.ipynb`, which are not in the repo.

**Done when:** every notebook runs from top to bottom after a kernel restart.

---

## Phase 1: Time-based benchmark

`churn_prediction.ipynb` currently splits customers randomly at a single cutoff. That does not show whether a model works on a *later* period, which is how it would be used.

### Splits

| Split | Features use data up to | Label window ends | Used for |
|---|---|---|---|
| Train | 2025-07-04 | 2025-09-02 | Fitting models |
| Validation | 2025-09-02 | 2025-11-01 | Tuning and threshold |
| Test | 2025-11-01 | 2025-12-31 | Final report only |

After tuning, refit on train + validation with the parameters and threshold frozen, then score the test set once.

The 1 Nov results have already been viewed several times, so the test set is not fully untouched. Phase 4 provides a cleaner check.

### Features
- [ ] Write one function, `build_dataset(transactions, cutoff, window=60)`, and use it for every split.
- [ ] Filter to `transaction_date <= cutoff` before calculating anything.
- [ ] Keep the current recency, frequency and monetary windows.
- [ ] Add `days_silent`, purchase rate, and `days_silent × purchase rate` (silence relative to the customer's own pace).
- [ ] Add BG/NBD features: `p_alive`, `expected_purchases_60d`, `prob_churn_60d`.
- [ ] Fit BG/NBD separately for each cutoff, using only that cutoff's history.
- [ ] Never use `true_lifetime_days` as a feature. It is the simulator's answer.

BG/NBD score:

```python
p_buy = 1 - ((alpha + T) / (alpha + T + 60)) ** (r + x)
prob_churn_60d = 1 - p_alive * p_buy
```

### Models to compare

| Model | Question it answers |
|---|---|
| Rule: silent for 21+ days | Is a model needed at all? |
| BG/NBD | How far does a purchase model get without labels? |
| MBG/NBD | Does allowing dropout after the first purchase help? |
| Logistic regression | How good is a simple supervised model? |
| Tree model | Do non-linear patterns help? |
| Tree model + BG/NBD features | Do the two approaches complement each other? |

### Changes to `model/tree_benchmark.py`
- [ ] Tune on the validation period instead of shuffled `StratifiedKFold`.
- [ ] Take a feature list as input, so each tree runs with and without BG/NBD features.
- [ ] Return test probabilities, so every model goes through the same evaluation code.
- [ ] Choose each threshold on validation. Do not rely on `.predict()`, which always uses 0.5.

### Metrics
- [ ] ROC-AUC and PR-AUC for ranking.
- [ ] Brier score and a calibration plot for probability quality.
- [ ] Recall for both classes, plus the confusion matrix.
- [ ] 95% bootstrap confidence intervals, including for the *difference* between trees with and without BG/NBD features.
- [ ] Errors by segment: one-time buyers, new customers, frequent buyers.

### Reference numbers
Fitted at 2 Sep, tested on 1 Nov. Use these as a sanity check, not as final results.

| Model | False churn | Not-churn recall | Churn recall | ROC-AUC |
|---|---|---|---|---|
| Rule: silent 21+ days | 143 | 87% | 88% | - |
| BG/NBD (threshold 0.5) | 38 | 97% | 76% | 0.942 |
| MBG/NBD (threshold 0.5) | 46 | 96% | 79% | 0.943 |
| Logistic regression (threshold 0.5) | 99 | 91% | 85% | 0.945 |
| Gradient boosting, untuned (threshold 0.5) | 114 | 90% | 86% | 0.945 |

**Done when:** one command produces the full comparison table, and you can say whether BG/NBD features help beyond random variation. "They do not" is a valid finding.

---

## Phase 2: Retention policy

A churn score alone does not say who to contact. Rank customers by expected profit:

```text
expected profit = P(churn) × save rate × value if retained − offer cost
```

- [ ] **Estimate value if retained.** Start with `expected_purchases_60d / p_alive × average order value`. Dividing by `p_alive` matters: expected purchases already include the chance of dropout, so using them directly would count churn risk twice.
- [ ] **State the assumptions.** Save rate and offer cost are not in the data. Start with example values such as 10% and $5, label them as assumptions, and test a range.
- [ ] **Compare policies on the test period:** contact nobody, everybody, the 21-day rule, highest churn score, highest expected profit.
- [ ] **Plot profit against the percentage of customers contacted.**
- [ ] **Show a sensitivity table** of save rate against offer cost.
- [ ] **State the limitation:** a churn model finds who may leave, not who would respond to an offer. That needs an A/B test or uplift model. Include a short A/B test design.

**Done when:** you can complete this sentence: "Under these assumptions, contact the top __% of customers, for an estimated gain of __ over the simple rule."

---

## Phase 3: Survival analysis

There is no cancellation date, so exact churn times are not observed. Model **time to next purchase** instead:

- **Start:** the cutoff date
- **Event:** first purchase after the cutoff
- **Censored:** no purchase by the end of the data
- **Features:** the same pre-cutoff features as Phase 1

The survival curve at day 60 is P(no purchase in 60 days), so it is directly comparable with the other models.

- [ ] Fit Cox and one parametric model, such as Weibull AFT.
- [ ] Check the proportional hazards assumption.
- [ ] Report concordance, plus the Phase 1 metrics at day 60.
- [ ] Note that customers who have left never purchase again, so the curve should level off above zero. Standard Cox and Weibull models do not represent this group explicitly.

**Done when:** a survival model appears in the Phase 1 table with the same splits and label.

---

## Phase 4: Real dataset

The `true_lifetime_days` column suggests the current data is simulated. Say so openly in the README.

- [ ] Run the same pipeline on UCI Online Retail II.
- [ ] Handle missing customer IDs, cancelled invoices and returns, and duplicate rows. Document each decision.
- [ ] Choose the churn window from the data by looking at gaps between purchases. 60 days may not suit this business.
- [ ] Set the cutoffs before looking at any results, and score the test period once.
- [ ] Compare the two datasets: does the model ranking hold?

**Done when:** the README shows results for both datasets, including anything that got worse.

---

## Phase 5: Packaging

### Suggested structure

```text
├── data/
├── notebooks/            # exploration and explanation only
├── src/
│   ├── data.py           # loading, cutoffs, labels
│   ├── features.py       # RFM and BG/NBD features
│   ├── models.py         # model definitions and tuning
│   ├── evaluate.py       # metrics, calibration, bootstrap
│   └── policy.py         # expected profit and targeting
├── tests/
├── reports/figures/
├── app.py                # Streamlit demo
├── run_benchmark.py
└── README.md
```

### Tests
- [ ] Changing transactions after the cutoff does not change any feature.
- [ ] Labels are correct on the boundary days (day 0, 60 and 61).
- [ ] The BG/NBD no-purchase formula matches a simulation.
- [ ] All probabilities are between 0 and 1.

### README
- [ ] Open with the problem, main result and one chart.
- [ ] Follow with the method, benchmark table, policy result, limitations and how to run it.
- [ ] Include the churn-score bug as a short case study. It shows your reasoning better than a leaderboard does.

### Demo
- [ ] Build a small Streamlit app: choose a customer, then see churn risk, value, suggested action and the main reasons.
- [ ] Add sliders for save rate and offer cost.

Leave out deep learning, Docker and cloud deployment until everything above is finished.

**Done when:** someone else can clone the repo, follow the README and reproduce the main table.

---

## Resume bullets

**Supported by current results:**

> Diagnosed a flawed BG/NBD churn score and derived the correct 60-day no-purchase probability, cutting false churn flags from 972 to 41 of 1,143 active customers (ROC-AUC 0.64 to 0.94 in an out-of-time backtest, simulated data).

**Complete after phases 1 and 2:**

> Benchmarked BG/NBD, logistic regression and gradient boosting across time-based splits, and designed a value-based targeting policy that improved simulated campaign profit by X% over a recency rule.

**Complete after phase 4:**

> Validated the pipeline on a public retail dataset of X customers, reaching a PR-AUC of X against X for a recency rule.

Only fill in numbers that `run_benchmark.py` can reproduce.

## Interview questions to prepare

1. Why was `conditional_probability_alive(T + 60)` the wrong score? *(It assumes 60 more days of silence instead of forecasting them.)*
2. What did the fix cost? *(Churn recall fell from 87% to 77%.)*
3. How do BG/NBD and MBG/NBD treat one-time buyers differently?
4. Why use a time-based split instead of a random one?
5. How did you choose the threshold, and what would change it?
6. Why did a complex model barely beat a simple one?
7. How would you prove that a retention campaign worked?

## Start here

1. Change `>= 0.` to `>= 0.5` in the MBG/NBD cell and rerun the notebook.
2. Write `build_dataset(transactions, cutoff, window=60)` and its "no future data" test.
3. Run the six Phase 1 models through it.
