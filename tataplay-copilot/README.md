# Overview

**Tata Play Subscriber Retention & Support Copilot**

This capstone turns synthetic subscriber, recharge and support exports into a retention worklist and a support copilot. It cleans the exports and checks revenue in SQLite, predicts April 2026 churn from data available through March 31, estimates next-cycle spend, ranks revenue at risk, and generates policy-backed briefs. The support workflow classifies tickets, validates extracted fields and answers questions against five local policy documents.

All subscribers, prices, policies and examples are fictional. Amounts are in Indian rupees (INR).

| Part | Entry point | Main artifacts |
| --- | --- | --- |
| A | `foundation.py` and `sql/queries.sql` | Three clean CSVs in `data/clean/` and `data/tataplay.db` |
| B | `churn.py` and `features.py` | `outputs/churn_model.joblib` and `outputs/test_scores.csv` |
| C | `segments_spend.py` | `outputs/segments.csv`, `outputs/retention_priority.csv`, segmentation bundle and three spend models |
| D | `llm_demo.py`, `tickets.py`, `policy_rag.py` and `copilot.py` | Classification and RAG CSVs, ticket extraction and retention brief JSONL files |

# Reproduce

Run from the repository root with Python 3.12 and SQLite 3.25 or newer. The packaged run used Python 3.12.14 and SQLite 3.53.1 on Linux x86-64. Key dependency versions are pandas 3.1.1, NumPy 2.4.6, scikit-learn 1.9.1, joblib 1.6.0, Pydantic 2.14.4, LangChain Core 1.8.4, ChromaDB 1.5.9, Sentence Transformers 6.3.0 and PyTorch 2.9.1 (CPU). `requirements.txt` records the environment from `pip freeze`, with platform markers for the CPU wheel.

The first retrieval run downloads and caches the public `all-MiniLM-L6-v2` embedding model (about 90 MB). Installing PyTorch also takes a larger download. Subsequent retrieval runs can use the cached model with `HF_HUB_OFFLINE=1`. All chat calls in the reproduction use the supplied offline mock and require no account or key. Run these numbered steps in a POSIX shell.

1. Create a virtual environment.

   ```sh
   python -m venv .venv
   ```

2. Activate it and install the pinned dependencies.

   ```sh
   . .venv/bin/activate
   python -m pip install -r requirements.txt
   python -m pip check
   ```

3. Select the mock and limit numerical library threads for a predictable CPU workload.

   ```sh
   export LLM_MODE=mock OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
   export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=90
   ```

4. Generate the inputs, then audit, clean, store and query them.

   ```sh
   python generate_data.py
   python foundation.py
   ```

5. Train and persist the churn, segmentation and spend models.

   ```sh
   python churn.py
   python segments_spend.py
   ```

6. Run the chat demonstrations, ticket pipelines, retrieval evaluation and retention copilot.

   ```sh
   python llm_demo.py
   python tickets.py
   python policy_rag.py
   python copilot.py
   ```

7. Run the integration and client tests.

   ```sh
   python -m unittest discover -s tests -v
   ```

The scripts print the measured results to stdout as JSON, except the supplied generator. Re-running a stage overwrites the outputs it owns. `python copilot.py --subscriber-id TP01015` prints one priority brief without rewriting the batch.

# Part A

## Raw audit

The unmodified generator ended with `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`. Both supplied scripts were verified byte for byte against the originals.

**Subscribers** had shape **2,415 × 17**, 15 exact duplicates, 2,400 distinct subscriber IDs, six ages outside 10–100, 22 distinct city spellings and six distinct auto-renew spellings.

| Column | Raw pandas dtype | Missing | Missing % |
| --- | --- | ---: | ---: |
| `subscriber_id` | str | 0 | 0.0000% |
| `city` | str | 0 | 0.0000% |
| `plan_id` | str | 0 | 0.0000% |
| `tenure_months` | int64 | 0 | 0.0000% |
| `age` | float64 | 99 | 4.0994% |
| `payment_mode` | str | 116 | 4.8033% |
| `auto_renew` | str | 0 | 0.0000% |
| `add_on_count` | int64 | 0 | 0.0000% |
| `monthly_recharge_inr` | int64 | 0 | 0.0000% |
| `hours_watched_per_week` | float64 | 0 | 0.0000% |
| `hd_hours_per_week` | float64 | 0 | 0.0000% |
| `sports_hours_per_week` | float64 | 0 | 0.0000% |
| `channels_watched` | int64 | 0 | 0.0000% |
| `support_calls_90d` | int64 | 0 | 0.0000% |
| `closure_request_logged` | str | 0 | 0.0000% |
| `next_cycle_recharge_inr` | float64 | 516 | 21.3665% |
| `churned` | int64 | 0 | 0.0000% |

**Recharges** had shape **13,055 × 6**, 60 exact duplicates, 12,995 distinct recharge IDs, 366 amounts stored as non-numeric text, six distinct raw status spellings and 10 rows with unknown subscriber IDs.

| Column | Raw pandas dtype | Missing | Missing % |
| --- | --- | ---: | ---: |
| `recharge_id` | str | 0 | 0.0000% |
| `subscriber_id` | str | 0 | 0.0000% |
| `recharge_date` | str | 0 | 0.0000% |
| `amount_inr` | str | 0 | 0.0000% |
| `status` | str | 0 | 0.0000% |
| `channel` | str | 0 | 0.0000% |

## Cleaning and reconciliation

| Table | Rule applied in order | Change |
| --- | --- | ---: |
| Subscribers | Drop exact duplicate rows | 15 removed |
| Subscribers | Trim city whitespace, ignore case, and map Bangalore to Bengaluru, Bombay to Mumbai, Madras to Chennai, Calcutta to Kolkata, New Delhi to Delhi and Hyd to Hyderabad | 892 city values changed |
| Subscribers | Standardise Y/Yes and N/No, ignoring case, to Yes and No | 695 auto-renew values changed |
| Subscribers | Set non-missing ages outside 10–100 to missing | 6 ages set to missing |
| Recharges | Drop exact duplicate rows | 60 removed |
| Recharges | Remove rows whose subscriber ID is absent from the clean subscriber table | 10 removed |
| Recharges | Lowercase status | 5,099 values changed |
| Recharges | Convert amounts to numbers and reconstruct non-numeric entries from the subscriber's monthly recharge | 364 rebuilt after deduplication and orphan removal |
| Recharges | Parse ISO recharge dates | 12,985 dates parsed |
| Plans | Copy the original CSV byte for byte | 6 rows copied |

The clean subscriber table has **2,400 rows**, with 104 missing ages, 114 missing payment modes, 1,355 auto-renew No and 1,045 Yes. **514 subscribers churned (21.42%)**. Part A leaves all missing source values missing so imputation in Part B can learn from the training data alone. Rebuilding malformed amounts uses the known price for that subscriber. The clean recharge table has **12,985 rows**, including 11,442 success, 1,422 failed and 121 pending. Successful amounts sum to **INR 6,457,573**.

| City | Clean subscribers | Q3 RANK = 1 | Q3 ROW_NUMBER = 1 |
| --- | ---: | ---: | ---: |
| Bengaluru | 386 | 10 | 1 |
| Chennai | 391 | 10 | 1 |
| Delhi | 436 | 5 | 1 |
| Hyderabad | 262 | 5 | 1 |
| Kolkata | 156 | 2 | 1 |
| Mumbai | 524 | 6 | 1 |
| Pune | 245 | 4 | 1 |

## SQLite output

All three clean DataFrames were written with `to_sql`. The Python foundation script executes each statement in `sql/queries.sql`.

**Q1. Successful recharge revenue by plan.** A separate pandas groupby reproduced the Premium row, including the unrounded average.

| Plan | Revenue (INR) | Average recharge (INR) | Distinct subscribers |
| --- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

**Q2. No successful recharge.** There were **76** subscribers without a successful recharge, including **68** with zero months' tenure. The left join preserves rows with no matching successful recharge and exposes them through the null recharge key. An inner join keeps only matched rows, so all 76 would disappear.

**Q3. City spend ranks.** The city table above shows the first-place counts. Use `RANK() = 1` to retain all tied top spenders, since `ROW_NUMBER() = 1` selects just one and `DENSE_RANK() = 1` yields the same winners but uses gapless ranks below first place.

| Kolkata subscriber | Total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
| --- | ---: | ---: | ---: | ---: |
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

**Q4. Running total for TP00010.** Five successful recharges take the account to **INR 2,490**.

| Date | Recharge ID | Amount (INR) | Running total (INR) |
| --- | --- | ---: | ---: |
| 2025-10-15 | R000053 | 498 | 498 |
| 2025-12-15 | R000055 | 498 | 996 |
| 2026-01-15 | R000056 | 498 | 1,494 |
| 2026-02-15 | R000057 | 498 | 1,992 |
| 2026-03-13 | R000058 | 498 | 2,490 |

# Part B

## Prediction setup

| Framing question | Answer |
| --- | --- |
| What decision does the prediction drive? | Flag subscribers for proactive retention before the April 2026 cycle. |
| Who acts and what changes? | The retention desk reviews flagged accounts and checks eligibility before offering support or an incentive. |
| What is the exact target? | `churned`, with 1 for an April 2026 cancellation and 0 for staying. |
| What type of target is it? | A binary category encoded as 0 or 1. |
| What do errors cost? | A missed churner costs INR 1,200. An offer to someone who would have stayed costs INR 300. |

The class balance is **514 of 2,400 churners (21.42%)**. The snapshot is **2026-03-31**. SQL computes successful and failed counts from October 1, 2025 through the snapshot and calculates days since the last successful recharge. Both counts are zero for subscribers with no attempts and `recency_days` is missing for **76** subscribers with no successes.

- **12 numeric features** — `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m` and `recency_days`.
- **4 categorical features** — `city`, `plan_id`, `payment_mode` and `auto_renew`.

| Stratified split | Subscribers | Churners |
| --- | ---: | ---: |
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

Training fits pipelines and tunes model parameters in five-fold cross-validation, validation selects thresholds and the final classifier by cost, and test measures the frozen choices once. No imputer, scaler, encoder or threshold search saw test rows during fitting or selection.

## Leakage and preprocessing

| Forest experiment | Validation accuracy | Validation churn F1 |
| --- | ---: | ---: |
| Observation-window features only | 0.823 | 0.514 |
| Add `closure_request_logged` and `next_cycle_recharge_inr` | 0.983 | 0.961 |

The closure flag arises in the label window, and next-cycle recharge is known after that cycle, so neither can inform an alert at the March cutoff. The apparent accuracy gain measures access to outcome-related information that the retention desk would lack at decision time. The experiment keeps future recharge blanks missing through to the median imputer. Subscriber IDs identify rows, and `churned` is the target.

Each valid pipeline uses median imputation then standard scaling for numeric features and most-frequent imputation then one-hot encoding with unseen categories ignored for categorical features. The fitted transformer produced **31 columns**, with no missing values after transformation. Its median age was **38.0** and its scaler learned mean tenure of **22.65** months versus **22.46** months in the full cohort, because the training split has a slightly different tenure distribution.

## Baselines and tree depth

| Classifier | Training accuracy | Validation accuracy | Precision | Recall | Churn F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always stays | — | 0.785 | 0.000 | 0.000 | 0.000 |
| Logistic regression | 0.833 | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted decision tree | 1.000 | 0.750 | 0.429 | 0.495 | 0.459 |
| Default random forest | 1.000 | 0.823 | 0.625 | 0.437 | 0.514 |

| Tree max depth | Training accuracy | Validation churn F1 |
| ---: | ---: | ---: |
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | **0.545** |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Beyond depth 6, training accuracy keeps rising while validation churn F1 declines, which indicates that extra complexity hurts generalisation. A greedy tree keeps splitting to purify small training groups, where chance patterns can look predictive.

## Cross-validation and alert cost

The training-only grid searches used churn-class F1 and five shuffled stratified folds with seed 42. The logistic grid covered C = 0.01, 0.1, 1, 10 and 100. The forest grid crossed 50, 100 and 150 trees with depths 3, 4, 5, 6 and 8 and maximum features 3, 4 and 5.

| Search | Combinations | Fold fits | Best parameters | Mean CV F1 | CV F1 SD |
| --- | ---: | ---: | --- | ---: | ---: |
| Logistic regression | 5 | 25 | C = 100 | 0.507 | 0.035 |
| Random forest | 45 | 225 | 100 trees, depth 8, max features 5 | 0.439 | 0.061 |

Each search refit its best pipeline on all training rows after the fold fits. Logistic regression is more consistent across folds, as its smaller F1 standard deviation indicates less variation with the training partition.

Validation cost is `1,200 × false negatives + 300 × false positives`. A subscriber is flagged at or above the threshold. Ties in total cost would use the lower threshold.

| Threshold | Logistic validation cost (INR) | Forest validation cost (INR) |
| ---: | ---: | ---: |
| 0.10 | 65,400 | 76,800 |
| 0.15 | 61,200 | 63,600 |
| 0.20 | **56,400** | 55,800 |
| 0.25 | 60,600 | 54,300 |
| 0.30 | 61,500 | **53,100** |
| 0.35 | 62,400 | 58,800 |
| 0.40 | 63,900 | 58,200 |
| 0.45 | 66,600 | 66,000 |
| 0.50 | 72,300 | 75,600 |
| 0.55 | 75,300 | 89,700 |
| 0.60 | 79,500 | 100,500 |
| 0.65 | 80,400 | 107,100 |
| 0.70 | 85,800 | 109,200 |
| 0.75 | 88,500 | 118,800 |
| 0.80 | 91,800 | 122,400 |
| 0.85 | 98,400 | 122,400 |
| 0.90 | 109,200 | 123,600 |

| Frozen test policy | Threshold | TN | FP | FN | TP | Accuracy | Precision | Recall | F1 | Cost (INR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Selected random forest** | 0.30 | 310 | 67 | 29 | 74 | 0.800 | 0.525 | 0.718 | 0.607 | 54,900 |
| Logistic regression | 0.20 | 275 | 102 | 17 | 86 | 0.752 | 0.457 | 0.835 | 0.591 | 51,000 |
| No action | — | 377 | 0 | 103 | 0 | 0.785 | 0.000 | 0.000 | 0.000 | 123,600 |
| Offer everybody | — | 0 | 377 | 0 | 103 | 0.215 | 0.215 | 1.000 | 0.353 | 113,100 |

The forest was selected before test scoring because its minimum validation cost was INR 3,300 lower. The logistic model has stronger and steadier cross-validated F1 at its model-selection cutoff and its signed coefficients are easier for the desk to explain. The forest earned its place under the specified cost tradeoff, with the extra explanation burden of individual tree interactions. The selected classifier cleared all three test bars with 44.42% of no-action cost, 0.718 recall and 0.607 F1. The forest validation and test costs differ from the illustrative INR 51,900 and INR 54,600 by INR 1,200 and INR 300 respectively, within tolerance.

## Feature interpretation and persistence

| Tuned forest feature | Importance | Business reading |
| --- | ---: | --- |
| `num__support_calls_90d` | 0.1961 | Recent service contacts are the most informative signal in this fit. |
| `num__recency_days` | 0.0906 | The time since last successful payment helps distinguish renewal patterns. |
| `num__tenure_months` | 0.0818 | Account maturity helps distinguish subscriber risk profiles. |
| `num__n_success_6m` | 0.0786 | Successful payment frequency captures renewal continuity. |
| `num__hd_hours_per_week` | 0.0668 | HD viewing carries information about subscriber engagement. |

| Tuned logistic feature | Standardised coefficient | Business reading at fixed values of other inputs |
| --- | ---: | --- |
| `num__support_calls_90d` | +1.075 | More recent support calls are associated with higher churn odds. |
| `num__tenure_months` | −0.511 | Longer tenure is associated with lower churn odds. |
| `num__n_failed_6m` | +0.211 | More payment failures are associated with higher churn odds. |

Reloading `outputs/churn_model.joblib` reproduced all test probabilities exactly. `outputs/test_scores.csv` holds 480 unique subscribers with `subscriber_id`, `churn_probability` and `churned`.

# Part C

## K-means and subscriber segments

The segment inputs were tenure, weekly viewing hours and monthly recharge. The scaler and each K-means model used all 2,400 subscribers' observation-window features. Churn was added for profiling after fitting.

| K | Inertia | Silhouette |
| ---: | ---: | ---: |
| 2 | 3,728.2 | **0.420** |
| 3 | 2,813.0 | 0.346 |
| **4** | **2,193.9** | **0.340** |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

With more centroids, the minimum within-cluster squared distance can only stay the same or fall, and it fell from K=2 to K=8 here. Two clusters give the strongest average separation because the broad viewing and spending groups split more cleanly than their subgroups. The inertia gains taper around K=4, and its silhouette is close to K=3 and K=5, so four groups provide a useful split into distinct retention actions.

| ID | Segment | Subscribers | Mean tenure (months) | Mean weekly hours | Mean recharge (INR) | Churn rate | Suggested action |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | Budget Regulars | 593 | 23.58 | 7.08 | 301.33 | 22.43% | Review pack fit and explain lower-cost options. |
| 1 | Established Viewers | 543 | 34.16 | 22.24 | 559.73 | 13.44% | Check for recurring service problems and resolve them early. |
| 2 | Premium | 480 | 34.20 | 33.64 | 942.32 | 10.63% | Prioritise support follow-up for high-spend accounts. |
| 3 | At-Risk | 784 | 6.32 | 14.85 | 513.51 | 32.78% | Prioritise onboarding and review failed recharges. |

Premium has the highest mean recharge and At-Risk has the highest observed churn rate. Integer segment IDs are unordered labels. `outputs/segments.csv` records the IDs and names for all 2,400 subscribers.

For a new subscriber with 4 months' tenure, 15 weekly hours and INR 520 monthly recharge, the scaler's means are `(22.4600, 18.3592, 557.3013)` and scale factors are `(15.3034, 10.4135, 261.0459)`, in that feature order. Subtracting the means and dividing by the scale factors gives `(−1.206272, −0.322581, −0.142892)`. Using the square root of the sum of squared coordinate differences gives the distances below.

| Segment | Standardised centroid | Euclidean distance |
| --- | --- | ---: |
| Budget Regulars | (0.073414, −1.083411, −0.980578) | 1.708 |
| Established Viewers | (0.762852, 0.372675, 0.007458) | 2.094 |
| Premium | (0.767288, 1.467296, 1.474919) | 3.117 |
| **At-Risk** | (−1.055969, −0.337899, −0.166713) | **0.153** |

For At-Risk the three coordinate differences are approximately `(−0.150302, 0.015318, 0.023821)`. Its distance is the minimum and `kmeans.predict` also returns cluster 3.

## Collinearity and next-cycle recharge

| Pearson correlation | Weekly hours | HD hours | Sports hours | Channels |
| --- | ---: | ---: | ---: | ---: |
| Weekly hours | 1.000 | 0.979 | 0.947 | 0.938 |
| HD hours | 0.979 | 1.000 | 0.927 | 0.921 |
| Sports hours | 0.947 | 0.927 | 1.000 | 0.891 |
| Channels | 0.938 | 0.921 | 0.891 | 1.000 |

The five pairs with absolute correlation above 0.9 are hours–HD (0.979), hours–sports (0.947), hours–channels (0.938), HD–sports (0.927) and HD–channels (0.921).

The target is `next_cycle_recharge_inr` for the 1,886 subscribers who stayed. The seven predictors are current monthly recharge, tenure, weekly viewing hours, HD hours, sports hours, channel count and recent support calls. The 80/20 split with seed 42 yielded **1,508 training** and **378 test** rows. Each model standardises the predictors in its pipeline. Ridge and Lasso chose alpha in five-fold training CV over 0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30 and 100, using R².

| Spend pipeline | Best alpha | Mean CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear regression | — | 0.994115 | 0.992995 | 20.157 | 24.701 |
| Ridge | 0.01 | 0.994115 | 0.992995 | 20.156 | 24.701 |
| Lasso | 0.1 | 0.994121 | 0.993025 | 20.113 | 24.649 |

Lasso set `tenure_months`, `hours_watched_per_week` and `channels_watched` exactly to zero. HD and sports hours already encode much of the viewing signal shared with total hours and channels. Lasso's L1 penalty favours keeping a subset when another correlated predictor adds little fit improvement for its coefficient cost.

Across five training subsamples of 80% each, the population standard deviation of the standardised weekly-hours coefficient was **1.945** for linear regression and **0.896** for Ridge at alpha 30 (`ddof=0`). Small changes in the sample let unregularised regression redistribute weight across correlated viewing measures, while Ridge stabilises the estimates through shrinkage. Individual coefficient sizes are therefore sensitive even when predictive error is similar. All three spend models were saved and their holdout predictions reproduced exactly after reload.

## Revenue at risk

For all 480 churn test subscribers, the best Ridge model estimates next-cycle spend conditional on staying. Revenue at risk is the saved churn probability times that estimate. The top 15 in `outputs/retention_priority.csv` put **INR 8,716.53** at risk, and **12 of 15 (80%)** actually churned, compared with **103 of 480 (21.46%)** in the churn test set. The outcomes of this retrospective test cohort are already known, so the list illustrates the method. Prospective performance remains unmeasured.

# Part D

## Chat client

`call_llm` uses the offline mock by default, sends the model name, chat messages, temperature and token limit, and returns text only for HTTP 200. It retries HTTP 429 up to three times with 0.05, 0.10 and 0.20 second delays and logs when a response stops at the token limit.

| Isolated demonstration after mock reset | Observed result |
| --- | --- |
| Missing Authorization header | HTTP 401 |
| Wrong URL | HTTP 404 |
| `max_tokens=3` | `finish_reason="length"` |
| “What is my name?” alone | I do not know your name. |
| Same question with “My name is Asha.” and the assistant reply in the messages | Your name is Asha. |
| 30 simple requests | 3 recovered HTTP 429 responses, 33 total calls to `post` |

The optional live mode uses `requests.post` when `LLM_MODE=live`. Set `LLM_API_KEY` in the shell, or keep it in an ignored `.env` file and explicitly export it before running a script. `LLM_URL` can override the default OpenRouter chat-completions URL. The tests exercise the live routing with a stubbed response. The recorded evaluations use the mock.

## Ticket classification

The classifier ran the 146 readable tickets through a LangChain chat template, a Python adapter and `StrOutputParser`. Each prompt ran after a mock reset. The weak prompt only requests classification. The strong prompt assigns a support triage role, lists the four allowed labels and requires only the label. The few-shot prompt adds the 13 supplied `Ticket:` and `Label:` example pairs.

| Prompt | Valid labels | Correct | Accuracy | Recovered HTTP 429 |
| --- | ---: | ---: | ---: | ---: |
| Weak | 0 / 146 | 0 | 0.00% | 18 |
| Strong zero-shot | 146 / 146 | 123 | 84.25% | 18 |
| Few-shot | 146 / 146 | 142 | 97.26% | 18 |

| Ticket | Text | True label | Few-shot label |
| --- | --- | --- | --- |
| T0041 | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. | plan_change | billing |
| T0094 | I want to cancel my subscription because the picture keeps freezing. | cancellation | signal |
| T0110 | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. | signal | cancellation |
| T0136 | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. | signal | cancellation |

Each error mentions two intents, and the last two negate one of them. Add examples that distinguish a requested action from background context and demonstrate how negation affects the primary label. For a real model, add a primary-intent decision rule and measure the change on a separate mixed-intent evaluation set.

Multi-step reasoning prompts can justify their token cost for cases that require reconciling several clauses or checking eligibility against several policy conditions. This routing task has four labels and already reaches 97.26% with a label-only prompt, so a longer response adds little value to automatic triage.

## Validated extraction

The extraction prompt embeds the Pydantic parser instructions and passes the ticket text verbatim. The first parse failure adds the raw reply and a `VALIDATION ERROR:` correction message. The chain allows two retries and records unresolved tickets as `manual_review`.

| Hand-made input | Pydantic result | Error field | Error type |
| --- | --- | --- | --- |
| `urgency="3"` | Coerced to integer 3 | — | — |
| `urgency=9` | `ValidationError` | `urgency` | `less_than_equal` |
| `category="refund"` | `ValidationError` | `category` | `literal_error` |

| Extraction outcome | Tickets |
| --- | ---: |
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| Manual review after both retries | 4 |
| Recovered HTTP 429 responses | 23 |
| Valid records with `wants_refund=true` | 31 |
| Valid records with a null subscriber ID | 75 |

Among the **32** first-attempt failures, **16** replies were invalid JSON and **16** were valid JSON that violated the schema.

| First failure | Count |
| --- | ---: |
| Non-JSON chatty wrapper | 12 |
| Non-JSON reply to an unreadable ticket | 4 |
| JSON with urgency 7 | 6 |
| JSON with a category outside the allowed list | 10 |

In production, the four manual-review cases would go to a human triage queue with their original ticket, failed validation details and attempt history. A reviewer could request a readable description before assigning a category or escalation.

## Policy retrieval and grounding

The vector store is an in-memory Chroma collection with explicit cosine distance. It uses `SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")` on CPU and reports cosine similarity as `1 − distance`.

| Policy file | Chunks at 400/60 | Chunks at 200/30 |
| --- | ---: | ---: |
| `cancellation_policy.txt` | 2 | 4 |
| `plan_change_policy.txt` | 3 | 5 |
| `recharge_and_refund_policy.txt` | 3 | 6 |
| `retention_offers_policy.txt` | 3 | 5 |
| `technical_support_policy.txt` | 2 | 5 |
| **Total** | **13** | **25** |

For the **12 answerable questions**, cosine retrieval found the expected file in the top three for **12/12** and ranked it first for **12/12**. The word-overlap baseline ranked it first for **9/12**, using lowercased words minus the supplied stopwords and alphabetical ties. Semantic embeddings can connect phrases such as “top-up” and “recharge” even when the exact words differ. Keyword counts can favour a file that shares general terms while missing the paraphrased subject of the question.

Answerable top-1 similarities ranged from **0.334 to 0.637**, with a mean of **0.514**. The unanswerable range was **−0.047 to 0.304**.

| Unanswerable question | Top-1 similarity |
| --- | ---: |
| Who won the cricket world cup final? | 0.069 |
| Give me a recipe for paneer butter masala. | −0.047 |
| Does the company offer a student discount? | 0.295 |
| Is international roaming available on the mobile app? | **0.304** |

The roaming question comes closest because it resembles a service-feature availability question. Its nearest chunk came from the plan-change policy, which contains no roaming entitlement.

The rejection threshold is **0.32**, the rounded midpoint between the two score ranges. The separation is only **0.0303**, with about **0.0140** to the lowest answerable score and **0.0163** to the highest unanswerable score. An embedding build change or new phrasing could flip a borderline classification. All four unanswerable questions returned `I don't have enough information to answer that.` without a model call for the grounded path. All 16 ungrounded responses invented the same processing time of 3 working days and fee of INR 500.

| Chunk size / overlap | Expected fact found in top-three chunks | Grounded answer contains the expected fact |
| --- | ---: | ---: |
| 400 / 60 | 12 / 12 | 12 / 12 |
| 200 / 30 | 11 / 12 | 8 / 12 |

Fact checks ignore case and normalise whitespace to tolerate line breaks at chunk boundaries. Shorter character chunks can separate a condition from its outcome, as happened with the automatic-payment retry fact. Even when the fact survives in a retrieved chunk, a missing lead-in can cause the model to choose a nearby, less relevant fragment.

## Retention briefs

The copilot reads the 15 priority rows, computes tenure and recharge facts with the shared SQL feature builder, and re-scores the subscriber with the saved churn pipeline. The probability in the priority file and the fresh score agreed to four decimal places for **15/15** subscribers. The segment comes from the segment CSV. The top three retrieved policy chunks accompany the facts, and each brief passes schema, subscriber ID, risk band and policy source checks.

**15 of 15** briefs were valid on the first attempt, all citing `retention_offers_policy.txt`. The probability bands are High at 0.40 or higher, Medium from 0.20 up to 0.40 and Low below 0.20.

| Risk band | Briefs |
| --- | ---: |
| High | 14 |
| Medium | 1 |
| Low | 0 |

The rules below apply in order within the model-driven workflow. The priority list has no verified closure request at the observation cutoff, so the separate policy route for subscribers who request closure is outside this workflow.

| Condition | Validated recommended action | Briefs |
| --- | --- | ---: |
| High, with at least 3 failed recharges | Offer an auto-renew setup call and a 7 day grace extension. | 4 |
| Otherwise High, with tenure of at least 12 months | Offer a loyalty discount of 15 percent on the next three recharges. | 4 |
| Otherwise High | Offer a free add-on pack for 2 months. | 6 |
| Medium or Low | No retention offer applies. Keep monitoring the account. | 1 |

On this build TP01015 scored **0.4021** and was counted as High. This gives 14 High and 1 Medium, with 6 free add-on recommendations, consistent with the threshold and the illustrative boundary case. The tests independently check all 15 actions against the policy decision order.

# Limitations and Next Steps

1. The data generator controls how churn and spend relate to the predictors. Validate predictive accuracy and error costs on real, consented, representative longitudinal data before operational use.
2. The experiment uses a single observation and label window. Use chronological backtests over several months and monitor calibration and service behaviour by cohort.
3. The cost function uses fixed mistake costs and assumes the same cost across subscribers. Measure offer response and incremental retention before allocating a production budget.
4. The ranked list uses a retrospective churn test cohort. The separate spend split can include continuing subscribers who are in the churn test set, so a prospective pilot or joint temporal holdout is needed to measure the combined ranking.
5. The deterministic mock tests prompt formatting, retry behaviour and grounding on a fixed dataset. A real model would need independent evaluation for paraphrases, multilingual complaints, schema failures and unsupported responses.
6. The rejection threshold has a margin of only about 0.03 on a 16-question fixture. Recalibrate with a larger set of answerable, unanswerable and borderline questions.
7. A brief recommends an action based on supplied risk and account facts. The desk still needs to check prior-offer history, active offers and the separate closure-request rule before approval.
