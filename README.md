# Bank Marketing: Term Deposit Propensity

This model predicts whether a bank customer will subscribe to a term deposit **before** they are called. It uses the UCI Bank Marketing data and leaves out `duration`, because call length is only known after the call.

The final model is a random forest inside a single scikit-learn pipeline, saved with joblib. You can score customers with `predict.py` or through a small FastAPI service.

## Requirements

- Python 3.10 or newer, CPU only. Tested with Python 3.10.0 and 3.12.1 on Windows 11.
- Training takes about a minute on a laptop.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
```

## How to run

```bash
python train.py                                     # CV, model selection, test evaluation, saves model + reports
python predict.py examples/high_propensity.json     # score one customer
python predict.py examples/unseen_categories.json   # unseen categories + a duration field that gets ignored
python -m pytest                                    # inference tests (needs a trained model)
```

`predict.py` reads a JSON object or a list of objects (`-` reads from stdin). `--threshold 0.3` overrides the saved decision threshold. Example output:

```json
{
  "prediction": "yes",
  "probability": 0.7768,
  "threshold": 0.1896
}
```

To re-run the EDA notebook: `jupyter nbconvert --to notebook --execute --inplace eda.ipynb`. You can also open it with `jupyter notebook eda.ipynb`.

**API (optional):**

```bash
uvicorn api:app --reload
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data @examples/high_propensity.json
```

On PowerShell, use `Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -InFile examples/high_propensity.json`. Interactive docs are at `/docs`, and `/health` returns the loaded model and threshold.

## Project layout

```
data/bank-additional.csv     dataset (4,119 rows, semicolon-delimited)
eda.ipynb                    exploration, leakage review
features.py                  feature lists, data loading, pdays transform
train.py                     split, CV, model selection, threshold, test evaluation
predict.py                   CLI inference
api.py                       FastAPI /predict endpoint
examples/                    sample input records
tests/test_inference.py      tests for predict.py and the API
models/model.joblib          fitted pipeline (preprocessing + model)
models/model_meta.json       chosen model, threshold, features, CV and test metrics
reports/                     cv_results.csv, test_metrics.json, threshold_workload.csv,
                             test_predictions.csv, permutation_importance.csv, train_log.txt
reports/figures/             EDA and evaluation plots
```

## Data

- Source: UCI Machine Learning Repository, [Bank Marketing (id 222)](https://archive.ics.uci.edu/dataset/222/bank+marketing). I used `bank-additional.csv` from `bank-additional.zip`, the random 10% sample of `bank-additional-full.csv`.
- Citation: S. Moro, P. Cortez and P. Rita. *A Data-Driven Approach to Predict the Success of Bank Telemarketing.* Decision Support Systems, 2014.
- 4,119 rows, 20 input fields and the target `y` (yes/no). 10.9% of customers subscribed.

## Approach

**Exploration** (`eda.ipynb`). There are no NaNs or duplicate rows. Missing values are coded as `"unknown"` in six categorical columns (19.5% of `default`). Unknown `default` subscribes at half the rate of `no`, so I keep `"unknown"` as its own category.

Some numeric values need care:
- `pdays=999` is a "never contacted" sentinel covering 96% of rows.
- `campaign` is right-skewed, with a maximum of 35.
- `euribor3m`, `emp.var.rate` and `nr.employed` are 0.90-0.97 correlated.

The strongest signals are:
- a successful previous campaign (65% subscribe vs 8% for customers never contacted before)
- cellular contact
- low-euribor periods
- some months (March, September, October, December)
- age 66+

![subscription rate by poutcome](reports/figures/rate_by_poutcome.png)
![subscription rate by month](reports/figures/rate_by_month.png)

**Leakage.** `duration` on its own gives a ROC AUC of 0.82, and calls under a minute never convert. It is only known when the call ends, and by then the outcome is known too, so it is not in the input list at all. I reviewed the other columns against "is this known when planning the call?":
- The customer profile and previous-campaign history are known beforehand.
- `contact`, `month` and `day_of_week` describe the planned call.
- The macro indicators are published figures, so they are usable up to their publication lag.
- `campaign` is the one borderline field. It counts contacts up to and including the current one, so at scoring time it must be the number of the planned call, not a final total.

The notebook has the full table.

**Preprocessing.** Everything learned from data lives in one `Pipeline`:

1. `FunctionTransformer(add_contact_history)` adds a `contacted_before` flag and replaces `pdays=999` with 0.
2. `ColumnTransformer` applies `StandardScaler` to the 9 numeric columns plus the flag, and `OneHotEncoder(handle_unknown="ignore")` to the 10 categorical ones.
3. The classifier.

Because the whole pipeline goes into `cross_validate`, the scaler and encoder are refit on each training fold. Nothing is fitted on validation or test rows.

**Split and validation.** I used an 80/20 stratified split with `random_state=42`, giving 3,295 train rows and 824 test rows. On the training split I ran 5-fold `StratifiedKFold(shuffle=True, random_state=42)` for every candidate. The test set is used once, at the end.

**Models.** I compared five candidates:
- a dummy baseline (always "no")
- logistic regression, with and without `class_weight="balanced"`
- a random forest (400 trees, `min_samples_leaf=5`), with and without `class_weight="balanced_subsample"`

## Cross-validation results (training split, 5 folds, mean ± std)

| model | avg precision | ROC AUC | F1 (yes) | precision | recall | accuracy | Brier |
|---|---|---|---|---|---|---|---|
| dummy (always no) | 0.110 | 0.500 | 0.000 | 0.000 | 0.000 | 0.890 | 0.110 |
| logreg | 0.435 ± 0.059 | 0.770 ± 0.034 | 0.337 ± 0.066 | 0.599 | 0.238 | 0.899 | 0.079 |
| logreg_balanced | 0.430 ± 0.060 | 0.767 ± 0.032 | 0.422 ± 0.023 | 0.322 | 0.615 | 0.816 | 0.166 |
| **random_forest** | **0.451 ± 0.067** | **0.772 ± 0.034** | 0.315 ± 0.085 | 0.647 | 0.211 | 0.901 | **0.078** |
| random_forest_balanced | 0.444 ± 0.061 | 0.771 ± 0.029 | 0.493 ± 0.046 | 0.441 | 0.563 | 0.873 | 0.111 |

Precision, recall and F1 above use the default 0.5 threshold. Full numbers are in `reports/cv_results.csv`.

**Effect of class imbalance.** With about 8 "no" for every "yes", the dummy model is 89% accurate and finds no subscribers at all. Class weighting raises recall at the default threshold a lot: 0.24 → 0.62 for logistic regression and 0.21 → 0.56 for the random forest. But average precision and AUC barely move, because weighting shifts the operating point rather than improving the ranking. It also inflates the probabilities: the Brier score for logistic regression doubles, from 0.079 to 0.166.

So I kept the unweighted model and handled the imbalance with the decision threshold. That keeps the returned probability close to a real subscription rate.

**Model choice.** I chose the random forest because it has the best CV average precision and AUC and the lowest Brier score. It also picks up non-linear effects, such as the age 66+ jump and the euribor bands, without manual binning. The gap to logistic regression is smaller than one fold standard deviation. If coefficients you can explain matter more than about 0.015 AP, logistic regression is a fair alternative.

**Threshold.** I ran `cross_val_predict` on the training split only and took the threshold that maximises F1 on those out-of-fold probabilities. The result is **0.19**, saved in `models/model_meta.json`.

## Test set results (824 rows, 90 subscribers)

| model | threshold | accuracy | precision (yes) | recall (yes) | F1 (yes) | avg precision | ROC AUC |
|---|---|---|---|---|---|---|---|
| random forest | 0.19 | 0.876 | 0.444 | 0.533 | 0.485 | 0.451 | 0.773 |
| random forest | 0.50 | 0.899 | 0.769 | 0.111 | 0.194 | 0.451 | 0.773 |
| dummy (always no) | - | 0.891 | 0.000 | 0.000 | 0.000 | 0.109 | 0.500 |

Confusion matrix at 0.19 (rows are actual, columns are predicted):

|  | pred no | pred yes |
|---|---|---|
| **actual no** | 674 | 60 |
| **actual yes** | 42 | 48 |

The test numbers match CV (AP 0.451 vs 0.451, AUC 0.773 vs 0.772), so the selection did not overfit the training folds.

**Why "always no" is useless.** It scores 89.1% accuracy, higher than the tuned model, because accuracy mostly rewards getting the 89% majority right. It never finds a single subscriber, though, and finding them is the whole point of the campaign. What matters is how many real subscribers you reach per call made, which is what precision, recall and average precision measure.

## Threshold and outreach workload

| threshold | customers called | share of list | subscribers reached | hit rate (precision) | recall |
|---|---|---|---|---|---|
| 0.10 | 189 | 22.9% | 57 | 30.2% | 63.3% |
| **0.19** | **108** | **13.1%** | **48** | **44.4%** | **53.3%** |
| 0.30 | 79 | 9.6% | 39 | 49.4% | 43.3% |
| 0.40 | 45 | 5.5% | 24 | 53.3% | 26.7% |
| 0.50 | 13 | 1.6% | 10 | 76.9% | 11.1% |

At 0.19 the bank calls 13% of the list and reaches 53% of the subscribers, with a hit rate of 44% against 11% for random calling. Lowering the threshold to 0.10 reaches more subscribers (63%) but almost doubles the number of calls. Raising it to 0.40 cuts calls by more than half but misses three quarters of the subscribers. In practice the threshold should follow call-centre capacity and the cost of a call compared with the value of a deposit. `--threshold` lets you change it without retraining.

![threshold vs workload](reports/figures/threshold_workload.png)

## Error analysis

`reports/test_predictions.csv` has every test row with its probability and outcome (TP/FP/FN/TN).

- **False negatives (42).** 37 of the 42 were never contacted before (`poutcome=nonexistent`), and 64% were called in the high-euribor 2008 period. The model gives them 2-17%, the same as the hundreds of near-identical customers who said no. Nothing available before the call separates them; whatever convinced them happened during the call.
- **False positives (60).** The top ones look like ideal targets but still declined. For example, row 2122 is a 31-year-old admin worker whose previous campaign was a success, with 6 earlier contacts, called in November during the low-rate period. The model gave a probability of 0.55.
- **Permutation importance** on the test set ranks `contact`, `euribor3m`, `poutcome`, `nr.employed` and `pdays` highest. The macro features are strongly correlated, so they share credit, and individual values understate how much they matter as a group.

## Inference

`predict.py` and the API load `models/model.joblib`, the whole fitted pipeline, and need these 19 fields:

`age, job, marital, education, default, housing, loan, contact, month, day_of_week, campaign, pdays, previous, poutcome, emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed`

- `duration` is not an input. If a record contains it, the field is ignored with a note, and the tests check that adding it doesn't change the prediction.
- Unseen categories, such as `month="jan"` (not in this sample) or a new job title, are one-hot encoded as all zeros instead of crashing. They are listed in the output under `unseen_categories`.
- A missing field or a non-numeric value gives a clear error: exit code 1 from the CLI, HTTP 422 from the API. Extra fields are ignored.

## Limitations

- **Time.** The data covers May 2008 to November 2010, and conversion rates changed a lot over that period. This subset has no date column, so a time-based split isn't possible. The random split mixes periods, and month and macro features act as time proxies, so the scores are probably optimistic for a future campaign.
- **Small sample.** There are 451 positives in total and 90 in the test set. Metrics move by several points between folds (AP std ≈ 0.06), so small differences between models are not meaningful.
- **No tuning.** Hyperparameters are sensible defaults. A small grid search on `min_samples_leaf`, `max_features` and the logistic regression `C` is the obvious next step, and so is checking calibration (for example with `CalibratedClassifierCV`).
- **F1 threshold.** The threshold maximises F1, not a business cost. With real call costs and deposit values, it should be set to maximise expected profit.
- **Scoring-time inputs.** `campaign` must be passed as the number of the planned call. Macro indicators should use the latest published value.

## Correlated vs unavailable features

A feature **correlated with the target** carries information about the outcome. That is exactly what we want, as long as we would actually have its value when we make the prediction. `poutcome=success` is a good example: it is strongly correlated with subscribing, and it is known before the call because it comes from an earlier campaign.

A feature **unavailable at prediction time** is a different question. It is about *when* the value exists, not how strongly it relates to the target. `duration` is both highly correlated and unavailable: it only exists after the call has ended, and it partly reflects the outcome (people who sign up stay on the line longer). Training on it gives great offline scores but a model that can't be used, because at scoring time the value is either missing or comes from the future.

So correlation is a reason to *want* a feature, and availability decides whether you *can* use it. Every feature should pass the availability check first, and only then does its predictive strength matter.
