import argparse
import json

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from features import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    INPUT_FEATURES,
    LEAKY_COLUMNS,
    META_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    ROOT,
    TARGET,
    add_contact_history,
    load_data,
)

SEED = 42
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "brier": "neg_brier_score",
}


def build_pipeline(classifier):
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES + ["contacted_before"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
        [
            ("history", FunctionTransformer(add_contact_history)),
            ("prep", preprocess),
            ("clf", classifier),
        ]
    )


def candidate_models():
    forest = dict(n_estimators=400, min_samples_leaf=5, n_jobs=-1, random_state=SEED)
    return {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logreg": LogisticRegression(max_iter=2000),
        "logreg_balanced": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(**forest),
        "random_forest_balanced": RandomForestClassifier(class_weight="balanced_subsample", **forest),
    }


def run_cv(X, y, cv):
    rows = []
    for name, classifier in candidate_models().items():
        scores = cross_validate(build_pipeline(classifier), X, y, cv=cv, scoring=SCORING)
        row = {"model": name}
        for metric in SCORING:
            values = scores[f"test_{metric}"]
            if metric == "brier":
                values = -values
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std()
        rows.append(row)
        print(
            f"  {name:<24} AP {row['average_precision_mean']:.3f}  AUC {row['roc_auc_mean']:.3f}  "
            f"F1 {row['f1_mean']:.3f}  recall {row['recall_mean']:.3f}  acc {row['accuracy_mean']:.3f}"
        )
    return pd.DataFrame(rows).set_index("model")


def pick_threshold(y_true, proba):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    metrics = {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, pred),
        "precision_yes": precision_score(y_true, pred, zero_division=0),
        "recall_yes": recall_score(y_true, pred),
        "f1_yes": f1_score(y_true, pred, zero_division=0),
        "average_precision": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "share_contacted": pred.mean(),
    }
    metrics = {key: round(float(value), 4) for key, value in metrics.items()}
    metrics["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return metrics


def threshold_table(y_true, proba, thresholds):
    y_true = np.asarray(y_true)
    rows = []
    for t in thresholds:
        pred = proba >= t
        rows.append(
            {
                "threshold": round(float(t), 3),
                "contacted": int(pred.sum()),
                "share_contacted": round(pred.mean(), 3),
                "subscribers_reached": int((pred & (y_true == 1)).sum()),
                "precision": round(precision_score(y_true, pred, zero_division=np.nan), 3),
                "recall": round(recall_score(y_true, pred), 3),
            }
        )
    return pd.DataFrame(rows)


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=120)
    plt.close(fig)


def plot_cv(cv_results):
    metrics = ["average_precision", "roc_auc", "f1", "recall"]
    means = cv_results[[f"{m}_mean" for m in metrics]].set_axis(metrics, axis=1)
    stds = cv_results[[f"{m}_std" for m in metrics]].set_axis(metrics, axis=1)
    ax = means.plot.bar(yerr=stds, capsize=3, figsize=(10, 5), rot=15)
    ax.set_ylim(0, 1)
    ax.set_xlabel("")
    ax.set_ylabel("mean score, 5-fold CV on train")
    ax.set_title("Model comparison (error bars = std across folds)")
    save_figure(ax.figure, "cv_comparison.png")


def plot_test_results(name, y_test, proba, threshold, table):
    pred = (proba >= threshold).astype(int)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["no", "yes"], cmap="Blues", colorbar=False, ax=ax
    )
    ax.set_title(f"{name}, threshold {threshold:.2f}")
    save_figure(fig, "confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    PrecisionRecallDisplay.from_predictions(y_test, proba, name=name, plot_chance_level=True, ax=ax)
    ax.scatter(
        recall_score(y_test, pred),
        precision_score(y_test, pred),
        color="crimson",
        zorder=3,
        label=f"threshold {threshold:.2f}",
    )
    ax.legend(loc="upper right")
    ax.set_xlabel("recall (yes)")
    ax.set_ylabel("precision (yes)")
    ax.set_title("Precision-recall on the test set")
    save_figure(fig, "pr_curve.png")

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(table["threshold"], table["share_contacted"], label="share of customers contacted")
    ax.plot(table["threshold"], table["recall"], label="recall (subscribers reached)")
    ax.plot(table["threshold"], table["precision"], label="precision (hit rate per call)")
    ax.axvline(threshold, color="grey", ls="--", label=f"chosen threshold {threshold:.2f}")
    ax.set_xlabel("decision threshold")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    ax.set_title("Threshold vs outreach workload (test set)")
    save_figure(fig, "threshold_workload.png")


def plot_permutation_importance(model, X_test, y_test):
    result = permutation_importance(
        model, X_test, y_test, scoring="average_precision", n_repeats=10, random_state=SEED
    )
    importances = pd.DataFrame(
        {"mean": result.importances_mean, "std": result.importances_std}, index=X_test.columns
    ).sort_values("mean")
    ax = importances["mean"].plot.barh(xerr=importances["std"], figsize=(7, 6))
    ax.set_xlabel("drop in average precision when shuffled")
    ax.set_title("Permutation importance (test set)")
    save_figure(ax.figure, "permutation_importance.png")
    return importances.sort_values("mean", ascending=False)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the term deposit propensity model.")
    parser.add_argument("--data", default=DATA_PATH, help="path to bank-additional.csv")
    args = parser.parse_args()

    FIGURES.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    df = load_data(args.data)
    X = df[INPUT_FEATURES]
    y = (df[TARGET] == "yes").astype(int)
    print(f"{len(df)} rows, {y.mean():.1%} subscribed. Excluded from modeling: {', '.join(LEAKY_COLUMNS)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    print(f"train {len(X_train)} rows, test {len(X_test)} rows")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print("\n5-fold stratified CV on the training split:")
    cv_results = run_cv(X_train, y_train, cv)
    cv_results.round(4).to_csv(REPORTS / "cv_results.csv")
    plot_cv(cv_results)

    best_name = cv_results.drop(index="dummy")["average_precision_mean"].idxmax()
    model = build_pipeline(candidate_models()[best_name])
    oof_proba = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = round(pick_threshold(y_train, oof_proba), 4)
    print(f"\nselected {best_name} (highest CV average precision)")
    print(f"threshold {threshold:.3f}, chosen by max F1 on out-of-fold training predictions")

    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_PATH, compress=3)

    proba = model.predict_proba(X_test)[:, 1]
    baseline = build_pipeline(DummyClassifier(strategy="most_frequent")).fit(X_train, y_train)
    test_metrics = {
        f"{best_name} @ {threshold:.3f}": evaluate(y_test, proba, threshold),
        f"{best_name} @ 0.5": evaluate(y_test, proba, 0.5),
        "dummy (always no)": evaluate(y_test, baseline.predict_proba(X_test)[:, 1], 0.5),
    }
    (REPORTS / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))

    plot_table = threshold_table(y_test, proba, np.arange(0.05, 0.81, 0.01))
    plot_test_results(best_name, y_test, proba, threshold, plot_table)
    workload = threshold_table(y_test, proba, sorted({0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, threshold}))
    workload.to_csv(REPORTS / "threshold_workload.csv", index=False)

    importances = plot_permutation_importance(model, X_test, y_test)
    importances.round(4).to_csv(REPORTS / "permutation_importance.csv")

    pred = proba >= threshold
    outcome = np.select(
        [pred & (y_test == 1), pred & (y_test == 0), ~pred & (y_test == 1)], ["TP", "FP", "FN"], "TN"
    )
    X_test.assign(
        y=y_test.map({1: "yes", 0: "no"}),
        probability=proba.round(4),
        predicted=np.where(pred, "yes", "no"),
        outcome=outcome,
    ).sort_values("probability", ascending=False).to_csv(REPORTS / "test_predictions.csv", index_label="row")

    meta = {
        "model": best_name,
        "threshold": threshold,
        "features": INPUT_FEATURES,
        "excluded": LEAKY_COLUMNS,
        "sklearn_version": sklearn.__version__,
        "cv": cv_results.loc[best_name].round(4).to_dict(),
        "test": test_metrics[f"{best_name} @ {threshold:.3f}"],
    }
    META_PATH.write_text(json.dumps(meta, indent=2))

    print("\nheld-out test set:")
    print(pd.DataFrame(test_metrics).T.drop(columns="confusion_matrix").to_string())
    print("\nworkload by threshold (test set):")
    print(workload.to_string(index=False))
    print(f"\nsaved {MODEL_PATH.relative_to(ROOT)} and reports under {REPORTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
