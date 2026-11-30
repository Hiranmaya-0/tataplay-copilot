"""Train, compare, select and persist a point-in-time churn classifier."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL, FEATURES, LEAKAGE, NUMERIC, build_features

SEED = 42
MISSED_COST = 1200
OFFER_COST = 300
THRESHOLDS = [value / 100 for value in range(10, 91, 5)]
OUTPUTS = Path("outputs")


def read_modelling_table():
    """Read the clean exports while sharing the operational SQL feature calculation."""
    with closing(sqlite3.connect(":memory:")) as conn:
        for table in ("subscribers", "recharges"):
            pd.read_csv(f"data/clean/{table}.csv").to_sql(table, conn, index=False)
        return build_features(conn)


def classifier(estimator, *, leakage=False):
    numeric = NUMERIC + ([LEAKAGE[0]] if leakage else [])
    categorical = CATEGORICAL + ([LEAKAGE[1]] if leakage else [])
    preprocess = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), categorical),
    ])
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def metrics(y, predicted):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predicted, average="binary", zero_division=0,
    )
    tn, fp, fn, tp = (int(count) for count in confusion_matrix(y, predicted, labels=[0, 1]).ravel())
    return {
        "accuracy": accuracy_score(y, predicted),
        "precision": precision, "recall": recall, "f1": f1,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "cost_inr": MISSED_COST * fn + OFFER_COST * fp,
    }


def fit_default_models(train, validation):
    y_train, y_val = train["churned"], validation["churned"]
    x_train, x_val = train[FEATURES], validation[FEATURES]
    comparison = {"majority": metrics(y_val, np.zeros(len(y_val), dtype=int))}
    estimators = {
        "logistic": LogisticRegression(max_iter=1000),
        "tree": DecisionTreeClassifier(random_state=SEED),
        "forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
    }
    for name, estimator in estimators.items():
        model = classifier(estimator).fit(x_train, y_train)
        comparison[name] = metrics(y_val, model.predict(x_val))
        comparison[name]["train_accuracy"] = model.score(x_train, y_train)

    preprocess = model.named_steps["preprocess"]
    numeric = preprocess.named_transformers_["num"]
    transformed = preprocess.transform(x_train)
    assert np.isfinite(transformed).all()
    statistics = {
        "feature_count": transformed.shape[1],
        "median_age": numeric.named_steps["simpleimputer"].statistics_[NUMERIC.index("age")],
        "mean_tenure": numeric.named_steps["standardscaler"].mean_[NUMERIC.index("tenure_months")],
    }

    expanded = FEATURES + LEAKAGE
    leaky = classifier(RandomForestClassifier(n_estimators=100, random_state=SEED), leakage=True)
    leaky.fit(train[expanded], y_train)
    comparison["leaky_forest"] = metrics(y_val, leaky.predict(validation[expanded]))

    depth_sweep = []
    for depth in range(1, 11):
        tree = classifier(DecisionTreeClassifier(max_depth=depth, random_state=SEED)).fit(x_train, y_train)
        depth_sweep.append({
            "depth": depth, "train_accuracy": tree.score(x_train, y_train),
            "validation_f1": metrics(y_val, tree.predict(x_val))["f1"],
        })
    return comparison, statistics, depth_sweep


def tune_models(train, validation):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    spaces = {
        "logistic": (LogisticRegression(max_iter=1000), {"model__C": [0.01, 0.1, 1, 10, 100]}),
        "forest": (RandomForestClassifier(random_state=SEED), {
            "model__n_estimators": [50, 100, 150],
            "model__max_depth": [3, 4, 5, 6, 8],
            "model__max_features": [3, 4, 5],
        }),
    }
    trained, findings = {}, {}
    for name, (estimator, grid) in spaces.items():
        search = GridSearchCV(classifier(estimator), grid, scoring="f1", cv=folds, n_jobs=4)
        search.fit(train[FEATURES], train["churned"])
        model = search.best_estimator_
        trained[name] = model
        p = model.predict_proba(validation[FEATURES])[:, 1]
        curve = [
            {"threshold": threshold, "cost_inr": metrics(validation["churned"], p >= threshold)["cost_inr"]}
            for threshold in THRESHOLDS
        ]
        best = min(curve, key=lambda point: (point["cost_inr"], point["threshold"]))
        findings[name] = {
            "parameters": search.best_params_,
            "combinations": len(search.cv_results_["params"]),
            "fold_fits": len(search.cv_results_["params"]) * search.n_splits_,
            "cv_f1": search.best_score_,
            "cv_std": search.cv_results_["std_test_score"][search.best_index_],
            "validation_curve": curve, "chosen_threshold": best["threshold"],
            "validation_cost": best["cost_inr"],
        }
    return trained, findings


def main():
    data = read_modelling_table()
    work, test = train_test_split(data, test_size=0.2, stratify=data["churned"], random_state=SEED)
    train, validation = train_test_split(
        work, test_size=0.25, stratify=work["churned"], random_state=SEED,
    )
    comparison, preprocessing, depths = fit_default_models(train, validation)
    trained, tuning = tune_models(train, validation)
    selected = min(tuning, key=lambda name: tuning[name]["validation_cost"])

    scores = {}
    for name, model in trained.items():
        scores[name] = model.predict_proba(test[FEATURES])[:, 1]
        tuning[name]["test"] = metrics(test["churned"], scores[name] >= tuning[name]["chosen_threshold"])

    forest = trained["forest"]
    importance = pd.Series(
        forest.named_steps["model"].feature_importances_,
        index=forest.named_steps["preprocess"].get_feature_names_out(),
    ).nlargest(5)
    logistic = trained["logistic"]
    coefficients = pd.Series(
        logistic.named_steps["model"].coef_[0],
        index=logistic.named_steps["preprocess"].get_feature_names_out(),
    ).loc[["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m"]]

    OUTPUTS.mkdir(exist_ok=True)
    model_path = OUTPUTS / "churn_model.joblib"
    joblib.dump(trained[selected], model_path, compress=3)
    loaded = joblib.load(model_path)
    np.testing.assert_array_equal(loaded.predict_proba(test[FEATURES])[:, 1], scores[selected])
    threshold = tuning[selected]["chosen_threshold"]
    test_scores = test[["subscriber_id", "churned"]].assign(churn_probability=scores[selected])
    test_scores[["subscriber_id", "churn_probability", "churned"]].to_csv(
        OUTPUTS / "test_scores.csv", index=False,
    )
    print(json.dumps({
        "churners": int(data["churned"].sum()),
        "recency_missing": int(data["recency_days"].isna().sum()),
        "splits": {name: [len(frame), int(frame["churned"].sum())] for name, frame in
                   [("train", train), ("validation", validation), ("test", test)]},
        "preprocessing": preprocessing | {"full_tenure_mean": data["tenure_months"].mean()},
        "default_models": comparison, "tree_depth_sweep": depths, "tuned_models": tuning,
        "selected": selected, "threshold": threshold,
        "no_action_test_cost": MISSED_COST * int(test["churned"].sum()),
        "offer_everybody_test_cost": OFFER_COST * int(test["churned"].eq(0).sum()),
        "feature_importance": importance.to_dict(), "logistic_coefficients": coefficients.to_dict(),
        "reload_equal": True,
    }, indent=2))


if __name__ == "__main__":
    main()
