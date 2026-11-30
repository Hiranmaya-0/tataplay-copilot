"""Profile behavioural segments, model continuing spend and rank revenue at risk."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
OUTPUTS = Path("outputs")
K = 4
SEGMENT_FEATURES = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
VIEWING_FEATURES = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
SPEND_FEATURES = ["monthly_recharge_inr", "tenure_months", *VIEWING_FEATURES, "support_calls_90d"]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def cluster_subscribers(subscribers):
    scaler = StandardScaler().fit(subscribers[SEGMENT_FEATURES])
    scaled = scaler.transform(subscribers[SEGMENT_FEATURES])
    diagnostics = []
    models = {}
    for k in range(2, 9):
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(scaled)
        models[k] = model
        diagnostics.append({"k": k, "inertia": model.inertia_, "silhouette": silhouette_score(scaled, model.labels_)})

    model = models[K]
    labelled = subscribers.assign(segment_id=model.labels_)
    profile = labelled.groupby("segment_id").agg(
        size=("subscriber_id", "size"), tenure=("tenure_months", "mean"),
        hours=("hours_watched_per_week", "mean"), spend=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )
    premium = profile["spend"].idxmax()
    at_risk = profile["churn_rate"].idxmax()
    other_segments = profile.drop(index=[premium, at_risk]).sort_values("spend")
    names = {premium: "Premium", at_risk: "At-Risk"}
    names.update(zip(other_segments.index, ["Budget Regulars", "Established Viewers"], strict=True))
    profile["segment_name"] = profile.index.map(names)
    labelled["segment_name"] = labelled["segment_id"].map(names)

    newcomer = pd.DataFrame([[4, 15, 520]], columns=SEGMENT_FEATURES)
    newcomer_scaled = scaler.transform(newcomer)
    distances = np.linalg.norm(model.cluster_centers_ - newcomer_scaled[0], axis=1)
    nearest = int(np.argmin(distances))
    assert nearest == model.predict(newcomer_scaled)[0]
    joblib.dump({"scaler": scaler, "kmeans": model, "segment_names": names},
                OUTPUTS / "segment_model.joblib", compress=3)
    return labelled[["subscriber_id", "segment_id", "segment_name"]], {
        "k_diagnostics": diagnostics, "chosen_k": K,
        "profile": profile.reset_index().to_dict("records"),
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
        "new_scaled": newcomer_scaled[0].tolist(),
        "centroids": model.cluster_centers_.tolist(), "distances": distances.tolist(),
        "new_segment": names[nearest], "predicted_id": nearest,
    }


def fit_spend_models(subscribers):
    continuing = subscribers.loc[subscribers["churned"].eq(0)]
    x_train, x_test, y_train, y_test = train_test_split(
        continuing[SPEND_FEATURES], continuing["next_cycle_recharge_inr"],
        test_size=0.2, random_state=SEED,
    )
    estimators = {"linear": LinearRegression(), "ridge": Ridge(), "lasso": Lasso(max_iter=10000)}
    models, results = {}, {}
    for name, estimator in estimators.items():
        pipeline = make_pipeline(StandardScaler(), estimator)
        if name == "linear":
            cv_r2 = cross_val_score(pipeline, x_train, y_train, cv=5, scoring="r2").mean()
            model, alpha = pipeline.fit(x_train, y_train), None
        else:
            search = GridSearchCV(pipeline, {f"{name}__alpha": ALPHAS}, cv=5, scoring="r2")
            search.fit(x_train, y_train)
            model, cv_r2 = search.best_estimator_, search.best_score_
            alpha = search.best_params_[f"{name}__alpha"]
        predictions = model.predict(x_test)
        models[name] = model
        results[name] = {
            "alpha": alpha, "cv_r2": cv_r2, "test_r2": r2_score(y_test, predictions),
            "mae": mean_absolute_error(y_test, predictions), "rmse": root_mean_squared_error(y_test, predictions),
        }
        model_path = OUTPUTS / f"spend_{name}.joblib"
        joblib.dump(model, model_path, compress=3)
        np.testing.assert_array_equal(joblib.load(model_path).predict(x_test), predictions)

    coefficients = dict(zip(SPEND_FEATURES, models["lasso"].named_steps["lasso"].coef_, strict=True))
    stability = {"linear": [], "ridge_alpha_30": []}
    hours_index = SPEND_FEATURES.index("hours_watched_per_week")
    for seed in range(5):
        sample = x_train.sample(frac=0.8, random_state=seed)
        linear = make_pipeline(StandardScaler(), LinearRegression()).fit(sample, y_train.loc[sample.index])
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=30)).fit(sample, y_train.loc[sample.index])
        stability["linear"].append(linear.named_steps["linearregression"].coef_[hours_index])
        stability["ridge_alpha_30"].append(ridge.named_steps["ridge"].coef_[hours_index])
    return models["ridge"], {
        "train_rows": len(x_train), "test_rows": len(x_test), "results": results,
        "lasso_coefficients": coefficients,
        "lasso_zeros": [name for name, coef in coefficients.items() if coef == 0],
        "coefficient_samples": stability,
        "coefficient_population_std": {name: np.std(values, ddof=0) for name, values in stability.items()},
    }


def main():
    OUTPUTS.mkdir(exist_ok=True)
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    segments, cluster_report = cluster_subscribers(subscribers)
    segments.to_csv(OUTPUTS / "segments.csv", index=False)

    correlation = subscribers[VIEWING_FEATURES].corr()
    strong_pairs = [
        [left, right, correlation.loc[left, right]]
        for index, left in enumerate(VIEWING_FEATURES)
        for right in VIEWING_FEATURES[index + 1:] if abs(correlation.loc[left, right]) > 0.9
    ]
    ridge, spend_report = fit_spend_models(subscribers)
    scores = pd.read_csv(OUTPUTS / "test_scores.csv")
    scored = scores.merge(subscribers[["subscriber_id", *SPEND_FEATURES]], on="subscriber_id", validate="one_to_one")
    scored = scored.merge(segments[["subscriber_id", "segment_name"]], on="subscriber_id", validate="one_to_one")
    scored["predicted_next_recharge_inr"] = ridge.predict(scored[SPEND_FEATURES])
    scored["revenue_at_risk_inr"] = scored["churn_probability"] * scored["predicted_next_recharge_inr"]
    columns = [
        "subscriber_id", "churn_probability", "predicted_next_recharge_inr",
        "revenue_at_risk_inr", "segment_name", "churned",
    ]
    priority = scored.sort_values(["revenue_at_risk_inr", "subscriber_id"], ascending=[False, True]).head(15)
    priority[columns].to_csv(OUTPUTS / "retention_priority.csv", index=False)
    print(json.dumps({
        **cluster_report, "correlations": correlation.to_dict(), "strong_pairs": strong_pairs,
        "spend": spend_report, "priority_rows": len(priority),
        "priority_sum_inr": priority["revenue_at_risk_inr"].sum(),
        "priority_churned": int(priority["churned"].sum()),
    }, indent=2))


if __name__ == "__main__":
    main()
