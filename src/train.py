import argparse
import re
import tempfile
import unicodedata
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, cross_val_score, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src.config import (
    CADENCE_ORDER,
    DATASET_PATH,
    HIGH_CARD_CAT,
    LOW_CARD_CAT,
    META_COLS,
    MODEL_PATH,
    SEED,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)
MLFLOW_EXPERIMENT = "chess-elo-prediction"


def split_dataset(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    feature_cols = [c for c in df.columns if c not in META_COLS]
    X = df[feature_cols]
    y = df["target_elo"].values
    groups = df["player_name"].values

    train_idx, test_idx = next(GroupShuffleSplit(test_size=test_size, random_state=seed).split(X, y, groups))

    return (
        X.iloc[train_idx],
        X.iloc[test_idx],
        y[train_idx],
        y[test_idx],
        groups[train_idx],
        feature_cols,
    )


ELO_BINS = [0, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 3500]
ELO_LABELS = ["<1000", "1000-1200", "1200-1400", "1400-1600", "1600-1800", "1800-2000", "2000-2200", "2200+"]

MODEL_LABELS = {
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "ensemble": "Voting (XGB+LGB+CB)",
}


def suggest_params(trial: optuna.Trial, model_type: str) -> dict:
    if model_type == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 300, 1500),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 9),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 15.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        }
    if model_type == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 300, 1500),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 15.0, log=True),
        }
    if model_type == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 400, 1400),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.1, 5.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
        }
    
    raise ValueError(f"Modèle non supporté : {model_type}")


def build_estimator(model_type: str, params: dict, seed: int = SEED):
    if model_type == "xgboost":
        return xgb.XGBRegressor(**params, tree_method="hist", random_state=seed, n_jobs=-1)
    if model_type == "lightgbm":
        return lgb.LGBMRegressor(**params, subsample_freq=1, random_state=seed, verbose=-1, n_jobs=-1)
    if model_type == "catboost":
        return CatBoostRegressor(**params, random_seed=seed, verbose=0, thread_count=-1)
    
    raise ValueError(f"Modèle non supporté : {model_type}")


def compute_elo_weights(
    y: np.ndarray,
    alpha: float = 0.5,
    clip_range: tuple[float, float] = (0.5, 2.5),
) -> np.ndarray:
    """Calcule des poids doux (1 / n^alpha) par tranche d'Elo, normalisés à moyenne 1."""
    if alpha <= 0.0:
        return np.ones(len(y), dtype=float)
    band_ids = pd.cut(y, bins=ELO_BINS, labels=False, right=False)
    counts = pd.Series(band_ids).value_counts()
    raw = np.array([1.0 / (counts[b] ** alpha) for b in band_ids], dtype=float)
    weights = raw / raw.mean()
    return np.clip(weights, clip_range[0], clip_range[1])


def build_preprocessor(feature_cols: list[str], scale: bool = False, seed: int = SEED) -> ColumnTransformer:
    num_cols = [c for c in feature_cols if c not in LOW_CARD_CAT + HIGH_CARD_CAT]
    if scale:
        num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    else:
        num_pipe = SimpleImputer(strategy="median")

    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        (
            "cat_low",
            make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            LOW_CARD_CAT,
        ),
        (
            "cat_high",
            make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                TargetEncoder(
                    target_type="continuous",
                    cv=KFold(n_splits=5, shuffle=True, random_state=seed),
                ),
            ),
            HIGH_CARD_CAT,
        ),
    ])


def compare_models_cv(
    X_train,
    y_train,
    groups_train,
    feature_cols: list[str],
    sample_weight: np.ndarray | None = None,
    seed: int = SEED,
) -> pd.DataFrame:
    cv = GroupKFold(n_splits=5)

    default_voting = VotingRegressor(
        estimators=[
            ("xgboost", xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=seed, n_jobs=-1)),
            ("lightgbm", lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1, n_jobs=-1)),
            ("catboost", CatBoostRegressor(iterations=600, learning_rate=0.06, depth=6, random_seed=seed, verbose=0, thread_count=-1)),   
        ]
    )

    models = {
        "Baseline": (DummyRegressor(strategy="mean"), False),
        "Ridge": (Ridge(alpha=10.0, random_state=seed), True),
        "XGBoost": (xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=seed, n_jobs=-1), False),
        "LightGBM": (lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1, n_jobs=-1), False),
        "CatBoost": (CatBoostRegressor(iterations=600, learning_rate=0.06, depth=6, random_seed=seed, verbose=0, thread_count=-1), False),
        "Voting (XGB+LGB+CB)": (default_voting, False),
    }

    results = []
    for name, (est, scale) in models.items():
        pipe = Pipeline([("prep", build_preprocessor(feature_cols, scale=scale, seed=seed)), ("model", est)])
        fit_params = (
            {"model__sample_weight": sample_weight}
            if (sample_weight is not None and name != "Baseline")
            else None
        )
        sc = cross_validate(
            pipe, X_train, y_train, cv=cv, groups=groups_train,
            scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"),
            params=fit_params,
        )
        mae = float(-sc["test_neg_mean_absolute_error"].mean())
        rmse = float(-sc["test_neg_root_mean_squared_error"].mean())
        r2 = float(sc["test_r2"].mean())

        with mlflow.start_run(run_name=f"cv_{name}"):
            mlflow.set_tag("stage", "cv_benchmark")
            mlflow.log_params({
                "model": name,
                "scaled": scale,
                "weighted": fit_params is not None,
                "cv_folds": 5,
                "seed": seed,
            })
            mlflow.log_metrics({"cv_mae": mae, "cv_rmse": rmse, "cv_r2": r2})

        results.append({"Modèle": name, "MAE (CV)": mae, "RMSE (CV)": rmse, "R² (CV)": r2})

    return pd.DataFrame(results).sort_values("MAE (CV)").reset_index(drop=True)


def optimize_model(
    X_train,
    y_train,
    groups_train,
    feature_cols: list[str],
    model_type: str = "catboost",
    n_trials: int = 25,
    sample_weight: np.ndarray | None = None,
    seed: int = SEED,
    show_progress_bar: bool = True,
):
    cv = GroupKFold(n_splits=5)

    with mlflow.start_run(run_name=f"optuna_{model_type}"):
        mlflow.set_tag("stage", "optuna_tuning")
        mlflow.log_params({
            "model_type": model_type,
            "n_trials": n_trials,
            "cv_folds": 5,
            "weighted": sample_weight is not None,
            "seed": seed,
        })

        def objective(trial):
            params = suggest_params(trial, model_type)
            est = build_estimator(model_type, params, seed=seed)
            pipe = Pipeline([("prep", build_preprocessor(feature_cols, seed=seed)), ("model", est)])
            fit_params = {"model__sample_weight": sample_weight} if sample_weight is not None else None
            mae = float(
                -cross_val_score(
                    pipe, X_train, y_train, cv=cv, groups=groups_train,
                    scoring="neg_mean_absolute_error", params=fit_params,
                ).mean()
            )

            with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                mlflow.set_tag("stage", "optuna_trial")
                mlflow.log_params({"model_type": model_type, **params})
                mlflow.log_metric("cv_mae", mae)

            return mae

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=show_progress_bar)

        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_cv_mae", float(study.best_value))

    return study


def build_ensemble_from_models(
    model_paths: list[str],
    weights: list[float] | None = None,
) -> VotingRegressor:
    """Construit un VotingRegressor non entraîné à partir des hyperparamètres de modèles sauvegardés."""
    estimators = []
    for idx, path in enumerate(model_paths):
        loaded_pipe = joblib.load(path)
        est = clone(loaded_pipe.named_steps["model"])
        estimators.append((f"m{idx}_{Path(path).stem}", est))
    return VotingRegressor(estimators=estimators, weights=weights)


def evaluate_on_test(
    X_train,
    y_train,
    X_test,
    y_test,
    feature_cols: list[str],
    best_params: dict | None = None,
    model_type: str = "catboost",
    estimator=None,
    sample_weight: np.ndarray | None = None,
    seed: int = SEED,
):
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
    y_pred_base = baseline.predict(X_test)

    fit_kwargs = {"model__sample_weight": sample_weight} if sample_weight is not None else {}
    est = estimator if estimator is not None else build_estimator(model_type, best_params or {}, seed=seed)
    best_pipeline = Pipeline([
        ("prep", build_preprocessor(feature_cols, seed=seed)),
        ("model", est),
    ]).fit(X_train, y_train, **fit_kwargs)

    y_pred = best_pipeline.predict(X_test)
    model_label = MODEL_LABELS[model_type]

    metrics_df = pd.DataFrame({
        "Modèle": [f"{model_label} (Optimisé)", "Baseline"],
        "MAE": [mean_absolute_error(y_test, y_pred), mean_absolute_error(y_test, y_pred_base)],
        "RMSE": [root_mean_squared_error(y_test, y_pred), root_mean_squared_error(y_test, y_pred_base)],
        "R²": [r2_score(y_test, y_pred), r2_score(y_test, y_pred_base)],
    })

    eval_df = X_test.assign(
        time_category=pd.Categorical(X_test["time_category"], categories=CADENCE_ORDER, ordered=True),
        real_elo=y_test,
        pred_elo=y_pred,
        error=y_pred - y_test,
        abs_error=np.abs(y_pred - y_test),
        elo_band=pd.cut(y_test, bins=ELO_BINS, labels=ELO_LABELS, right=False),
    )
    return best_pipeline, metrics_df, eval_df


def train_and_save_final_model(
    df: pd.DataFrame,
    best_pipeline: Pipeline,
    feature_cols: list[str],
    model_path: Path | str = MODEL_PATH,
    weight_alpha: float = 0.0,
) -> Pipeline:
    y_all = df["target_elo"].values
    fit_kwargs = (
        {"model__sample_weight": compute_elo_weights(y_all, alpha=weight_alpha)}
        if weight_alpha > 0
        else {}
    )
    final_pipeline = clone(best_pipeline).fit(df[feature_cols], y_all, **fit_kwargs)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, model_path)
    return final_pipeline


def print_error_breakdowns(eval_df: pd.DataFrame, model_label: str = "CatBoost") -> tuple[pd.DataFrame, pd.DataFrame]:
    mae_cadence = (
        eval_df.groupby("time_category", observed=True)
        .agg(Profils=("abs_error", "size"), MAE=("abs_error", "mean"))
        .reset_index()
        .rename(columns={"time_category": "Cadence", "MAE": "MAE (Elo)"})
    )

    mae_elo = (
        eval_df.groupby("elo_band", observed=True)
        .agg(Profils=("abs_error", "size"), MAE=("abs_error", "mean"))
        .reset_index()
        .rename(columns={"elo_band": "Tranche Elo", "MAE": "MAE (Elo)"})
    )

    print(f"\nMAE {model_label} par cadence (jeu de test) :")
    print(mae_cadence.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    print(f"\nMAE {model_label} par tranche d'Elo (jeu de test) :")
    print(mae_elo.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    return mae_cadence, mae_elo


def main(
    n_trials: int = 25,
    skip_cv: bool = False,
    dataset_path: Path | str = DATASET_PATH,
    model_path: Path | str = MODEL_PATH,
    weight_alpha: float = 0.5,
    model_type: str = "catboost",
    ensemble_models: list[str] | None = None,
    ensemble_weights: list[float] | None = None,
):
    np.random.seed(SEED)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    model_label = MODEL_LABELS[model_type]

    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {dataset_path}. Lancez d'abord `python -m src.data_loader`."
        )
    df = pd.read_parquet(dataset_path)
    X_train, X_test, y_train, y_test, groups_train, feature_cols = split_dataset(df)

    print(f"Dataset chargé : {len(df)} profils ({len(X_train)} train / {len(X_test)} test)")

    w_train = compute_elo_weights(y_train, alpha=weight_alpha) if weight_alpha > 0 else None
    if w_train is not None:
        print(f"Pondération Elo active (alpha={weight_alpha}) : poids min={w_train.min():.2f}, max={w_train.max():.2f}")

    cv_df = None
    if not skip_cv:
        cv_df = compare_models_cv(X_train, y_train, groups_train, feature_cols, sample_weight=w_train)
        print("\nComparaison des modèles (CV 5 folds) :")
        print(cv_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    if model_type == "ensemble":
        if not ensemble_models or len(ensemble_models) < 2:
            raise ValueError("Spécifiez au moins 2 fichiers .joblib avec --ensemble-models.")
        ensemble_est = build_ensemble_from_models(ensemble_models, weights=ensemble_weights)
        cv = GroupKFold(n_splits=5)
        ens_pipe_cv = Pipeline([
            ("prep", build_preprocessor(feature_cols, seed=SEED)),
            ("model", ensemble_est),
        ])
        fit_params = {"model__sample_weight": w_train} if w_train is not None else None
        best_cv_mae = float(
            -cross_val_score(
                ens_pipe_cv, X_train, y_train, cv=cv, groups=groups_train,
                scoring="neg_mean_absolute_error", params=fit_params,
            ).mean()
        )
        best_params = {
            "ensemble_models": ",".join(Path(p).name for p in ensemble_models),
            "ensemble_weights": str(ensemble_weights or "equal"),
        }
        print(f"\nMAE {model_label} (CV 5 folds) : {best_cv_mae:.2f} Elo")

        best_pipeline, metrics_df, eval_df = evaluate_on_test(
            X_train, y_train, X_test, y_test, feature_cols,
            model_type="ensemble", estimator=ensemble_est, sample_weight=w_train,
        )
    else:
        study = optimize_model(
            X_train, y_train, groups_train, feature_cols,
            model_type=model_type, n_trials=n_trials, sample_weight=w_train,
        )
        best_cv_mae = float(study.best_value)
        best_params = study.best_params
        print(f"\nMeilleur MAE Optuna {model_label} (CV) : {best_cv_mae:.1f} Elo")
        print("Meilleurs hyperparamètres :", best_params)

        best_pipeline, metrics_df, eval_df = evaluate_on_test(
            X_train, y_train, X_test, y_test, feature_cols,
            best_params=best_params, model_type=model_type, sample_weight=w_train,
        )

    print("\nPerformances sur le jeu de test :")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    mae_cadence, mae_elo = print_error_breakdowns(eval_df, model_label=model_label)

    final_pipeline = train_and_save_final_model(
        df, best_pipeline, feature_cols,
        model_path=model_path, weight_alpha=weight_alpha,
    )

    with mlflow.start_run(run_name=f"{model_type}_final"):
        mlflow.set_tag("stage", "final_model")
        mlflow.log_params({
            "model_type": model_type,
            **best_params,
            "weight_alpha": weight_alpha,
            "dataset": dataset_path.name,
            "seed": SEED,
            "n_profiles": len(df),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_features": len(feature_cols),
        })

        opt_row = metrics_df.loc[metrics_df["Modèle"] == f"{model_label} (Optimisé)"].iloc[0]
        base_row = metrics_df.loc[metrics_df["Modèle"] == "Baseline"].iloc[0]
        mlflow.log_metrics({
            "best_cv_mae": best_cv_mae,
            "test_mae": float(opt_row["MAE"]),
            "test_rmse": float(opt_row["RMSE"]),
            "test_r2": float(opt_row["R²"]),
            "baseline_test_mae": float(base_row["MAE"]),
        })
        for _, row in mae_cadence.iterrows():
            cad_key = re.sub(r"[^a-zA-Z0-9_-]", "_", str(row["Cadence"]).lower())
            mlflow.log_metric(f"test_mae_{cad_key}", float(row["MAE (Elo)"]))

        mlflow.log_dict(
            {
                "model_type": model_type,
                "features": feature_cols,
                "best_params": best_params,
                "weight_alpha": weight_alpha,
            },
            "model_metadata.json",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            reports = [
                ("mae_by_cadence.csv", mae_cadence),
                ("mae_by_elo_band.csv", mae_elo),
            ]
            if cv_df is not None:
                reports.append(("cv_comparison.csv", cv_df))
            for filename, report_df in reports:
                path = tmp / filename
                csv_df = report_df.copy()
                csv_df.columns = [
                    unicodedata.normalize("NFKD", str(c).replace("²", "2"))
                    .encode("ascii", "ignore")
                    .decode("ascii")
                    for c in csv_df.columns
                ]
                csv_df.to_csv(path, index=False, encoding="utf-8-sig")
                mlflow.log_artifact(str(path), artifact_path="reports")

        sample_X = df[feature_cols].head(5)
        signature = infer_signature(sample_X, final_pipeline.predict(sample_X))
        mlflow.sklearn.log_model(
            sk_model=final_pipeline,
            name=f"{model_type}_pipeline",
            signature=signature,
            serialization_format="cloudpickle",
        )

    print(f"\nModèle final sauvegardé dans : {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement du modèle de prédiction Elo Lichess.")
    parser.add_argument("--n-trials", type=int, default=25, help="Nombre d'essais Optuna (défaut : 25)")
    parser.add_argument("--skip-cv", action="store_true", help="Ignore la comparaison CV des 5 modèles")
    parser.add_argument("--dataset", default=str(DATASET_PATH), help="Chemin du dataset .parquet")
    parser.add_argument("--model", default=str(MODEL_PATH), help="Chemin de sortie du modèle .joblib")
    parser.add_argument(
        "--weight-alpha",
        type=float,
        default=0.5,
        help="Exposant de pondération douce par tranche d'Elo (0 = désactivé, défaut : 0.5)",
    )
    parser.add_argument(
        "--model-type",
        choices=list(MODEL_LABELS.keys()),
        default="catboost",
        help="Famille de modèle à optimiser avec Optuna (défaut : catboost)",
    )
    parser.add_argument(
        "--ensemble-models",
        nargs="+",
        default=None,
        help="Chemins des .joblib à combiner quand --model-type ensemble",
    )
    parser.add_argument(
        "--ensemble-weights",
        nargs="+",
        type=float,
        default=None,
        help="Poids optionnels pour l'ensemble (défaut : équipondérés 1/3 chacun)",
    )
    args = parser.parse_args()
    main(
        n_trials=args.n_trials,
        skip_cv=args.skip_cv,
        dataset_path=args.dataset,
        model_path=args.model,
        weight_alpha=args.weight_alpha,
        model_type=args.model_type,
        ensemble_models=args.ensemble_models,
        ensemble_weights=args.ensemble_weights,
    )