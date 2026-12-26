import argparse
import re
import tempfile
import unicodedata
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold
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

ELO_BINS = [0, 1000, 1200, 1400, 1600, 1800, 2000, 2200, np.inf]
ELO_LABELS = ["<1000", "1000-1200", "1200-1400", "1400-1600", "1600-1800", "1800-2000", "2000-2200", "2200+"]

MODEL_LABELS = {
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "ensemble": "Voting (XGB+LGB+CB)",
}


def build_strat_labels(
    y: np.ndarray,
    cadences: pd.Series | np.ndarray,
    n_splits: int = 5,
) -> np.ndarray:
    """Construit les étiquettes de stratification (cadence x tranche Elo) avec repli sur tranche Elo."""
    elo_arr = np.asarray(pd.cut(y, bins=ELO_BINS, labels=ELO_LABELS, right=False).astype(str), dtype=str)
    cad_arr = pd.Series(np.asarray(cadences, dtype=object)).fillna("missing").astype(str).to_numpy()
    combo = np.array([f"{c}_{e}" for c, e in zip(cad_arr, elo_arr)], dtype=str)
    counts = pd.Series(combo).value_counts()
    rare = counts[counts < n_splits].index
    return np.where(pd.Series(combo).isin(rare).to_numpy(), elo_arr, combo)


def split_dataset(df: pd.DataFrame, n_splits: int = 5, seed: int = SEED):
    feature_cols = [c for c in df.columns if c not in META_COLS]
    X = df[feature_cols]
    y = df["target_elo"].values
    groups = df["player_name"].values
    strat_labels = build_strat_labels(y, df["time_category"], n_splits=n_splits)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(X, strat_labels, groups))

    return (
        X.iloc[train_idx],
        X.iloc[test_idx],
        y[train_idx],
        y[test_idx],
        groups[train_idx],
        strat_labels[train_idx],
        feature_cols,
    )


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


def compute_sample_weights(
    y: np.ndarray,
    cadences: pd.Series | np.ndarray | None = None,
    elo_alpha: float = 0.5,
    cadence_alpha: float = 0.0,
    clip_range: tuple[float, float] = (0.5, 2.5),
) -> np.ndarray | None:
    """Calcule des poids doux (1 / n^alpha) par tranche d'Elo et/ou cadence, normalisés à moyenne 1."""
    if elo_alpha <= 0.0 and cadence_alpha <= 0.0:
        return None
    weights = np.ones(len(y), dtype=float)
    if elo_alpha > 0.0:
        band_ids = pd.Series(pd.cut(y, bins=ELO_BINS, labels=False, right=False))
        counts = band_ids.value_counts()
        w_elo = (1.0 / (band_ids.map(counts) ** elo_alpha)).to_numpy(dtype=float)
        weights *= w_elo / w_elo.mean()
    if cadence_alpha > 0.0 and cadences is not None:
        cad_s = pd.Series(np.asarray(cadences, dtype=object)).fillna("__missing__")
        cad_counts = cad_s.value_counts()
        w_cad = (1.0 / (cad_s.map(cad_counts) ** cadence_alpha)).to_numpy(dtype=float)
        weights *= w_cad / w_cad.mean()
    weights = weights / weights.mean()
    weights = np.clip(weights, clip_range[0], clip_range[1])
    return weights / weights.mean()


def make_group_target_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Précalcule des splits GroupKFold réutilisables pour TargetEncoder (sans fuite par joueur)."""
    return list(GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y, groups))


def prepare_cv_folds(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    strat_labels: np.ndarray,
    elo_alpha: float = 0.5,
    cadence_alpha: float = 0.0,
    n_splits: int = 5,
    seed: int = SEED,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, list[tuple[np.ndarray, np.ndarray]]]]:
    """Précalcule les plis StratifiedGroupKFold, les poids intra-pli et les splits TargetEncoder."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for tr_idx, va_idx in cv.split(X, strat_labels, groups):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        w_tr = compute_sample_weights(y_tr, X_tr["time_category"], elo_alpha, cadence_alpha)
        w_va = compute_sample_weights(y_va, X_va["time_category"], elo_alpha, cadence_alpha)
        target_cv = make_group_target_cv(X_tr, y_tr, groups[tr_idx], n_splits=n_splits, seed=seed)
        folds.append((tr_idx, va_idx, w_tr, w_va, target_cv))
    return folds


def build_preprocessor(
    feature_cols: list[str],
    scale: bool = False,
    target_cv=None,
    seed: int = SEED,
) -> ColumnTransformer:
    num_cols = [c for c in feature_cols if c not in LOW_CARD_CAT + HIGH_CARD_CAT]
    if scale:
        num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    else:
        num_pipe = SimpleImputer(strategy="median")

    te_cv = target_cv if target_cv is not None else KFold(n_splits=5, shuffle=True, random_state=seed)

    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        (
            "cat_low",
            make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
            LOW_CARD_CAT,
        ),
        (
            "cat_high",
            make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                TargetEncoder(target_type="continuous", cv=te_cv),
            ),
            HIGH_CARD_CAT,
        ),
    ])


def run_group_cv(
    est,
    X: pd.DataFrame,
    y: np.ndarray,
    cv_folds: list,
    feature_cols: list[str],
    scale: bool = False,
    use_sample_weight: bool = True,
    seed: int = SEED,
) -> dict[str, float]:
    """Exécute la validation croisée sur les plis précalculés et retourne les métriques brutes et pondérées."""
    maes, rmses, r2s = [], [], []
    w_maes, w_rmses, w_r2s = [], [], []

    for tr_idx, va_idx, w_tr, w_va, target_cv in cv_folds:
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        pipe = Pipeline([
            ("prep", build_preprocessor(feature_cols, scale=scale, target_cv=target_cv, seed=seed)),
            ("model", clone(est)),
        ])
        fit_kwargs = {"model__sample_weight": w_tr} if (use_sample_weight and w_tr is not None) else {}
        pipe.fit(X_tr, y_tr, **fit_kwargs)
        y_pred = pipe.predict(X_va)

        maes.append(mean_absolute_error(y_va, y_pred))
        rmses.append(root_mean_squared_error(y_va, y_pred))
        r2s.append(r2_score(y_va, y_pred))

        if w_va is not None:
            w_maes.append(mean_absolute_error(y_va, y_pred, sample_weight=w_va))
            w_rmses.append(root_mean_squared_error(y_va, y_pred, sample_weight=w_va))
            w_r2s.append(r2_score(y_va, y_pred, sample_weight=w_va))

    return {
        "mae": float(np.mean(maes)),
        "rmse": float(np.mean(rmses)),
        "r2": float(np.mean(r2s)),
        "w_mae": float(np.mean(w_maes)) if w_maes else float(np.mean(maes)),
        "w_rmse": float(np.mean(w_rmses)) if w_rmses else float(np.mean(rmses)),
        "w_r2": float(np.mean(w_r2s)) if w_r2s else float(np.mean(r2s)),
    }


def compare_models_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_folds: list,
    feature_cols: list[str],
    elo_alpha: float = 0.5,
    cadence_alpha: float = 0.0,
    seed: int = SEED,
) -> pd.DataFrame:
    has_weights = elo_alpha > 0.0 or cadence_alpha > 0.0

    default_voting = VotingRegressor(
        estimators=[
            ("xgboost", xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=seed, n_jobs=-1)),
            ("lightgbm", lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1, n_jobs=-1)),
            ("catboost", CatBoostRegressor(iterations=600, learning_rate=0.06, depth=6, random_seed=seed, verbose=0, thread_count=-1)),
        ]
    )

    models = {
        "Baseline": (DummyRegressor(strategy="mean"), False, False),
        "Ridge": (Ridge(alpha=10.0, random_state=seed), True, has_weights),
        "XGBoost": (xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=seed, n_jobs=-1), False, has_weights),
        "LightGBM": (lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1, n_jobs=-1), False, has_weights),
        "CatBoost": (CatBoostRegressor(iterations=600, learning_rate=0.06, depth=6, random_seed=seed, verbose=0, thread_count=-1), False, has_weights),
        "Voting (XGB+LGB+CB)": (default_voting, False, has_weights),
    }
    if has_weights:
        models["Baseline (pondérée)"] = (DummyRegressor(strategy="mean"), False, True)

    results = []
    for name, (est, scale, use_w) in models.items():
        res = run_group_cv(
            est,
            X_train,
            y_train,
            cv_folds,
            feature_cols,
            scale=scale,
            use_sample_weight=use_w,
            seed=seed,
        )

        with mlflow.start_run(run_name=f"cv_{name}"):
            mlflow.set_tag("stage", "cv_benchmark")
            mlflow.log_params({
                "model": name,
                "scaled": scale,
                "weighted": use_w,
                "elo_weight_alpha": elo_alpha,
                "cadence_weight_alpha": cadence_alpha,
                "cv_folds": len(cv_folds),
                "seed": seed,
            })
            metrics_to_log = {
                "cv_mae": res["mae"],
                "cv_rmse": res["rmse"],
                "cv_r2": res["r2"],
            }
            if has_weights:
                metrics_to_log.update({
                    "cv_mae_weighted": res["w_mae"],
                    "cv_rmse_weighted": res["w_rmse"],
                    "cv_r2_weighted": res["w_r2"],
                })
            mlflow.log_metrics(metrics_to_log)

        row = {
            "Modèle": name,
            "MAE (CV)": res["mae"],
            "RMSE (CV)": res["rmse"],
            "R² (CV)": res["r2"],
        }
        if has_weights:
            row.update({
                "MAE pond. (CV)": res["w_mae"],
                "RMSE pond. (CV)": res["w_rmse"],
                "R² pond. (CV)": res["w_r2"],
            })
        results.append(row)

    return pd.DataFrame(results).sort_values("MAE (CV)").reset_index(drop=True)


def optimize_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_folds: list,
    feature_cols: list[str],
    model_type: str = "catboost",
    n_trials: int = 25,
    elo_alpha: float = 0.5,
    cadence_alpha: float = 0.0,
    seed: int = SEED,
    show_progress_bar: bool = True,
):
    has_weights = elo_alpha > 0.0 or cadence_alpha > 0.0

    with mlflow.start_run(run_name=f"optuna_{model_type}"):
        mlflow.set_tag("stage", "optuna_tuning")
        mlflow.log_params({
            "model_type": model_type,
            "n_trials": n_trials,
            "cv_folds": len(cv_folds),
            "weighted": has_weights,
            "elo_weight_alpha": elo_alpha,
            "cadence_weight_alpha": cadence_alpha,
            "seed": seed,
        })

        def objective(trial):
            params = suggest_params(trial, model_type)
            est = build_estimator(model_type, params, seed=seed)
            res = run_group_cv(
                est,
                X_train,
                y_train,
                cv_folds,
                feature_cols,
                scale=False,
                use_sample_weight=has_weights,
                seed=seed,
            )
            mae = res["mae"]
            if has_weights:
                trial.set_user_attr("cv_mae_weighted", res["w_mae"])

            with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                mlflow.set_tag("stage", "optuna_trial")
                mlflow.log_params({"model_type": model_type, **params})
                mlflow.log_metric("cv_mae", mae)
                if has_weights:
                    mlflow.log_metric("cv_mae_weighted", res["w_mae"])

            return mae

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=show_progress_bar)

        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_cv_mae", float(study.best_value))
        if has_weights:
            best_w_mae = study.best_trial.user_attrs.get("cv_mae_weighted")
            if best_w_mae is not None:
                mlflow.log_metric("best_cv_mae_weighted", float(best_w_mae))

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
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_cols: list[str],
    best_params: dict | None = None,
    model_type: str = "catboost",
    estimator=None,
    elo_alpha: float = 0.5,
    cadence_alpha: float = 0.0,
    seed: int = SEED,
):
    w_train = compute_sample_weights(y_train, X_train["time_category"], elo_alpha, cadence_alpha)
    w_test = compute_sample_weights(y_test, X_test["time_category"], elo_alpha, cadence_alpha)

    base_unw = DummyRegressor(strategy="mean").fit(X_train, y_train)
    y_pred_base = base_unw.predict(X_test)

    target_cv = make_group_target_cv(X_train, y_train, groups_train, n_splits=5, seed=seed)
    fit_kwargs = {"model__sample_weight": w_train} if w_train is not None else {}
    est = estimator if estimator is not None else build_estimator(model_type, best_params or {}, seed=seed)
    best_pipeline = Pipeline([
        ("prep", build_preprocessor(feature_cols, target_cv=target_cv, seed=seed)),
        ("model", est),
    ]).fit(X_train, y_train, **fit_kwargs)

    y_pred = best_pipeline.predict(X_test)
    model_label = MODEL_LABELS[model_type]

    if w_train is not None and w_test is not None:
        base_w = DummyRegressor(strategy="mean").fit(X_train, y_train, sample_weight=w_train)
        y_pred_base_w = base_w.predict(X_test)
        metrics_df = pd.DataFrame({
            "Modèle": [f"{model_label} (Optimisé)", "Baseline", "Baseline (pondérée)"],
            "MAE": [
                mean_absolute_error(y_test, y_pred),
                mean_absolute_error(y_test, y_pred_base),
                mean_absolute_error(y_test, y_pred_base_w),
            ],
            "RMSE": [
                root_mean_squared_error(y_test, y_pred),
                root_mean_squared_error(y_test, y_pred_base),
                root_mean_squared_error(y_test, y_pred_base_w),
            ],
            "R²": [
                r2_score(y_test, y_pred),
                r2_score(y_test, y_pred_base),
                r2_score(y_test, y_pred_base_w),
            ],
            "MAE pond.": [
                mean_absolute_error(y_test, y_pred, sample_weight=w_test),
                mean_absolute_error(y_test, y_pred_base, sample_weight=w_test),
                mean_absolute_error(y_test, y_pred_base_w, sample_weight=w_test),
            ],
            "RMSE pond.": [
                root_mean_squared_error(y_test, y_pred, sample_weight=w_test),
                root_mean_squared_error(y_test, y_pred_base, sample_weight=w_test),
                root_mean_squared_error(y_test, y_pred_base_w, sample_weight=w_test),
            ],
            "R² pond.": [
                r2_score(y_test, y_pred, sample_weight=w_test),
                r2_score(y_test, y_pred_base, sample_weight=w_test),
                r2_score(y_test, y_pred_base_w, sample_weight=w_test),
            ],
        })
    else:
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
    elo_alpha: float = 0.0,
    cadence_alpha: float = 0.0,
    seed: int = SEED,
) -> Pipeline:
    X_all = df[feature_cols]
    y_all = df["target_elo"].values
    g_all = df["player_name"].values
    w_all = compute_sample_weights(y_all, df["time_category"], elo_alpha, cadence_alpha)
    target_cv = make_group_target_cv(X_all, y_all, g_all, n_splits=5, seed=seed)
    fit_kwargs = {"model__sample_weight": w_all} if w_all is not None else {}

    final_pipeline = Pipeline([
        ("prep", build_preprocessor(feature_cols, target_cv=target_cv, seed=seed)),
        ("model", clone(best_pipeline.named_steps["model"])),
    ]).fit(X_all, y_all, **fit_kwargs)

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
    cadence_weight_alpha: float = 0.0,
    model_type: str = "catboost",
    ensemble_models: list[str] | None = None,
    ensemble_weights: list[float] | None = None,
):
    np.random.seed(SEED)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    model_label = MODEL_LABELS[model_type]
    has_weights = weight_alpha > 0.0 or cadence_weight_alpha > 0.0

    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {dataset_path}. Lancez d'abord `python -m src.data_loader`."
        )
    df = pd.read_parquet(dataset_path)
    X_train, X_test, y_train, y_test, groups_train, strat_train, feature_cols = split_dataset(df)

    print(f"Dataset chargé : {len(df)} profils ({len(X_train)} train / {len(X_test)} test)")

    w_train_preview = compute_sample_weights(y_train, X_train["time_category"], weight_alpha, cadence_weight_alpha)
    if w_train_preview is not None:
        print(
            f"Pondération active (elo_alpha={weight_alpha}, cadence_alpha={cadence_weight_alpha}) : "
            f"poids min={w_train_preview.min():.2f}, max={w_train_preview.max():.2f} (recalculés par pli en CV)"
        )

    cv_folds = prepare_cv_folds(
        X_train,
        y_train,
        groups_train,
        strat_train,
        elo_alpha=weight_alpha,
        cadence_alpha=cadence_weight_alpha,
        n_splits=5,
        seed=SEED,
    )

    cv_df = None
    if not skip_cv:
        cv_df = compare_models_cv(
            X_train,
            y_train,
            cv_folds,
            feature_cols,
            elo_alpha=weight_alpha,
            cadence_alpha=cadence_weight_alpha,
            seed=SEED,
        )
        print("\nComparaison des modèles (CV 5 folds) :")
        print(cv_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    best_cv_mae_weighted = None
    if model_type == "ensemble":
        if not ensemble_models or len(ensemble_models) < 2:
            raise ValueError("Spécifiez au moins 2 fichiers .joblib avec --ensemble-models.")
        ensemble_est = build_ensemble_from_models(ensemble_models, weights=ensemble_weights)
        res = run_group_cv(
            ensemble_est,
            X_train,
            y_train,
            cv_folds,
            feature_cols,
            scale=False,
            use_sample_weight=has_weights,
            seed=SEED,
        )
        best_cv_mae = res["mae"]
        if has_weights:
            best_cv_mae_weighted = res["w_mae"]
            print(f"\nMAE {model_label} (CV 5 folds) : {best_cv_mae:.2f} Elo (pondérée : {best_cv_mae_weighted:.2f} Elo)")
        else:
            print(f"\nMAE {model_label} (CV 5 folds) : {best_cv_mae:.2f} Elo")

        best_params = {
            "ensemble_models": ",".join(Path(p).name for p in ensemble_models),
            "ensemble_weights": str(ensemble_weights or "equal"),
        }

        best_pipeline, metrics_df, eval_df = evaluate_on_test(
            X_train,
            y_train,
            groups_train,
            X_test,
            y_test,
            feature_cols,
            model_type="ensemble",
            estimator=ensemble_est,
            elo_alpha=weight_alpha,
            cadence_alpha=cadence_weight_alpha,
            seed=SEED,
        )
    else:
        study = optimize_model(
            X_train,
            y_train,
            cv_folds,
            feature_cols,
            model_type=model_type,
            n_trials=n_trials,
            elo_alpha=weight_alpha,
            cadence_alpha=cadence_weight_alpha,
            seed=SEED,
        )
        best_cv_mae = float(study.best_value)
        best_params = study.best_params
        if has_weights:
            best_cv_mae_weighted = study.best_trial.user_attrs.get("cv_mae_weighted")
        if has_weights and best_cv_mae_weighted is not None:
            print(f"\nMeilleur MAE Optuna {model_label} (CV) : {best_cv_mae:.1f} Elo (pondérée : {best_cv_mae_weighted:.1f} Elo)")
        else:
            print(f"\nMeilleur MAE Optuna {model_label} (CV) : {best_cv_mae:.1f} Elo")
        print("Meilleurs hyperparamètres :", best_params)

        best_pipeline, metrics_df, eval_df = evaluate_on_test(
            X_train,
            y_train,
            groups_train,
            X_test,
            y_test,
            feature_cols,
            best_params=best_params,
            model_type=model_type,
            elo_alpha=weight_alpha,
            cadence_alpha=cadence_weight_alpha,
            seed=SEED,
        )

    print("\nPerformances sur le jeu de test :")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    mae_cadence, mae_elo = print_error_breakdowns(eval_df, model_label=model_label)

    final_pipeline = train_and_save_final_model(
        df,
        best_pipeline,
        feature_cols,
        model_path=model_path,
        elo_alpha=weight_alpha,
        cadence_alpha=cadence_weight_alpha,
        seed=SEED,
    )

    with mlflow.start_run(run_name=f"{model_type}_final"):
        mlflow.set_tag("stage", "final_model")
        mlflow.log_params({
            "model_type": model_type,
            **best_params,
            "weight_alpha": weight_alpha,
            "cadence_weight_alpha": cadence_weight_alpha,
            "dataset": dataset_path.name,
            "seed": SEED,
            "n_profiles": len(df),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_features": len(feature_cols),
        })

        opt_row = metrics_df.loc[metrics_df["Modèle"] == f"{model_label} (Optimisé)"].iloc[0]
        base_row = metrics_df.loc[metrics_df["Modèle"] == "Baseline"].iloc[0]
        final_metrics = {
            "best_cv_mae": best_cv_mae,
            "test_mae": float(opt_row["MAE"]),
            "test_rmse": float(opt_row["RMSE"]),
            "test_r2": float(opt_row["R²"]),
            "baseline_test_mae": float(base_row["MAE"]),
        }
        if has_weights and best_cv_mae_weighted is not None:
            base_w_row = metrics_df.loc[metrics_df["Modèle"] == "Baseline (pondérée)"].iloc[0]
            final_metrics.update({
                "best_cv_mae_weighted": float(best_cv_mae_weighted),
                "test_mae_weighted": float(opt_row["MAE pond."]),
                "test_rmse_weighted": float(opt_row["RMSE pond."]),
                "test_r2_weighted": float(opt_row["R² pond."]),
                "baseline_weighted_test_mae": float(base_w_row["MAE pond."]),
            })
        mlflow.log_metrics(final_metrics)

        for _, row in mae_cadence.iterrows():
            cad_key = re.sub(r"[^a-zA-Z0-9_-]", "_", str(row["Cadence"]).lower())
            mlflow.log_metric(f"test_mae_{cad_key}", float(row["MAE (Elo)"]))

        mlflow.log_dict(
            {
                "model_type": model_type,
                "features": feature_cols,
                "best_params": best_params,
                "weight_alpha": weight_alpha,
                "cadence_weight_alpha": cadence_weight_alpha,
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
    parser.add_argument("--skip-cv", action="store_true", help="Ignore la comparaison CV des modèles")
    parser.add_argument("--dataset", default=str(DATASET_PATH), help="Chemin du dataset .parquet")
    parser.add_argument("--model", default=str(MODEL_PATH), help="Chemin de sortie du modèle .joblib")
    parser.add_argument(
        "--weight-alpha",
        type=float,
        default=0.5,
        help="Exposant de pondération douce par tranche d'Elo (0 = désactivé, défaut : 0.5)",
    )
    parser.add_argument(
        "--cadence-weight-alpha",
        type=float,
        default=0.0,
        help="Exposant de pondération douce par cadence (0 = désactivé, défaut : 0.0)",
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
        cadence_weight_alpha=args.cadence_weight_alpha,
        model_type=args.model_type,
        ensemble_models=args.ensemble_models,
        ensemble_weights=args.ensemble_weights,
    )