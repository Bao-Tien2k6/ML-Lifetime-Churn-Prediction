# model/churn_benchmark.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import optuna
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SEED = 10
N_TRIALS = 30
CV_FOLDS = 5


@dataclass
class TuningResult:
    model_name: str
    pipeline: Pipeline
    study: optuna.study.Study
    test_metrics: dict[str, float]


OPTUNA_SPACES: dict[str, tuple[type, dict[str, tuple]]] = {
    "HistGB": (
        HistGradientBoostingClassifier,
        {
            "max_iter": ("int", 100, 500, {}),
            "learning_rate": ("float", 1e-4, 1.0, {"log": True}),
            "max_depth": ("int", 3, 15, {}),
            "min_samples_leaf": ("int", 3, 9, {}),
        },
    ),
    "RF": (
        RandomForestClassifier,
        {
            "n_estimators": ("int", 100, 500, {}),
            "max_depth": ("int", 3, 15, {}),
            "min_samples_leaf": ("int", 3, 9, {}),
            "max_features": (
                "categorical",
                None,
                None,
                {"choices": ["sqrt", "log2", None]},
            ),
        },
    ),
}

try:
    from xgboost import XGBClassifier

    OPTUNA_SPACES["XGB"] = (
        XGBClassifier,
        {
            "n_estimators": ("int", 100, 500, {}),
            "learning_rate": ("float", 1e-4, 1.0, {"log": True}),
            "max_depth": ("int", 3, 15, {}),
            "min_child_weight": ("int", 3, 9, {}),
            "subsample": ("float", 0.6, 1.0, {}),
            "colsample_bytree": ("float", 0.6, 1.0, {}),
        },
    )
except ImportError:
    pass

try:
    from lightgbm import LGBMClassifier

    OPTUNA_SPACES["LGB"] = (
        LGBMClassifier,
        {
            "n_estimators": ("int", 100, 500, {}),
            "learning_rate": ("float", 1e-4, 1.0, {"log": True}),
            "max_depth": ("int", 3, 15, {}),
            "min_child_samples": ("int", 3, 9, {}),
            "subsample": ("float", 0.6, 1.0, {}),
            "colsample_bytree": ("float", 0.6, 1.0, {}),
        },
    )
except ImportError:
    pass

try:
    from catboost import CatBoostClassifier

    OPTUNA_SPACES["CatBoost"] = (
        CatBoostClassifier,
        {
            "iterations": ("int", 100, 500, {}),
            "learning_rate": ("float", 1e-4, 1.0, {"log": True}),
            "depth": ("int", 3, 10, {}),
            "l2_leaf_reg": ("float", 1e-2, 20.0, {"log": True}),
        },
    )
except ImportError:
    pass


def _suggest(trial: optuna.Trial, space: dict[str, tuple]) -> dict:
    params = {}

    for name, (kind, low, high, kwargs) in space.items():
        if kind == "int":
            params[name] = trial.suggest_int(name, low, high, **kwargs)
        elif kind == "float":
            params[name] = trial.suggest_float(name, low, high, **kwargs)
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(
                name,
                kwargs["choices"],
            )

    return params


def _model_extra_args(model_name: str) -> dict[str, Any]:
    if model_name == "HistGB":
        return {"random_state": SEED}

    if model_name == "RF":
        return {"random_state": SEED, "n_jobs": 1}

    if model_name == "XGB":
        return {
            "random_state": SEED,
            "n_jobs": 1,
            "eval_metric": "auc",
        }

    if model_name == "LGB":
        return {
            "random_state": SEED,
            "n_jobs": 1,
            "verbosity": -1,
        }

    if model_name == "CatBoost":
        return {
            "random_seed": SEED,
            "thread_count": 1,
            "verbose": False,
            "allow_writing_files": False,
        }

    return {}


def _make_pipeline(estimator_cls: type, params: dict) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                estimator_cls(
                    **params,
                    **_model_extra_args(
                        _model_name_from_estimator(estimator_cls)
                    ),
                ),
            ),
        ]
    )


def _model_name_from_estimator(estimator_cls: type) -> str:
    for name, (registered_cls, _) in OPTUNA_SPACES.items():
        if registered_cls is estimator_cls:
            return name

    raise ValueError(f"Unknown estimator: {estimator_cls}")


def tune_model(
    model_name: str,
    X_train,
    y_train,
    n_trials: int = N_TRIALS,
) -> tuple[Pipeline, optuna.study.Study]:
    if model_name not in OPTUNA_SPACES:
        raise ValueError(f"Unknown model: {model_name}")

    estimator_cls, space = OPTUNA_SPACES[model_name]

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=SEED,
    )

    def objective(trial: optuna.Trial) -> float:
        params = _suggest(trial, space)
        pipeline = _make_pipeline(estimator_cls, params)

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=-1,
            error_score="raise",
        )

        return float(scores["test_score"].mean())

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    study.optimize(objective, n_trials=n_trials)

    pipeline = _make_pipeline(
        estimator_cls,
        study.best_params,
    )

    return pipeline, study


def benchmark_churn_models(
    X_train,
    y_train,
    X_test,
    y_test,
    n_trials: int = N_TRIALS,
) -> tuple[pd.DataFrame, dict[str, TuningResult]]:
    results: dict[str, TuningResult] = {}

    for model_name in OPTUNA_SPACES:
        print(f"Tuning {model_name}...")
        pipeline, study = tune_model(
            model_name,
            X_train,
            y_train,
            n_trials=n_trials,
        )
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        test_metrics = {
            "CV ROC-AUC": study.best_value,
            "Test Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_proba),
            "PR-AUC": average_precision_score(y_test, y_proba),
        }

        results[model_name] = TuningResult(
            model_name=model_name,
            pipeline=pipeline,
            study=study,
            test_metrics=test_metrics,
        )

    benchmark_df = pd.DataFrame(
        {
            model_name: result.test_metrics
            for model_name, result in results.items()
        }
    ).T

    benchmark_df = benchmark_df.sort_values(
        "ROC-AUC",
        ascending=False,
    )

    return benchmark_df, results