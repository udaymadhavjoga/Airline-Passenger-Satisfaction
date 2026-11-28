import json
import os
import time
import warnings
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Keep parallel processing manageable on Windows.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_params(params_path: str = "params.yaml") -> dict:
    """Load project configuration."""
    with open(params_path, "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)
    if not isinstance(params, dict):
        raise ValueError(f"{params_path} must contain a YAML dictionary.")
    return params


def make_one_hot_encoder():
    """Support both newer and older scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(
    num_cols: list,
    cat_cols: list,
    scaler_type: str = "standard",
) -> ColumnTransformer:
    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()

    transformers = []
    if num_cols:
        num_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", scaler),
            ]
        )
        transformers.append(("num", num_pipeline, num_cols))

    if cat_cols:
        cat_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", make_one_hot_encoder()),
            ]
        )
        transformers.append(("cat", cat_pipeline, cat_cols))

    if not transformers:
        raise ValueError("No numeric or categorical feature columns were found.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def evaluate_cv_with_gap_penalty(
    pipe,
    X,
    y,
    cv_folds: int,
    random_state: int,
    sel_cfg: dict,
):
    skf = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=random_state,
    )
    scores = cross_validate(
        pipe,
        X,
        y,
        scoring="accuracy",
        cv=skf,
        return_train_score=True,
        n_jobs=-1,
        error_score="raise",
    )

    mean_train = float(np.mean(scores["train_score"]))
    mean_val = float(np.mean(scores["test_score"]))
    gap_pct = (mean_train - mean_val) * 100.0

    objective_val = mean_val
    if sel_cfg.get("gap_penalty_in_search", True):
        max_gap = float(sel_cfg["max_accuracy_gap_pct"])
        if gap_pct >= max_gap:
            excess = (gap_pct - max_gap) / 100.0
            objective_val -= float(sel_cfg.get("gap_penalty_weight", 1.0)) * excess

    return objective_val, mean_train, mean_val, gap_pct


def build_classifier(model_name: str, model_params: dict, random_state: int):
    if model_name == "KNN":
        return KNeighborsClassifier(**model_params, n_jobs=-1)
    if model_name == "DecisionTree":
        return DecisionTreeClassifier(**model_params, random_state=random_state)
    if model_name == "SVM":
        # Fixed SVC settings are added here, not in the Optuna parameter dictionary.
        return SVC(
            **model_params,
            max_iter=2000,
            cache_size=1000,
            random_state=random_state,
        )
    if model_name == "GaussianNB":
        return GaussianNB(**model_params)
    if model_name == "RandomForest":
        return RandomForestClassifier(
            **model_params,
            random_state=random_state,
            n_jobs=-1,
        )
    if model_name == "GradientBoosting":
        return GradientBoostingClassifier(**model_params, random_state=random_state)

    raise ValueError(f"Unsupported model: {model_name}")


def select_champion(candidates: list, sel_cfg: dict) -> dict:
    if not candidates:
        raise RuntimeError("No candidate models were trained successfully.")

    max_gap = float(sel_cfg["max_accuracy_gap_pct"])
    eligible = [candidate for candidate in candidates if candidate["gap_pct"] < max_gap]

    if not eligible:
        fallback = sel_cfg.get("fallback_if_none_eligible", "smallest_gap")
        if fallback == "error":
            raise RuntimeError(
                f"No model passed max_accuracy_gap_pct < {max_gap}%."
            )
        print(
            f"WARNING: No model passed gap < {max_gap}%. "
            "Falling back to the model with the smallest gap."
        )
        eligible = [min(candidates, key=lambda candidate: candidate["gap_pct"])]

    best_val_acc = max(candidate["cv_val_accuracy"] for candidate in eligible)
    tolerance = float(sel_cfg["accuracy_tolerance_pct"]) / 100.0
    finalists = [
        candidate
        for candidate in eligible
        if best_val_acc - candidate["cv_val_accuracy"] <= tolerance
    ]

    if len(finalists) == 1:
        return finalists[0]

    weights = sel_cfg["weights"]
    criteria = ["model_size_mb", "training_time_seconds", "prediction_time_ms"]
    normalized = {}

    for key in criteria:
        values = [candidate[key] for candidate in finalists]
        low, high = min(values), max(values)
        denominator = high - low if high > low else 1.0
        normalized[key] = [(value - low) / denominator for value in values]

    best_index = min(
        range(len(finalists)),
        key=lambda index: sum(
            float(weights[key]) * normalized[key][index] for key in criteria
        ),
    )
    return finalists[best_index]


def main():
    project_root = Path(__file__).resolve().parents[1]
    os.chdir(project_root)

    params = load_params()

    required_sections = ["selection", "measurement"]
    for section in required_sections:
        if section not in params:
            raise KeyError(f"Missing '{section}' section in params.yaml.")

    sel_cfg = params["selection"]
    meas_cfg = params["measurement"]
    random_state = int(params["random_state"])
    cv_folds = int(params["cv_folds"])

    processed_dir = Path("data") / "processed"
    x_train_path = processed_dir / "X_train.csv"
    y_train_path = processed_dir / "y_train.csv"

    if not x_train_path.exists() or not y_train_path.exists():
        raise FileNotFoundError(
            "Training files are missing. Expected data/processed/X_train.csv "
            "and data/processed/y_train.csv. Run the preprocessing/feature "
            "engineering steps first."
        )

    X_train = pd.read_csv(x_train_path)
    y_train = pd.read_csv(y_train_path).squeeze("columns")

    if X_train.empty or y_train.empty:
        raise ValueError("The training dataset is empty.")
    if len(X_train) != len(y_train):
        raise ValueError(
            f"X_train has {len(X_train)} rows but y_train has {len(y_train)} rows."
        )
    if y_train.nunique() < 2:
        raise ValueError("The target must contain at least two classes.")

    print(f"Training features: {X_train.shape}")
    print(f"Training target: {y_train.shape}")
    print("Target distribution:")
    print(y_train.value_counts())

    # Use a stratified subset for the more expensive KNN and SVM searches.
    if len(X_train) > 15000:
        X_tune_heavy, _, y_tune_heavy, _ = train_test_split(
            X_train,
            y_train,
            train_size=15000,
            stratify=y_train,
            random_state=random_state,
        )
    else:
        X_tune_heavy, y_tune_heavy = X_train, y_train

    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    metadata = {
        "feature_columns": X_train.columns.tolist(),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "cat_options": {
            col: [str(value) for value in sorted(X_train[col].dropna().unique().tolist())]
            for col in cat_cols
        },
        "num_ranges": {
            col: {
                "min": float(X_train[col].min()),
                "max": float(X_train[col].max()),
                "median": float(X_train[col].median()),
            }
            for col in num_cols
        },
    }
    with open("models/feature_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    def make_pipe(scaler_type: str, classifier):
        return Pipeline(
            [
                ("preprocessor", build_preprocessor(num_cols, cat_cols, scaler_type)),
                ("classifier", classifier),
            ]
        )

    def objective_knn(trial):
        scaler_type = trial.suggest_categorical(
            "scaler_type", ["standard", "minmax"]
        )
        classifier = KNeighborsClassifier(
            n_neighbors=trial.suggest_int("n_neighbors", 3, 21, step=2),
            weights=trial.suggest_categorical("weights", ["uniform", "distance"]),
            p=trial.suggest_int("p", 1, 2),
            n_jobs=-1,
        )
        score, _, _, _ = evaluate_cv_with_gap_penalty(
            make_pipe(scaler_type, classifier),
            X_tune_heavy,
            y_tune_heavy,
            cv_folds,
            random_state,
            sel_cfg,
        )
        return score

    def objective_dt(trial):
        scaler_type = trial.suggest_categorical(
            "scaler_type", ["standard", "minmax"]
        )
        classifier = DecisionTreeClassifier(
            criterion=trial.suggest_categorical(
                "criterion", ["gini", "entropy", "log_loss"]
            ),
            max_depth=trial.suggest_int("max_depth", 2, 30),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
            max_features=trial.suggest_categorical(
                "max_features", [None, "sqrt", "log2"]
            ),
            random_state=random_state,
        )
        score, _, _, _ = evaluate_cv_with_gap_penalty(
            make_pipe(scaler_type, classifier),
            X_train,
            y_train,
            cv_folds,
            random_state,
            sel_cfg,
        )
        return score

    def objective_svm(trial):
        scaler_type = trial.suggest_categorical(
            "scaler_type", ["standard", "minmax"]
        )
        kernel = trial.suggest_categorical(
            "kernel", ["linear", "rbf", "poly", "sigmoid"]
        )
        model_params = {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "kernel": kernel,
        }
        if kernel in ["rbf", "poly", "sigmoid"]:
            model_params["gamma"] = trial.suggest_float(
                "gamma", 1e-4, 1e-1, log=True
            )
        if kernel == "poly":
            model_params["degree"] = trial.suggest_int("degree", 2, 5)

        classifier = SVC(
            **model_params,
            max_iter=2000,
            cache_size=1000,
            random_state=random_state,
        )
        score, _, _, _ = evaluate_cv_with_gap_penalty(
            make_pipe(scaler_type, classifier),
            X_tune_heavy,
            y_tune_heavy,
            2,
            random_state,
            sel_cfg,
        )
        return score

    def objective_gnb(trial):
        scaler_type = trial.suggest_categorical(
            "scaler_type", ["standard", "minmax"]
        )
        classifier = GaussianNB(
            var_smoothing=trial.suggest_float(
                "var_smoothing", 1e-11, 1e-7, log=True
            )
        )
        score, _, _, _ = evaluate_cv_with_gap_penalty(
            make_pipe(scaler_type, classifier),
            X_train,
            y_train,
            cv_folds,
            random_state,
            sel_cfg,
        )
        return score

    def objective_rf(trial):
        scaler_type = trial.suggest_categorical(
            "scaler_type", ["standard", "minmax"]
        )
        classifier = RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 250, step=50),
            criterion=trial.suggest_categorical(
                "criterion", ["gini", "entropy", "log_loss"]
            ),
            max_depth=trial.suggest_int("max_depth", 5, 25),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
            max_features=trial.suggest_categorical(
                "max_features", ["sqrt", "log2"]
            ),
            bootstrap=trial.suggest_categorical("bootstrap", [True, False]),
            random_state=random_state,
            n_jobs=1,
        )
        score, _, _, _ = evaluate_cv_with_gap_penalty(
            make_pipe(scaler_type, classifier),
            X_train,
            y_train,
            cv_folds,
            random_state,
            sel_cfg,
        )
        return score

    def objective_gb(trial):
        scaler_type = trial.suggest_categorical(
            "scaler_type", ["standard", "minmax"]
        )
        classifier = GradientBoostingClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 200, step=50),
            learning_rate=trial.suggest_float(
                "learning_rate", 0.03, 0.2, log=True
            ),
            max_depth=trial.suggest_int("max_depth", 3, 6),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
            max_features=trial.suggest_categorical(
                "max_features", ["sqrt", "log2"]
            ),
            subsample=trial.suggest_float("subsample", 0.7, 1.0),
            random_state=random_state,
        )
        score, _, _, _ = evaluate_cv_with_gap_penalty(
            make_pipe(scaler_type, classifier),
            X_train,
            y_train,
            cv_folds,
            random_state,
            sel_cfg,
        )
        return score

    objectives = {
        "KNN": objective_knn,
        "DecisionTree": objective_dt,
        "SVM": objective_svm,
        "GaussianNB": objective_gnb,
        "RandomForest": objective_rf,
        "GradientBoosting": objective_gb,
    }

    # Use a fresh, project-local MLflow database so an old experiment
    # cannot reuse a protected artifact path such as C:\\Users\\Admin.
    tracking_db = project_root / "mlflow_local.db"
    tracking_uri = f"sqlite:///{tracking_db.as_posix()}"
    experiment_name = "Airline_DVC_Pipeline_Local_Run"

    artifact_root = project_root / "mlruns"
    artifact_root.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(tracking_uri)

    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        mlflow.create_experiment(
            name=experiment_name,
            artifact_location=artifact_root.as_uri(),
        )

    mlflow.set_experiment(experiment_name)
    print("MLflow tracking URI:", mlflow.get_tracking_uri())
    print("MLflow experiment:", experiment_name)
    print("Artifact folder:", artifact_root)

    candidates = []
    n_trials = int(params["n_trials"])
    n_trials_heavy = int(params.get("n_trials_heavy", 10))

    if n_trials < 1 or n_trials_heavy < 1:
        raise ValueError("n_trials and n_trials_heavy must both be at least 1.")

    for model_name, objective_fn in objectives.items():
        print(f"\n--- Optimizing {model_name} ---")

        is_heavy = model_name in ["KNN", "SVM"]
        trials_count = n_trials_heavy if is_heavy else n_trials
        X_use, y_use = (
            (X_tune_heavy, y_tune_heavy)
            if is_heavy
            else (X_train, y_train)
        )

        # Keep the parent run open while Optuna trials and final model metrics
        # are logged. Each Optuna trial is recorded as a nested MLflow run.
        with mlflow.start_run(run_name=f"{model_name}_Parent"):
            def log_trial_to_mlflow(study, trial):
                if trial.value is None:
                    return
                with mlflow.start_run(
                    run_name=f"{model_name}_Trial_{trial.number}",
                    nested=True,
                ):
                    mlflow.log_params(trial.params)
                    mlflow.log_metric("cv_objective", float(trial.value))

            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=random_state),
            )
            study.optimize(
                objective_fn,
                n_trials=trials_count,
                callbacks=[log_trial_to_mlflow],
            )

            if study.best_trial is None:
                raise RuntimeError(f"Optuna did not produce a best trial for {model_name}.")

            best_params = dict(study.best_params)
            scaler_type = best_params.pop("scaler_type")

            best_pipe = make_pipe(
                scaler_type,
                build_classifier(model_name, best_params, random_state),
            )

            _, cv_train_acc, cv_val_acc, gap_pct = evaluate_cv_with_gap_penalty(
                best_pipe,
                X_use,
                y_use,
                cv_folds,
                random_state,
                sel_cfg,
            )

            fit_times = []
            for _ in range(int(meas_cfg["training_time_repeats"])):
                start_time = time.perf_counter()
                best_pipe.fit(X_use, y_use)
                fit_times.append(time.perf_counter() - start_time)
            median_fit_time = float(np.median(fit_times))

            sample_count = min(
                len(X_train),
                int(meas_cfg["prediction_n_samples"]),
            )
            if sample_count < 1:
                raise ValueError("measurement.prediction_n_samples must be positive.")

            sample_rows = X_train.iloc[:sample_count]
            prediction_times = []
            for _ in range(int(meas_cfg["prediction_repeats"])):
                start_time = time.perf_counter()
                for row_index in range(len(sample_rows)):
                    best_pipe.predict(sample_rows.iloc[[row_index]])
                elapsed_ms = (
                    (time.perf_counter() - start_time) * 1000.0
                ) / len(sample_rows)
                prediction_times.append(elapsed_ms)
            median_pred_ms = float(np.median(prediction_times))

            model_path = Path("models") / f"{model_name}_airline_model.pkl"
            joblib.dump(best_pipe, model_path)
            model_size_mb = model_path.stat().st_size / (1024 * 1024)

            signature = infer_signature(
                X_train.head(5),
                best_pipe.predict(X_train.head(5)),
            )

            mlflow.log_params(best_params)
            mlflow.log_param("scaler_type", scaler_type)
            mlflow.log_metric("cv_train_accuracy", float(cv_train_acc))
            mlflow.log_metric("cv_val_accuracy", float(cv_val_acc))
            mlflow.log_metric("accuracy_gap_pct", float(gap_pct))
            mlflow.log_metric("training_time_seconds", median_fit_time)
            mlflow.log_metric("prediction_time_ms", median_pred_ms)
            mlflow.log_metric("model_size_mb", float(model_size_mb))

            mlflow.sklearn.log_model(
                sk_model=best_pipe,
                artifact_path=f"{model_name}_airline_model",
                signature=signature,
                input_example=X_train.head(2),
                serialization_format="cloudpickle",
            )
            mlflow.log_artifact(str(model_path), artifact_path="model_files")

            candidates.append(
                {
                    "model_name": model_name,
                    "model_path": str(model_path),
                    "best_params": study.best_params,
                    "cv_train_accuracy": round(cv_train_acc, 4),
                    "cv_val_accuracy": round(cv_val_acc, 4),
                    "gap_pct": round(gap_pct, 2),
                    "training_time_seconds": round(median_fit_time, 4),
                    "prediction_time_ms": round(median_pred_ms, 4),
                    "model_size_mb": round(model_size_mb, 4),
                }
            )

            print(
                f"{model_name}: CV Val={cv_val_acc:.4f}, "
                f"Gap={gap_pct:.2f}%, Size={model_size_mb:.2f}MB, "
                f"Fit={median_fit_time:.2f}s, "
                f"Pred={median_pred_ms:.3f}ms/row"
            )

    champion = select_champion(candidates, sel_cfg)
    champion_pipe = joblib.load(champion["model_path"])
    joblib.dump(champion_pipe, "models/model.pkl")

    selection_payload = {
        "champion": champion,
        "selection_rules": sel_cfg,
        "candidates": candidates,
    }
    with open("reports/model_selection.json", "w", encoding="utf-8") as file:
        json.dump(selection_payload, file, indent=2)

    comparison_df = pd.DataFrame(
        [
            {
                key: value
                for key, value in candidate.items()
                if key not in ["model_path", "best_params"]
            }
            for candidate in candidates
        ]
    ).sort_values(by="cv_val_accuracy", ascending=False)

    comparison_df.to_csv("reports/model_comparison.csv", index=False)
    with open("reports/model_comparison.md", "w", encoding="utf-8") as file:
        file.write("# Model Comparison Report\n\n")
        file.write(f"**Champion Model:** `{champion['model_name']}`\n\n")
        file.write(comparison_df.to_markdown(index=False))
        file.write("\n")

    print(
        f"\nChampion selected: {champion['model_name']} "
        f"(CV Val={champion['cv_val_accuracy']:.4f}, "
        f"Gap={champion['gap_pct']:.2f}%) -> models/model.pkl"
    )


if __name__ == "__main__":
    main()
