from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

matplotlib.use("Agg")
import matplotlib.pyplot as plt


THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent
MODEL1_DIR = PROJECT_ROOT / "model1"
DATASET_DIR = MODEL1_DIR / "datasets"
OUTPUT_DIR = THIS_DIR / "results"

TRAIN_REAL_PATH = DATASET_DIR / "train_real.csv"
TRAIN_SYNTHETIC_PATH = DATASET_DIR / "train_synthetic.csv"
VAL_REAL_PATH = DATASET_DIR / "val_real.csv"
TEST_REAL_PATH = DATASET_DIR / "test_real.csv"

ITERATIONS = 350
LEARNING_RATE = 0.05
DEPTH = 6
L2_LEAF_REG = 5.0
LOSS_FUNCTION = "MAE"
EVAL_METRIC = "MAE"
SEED = 42

SYNTHETIC_WEIGHT_GRID = [0.1, 0.2, 0.35, 0.5, 1.0]
SNAP_TO_KNOWN_PPM_LEVELS = True


@dataclass
class CurveDataset:
    name: str
    meta: pd.DataFrame
    time: np.ndarray
    potential: np.ndarray
    current: np.ndarray


@dataclass
class FeatureBundle:
    name: str
    frame: pd.DataFrame
    feature_names: list[str]
    scalar_feature_names: list[str]


@dataclass
class TrainedRun:
    name: str
    model: CatBoostRegressor
    sample_weight: float | None
    eval_history: pd.DataFrame
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    per_ppm_metrics: pd.DataFrame
    best_iteration: int


def robust_center_scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.nanmedian(values, axis=1)
    q25 = np.nanpercentile(values, 25, axis=1)
    q75 = np.nanpercentile(values, 75, axis=1)
    scale = q75 - q25
    fallback_std = np.nanstd(values, axis=1)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, fallback_std)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    return center.astype(np.float32), scale.astype(np.float32)


def compute_branch_derivative(current_branch: np.ndarray, potential_branch: np.ndarray) -> np.ndarray:
    current_grad = np.gradient(current_branch, axis=1)
    potential_grad = np.gradient(potential_branch, axis=1)
    safe_grad = np.where(np.abs(potential_grad) < 1e-8, np.nan, potential_grad)
    derivative = current_grad / safe_grad
    derivative = np.nan_to_num(derivative, nan=0.0, posinf=0.0, neginf=0.0)
    return derivative.astype(np.float32)


def rowwise_corrcoef(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_centered = left - left.mean(axis=1, keepdims=True)
    right_centered = right - right.mean(axis=1, keepdims=True)
    numerator = np.sum(left_centered * right_centered, axis=1)
    denominator = np.sqrt(np.sum(left_centered**2, axis=1) * np.sum(right_centered**2, axis=1))
    corr = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float32),
        where=denominator > 0,
    )
    return corr.astype(np.float32)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def maybe_snap_predictions(predictions: np.ndarray, known_levels: np.ndarray) -> np.ndarray:
    if not SNAP_TO_KNOWN_PPM_LEVELS:
        return predictions
    nearest = np.abs(predictions[:, None] - known_levels[None, :]).argmin(axis=1)
    return known_levels[nearest].astype(np.float32)


def load_curve_dataset(
    csv_path: Path,
    dataset_name: str,
    reference_real_meta: pd.DataFrame | None = None,
) -> CurveDataset:
    header = pd.read_csv(csv_path, nrows=0)
    columns = header.columns.tolist()
    usecols = [
        column
        for column in [
            "sample_idx",
            "point_idx",
            "time_s",
            "potential_v",
            "current_a",
            "ppm",
            "inh_id",
            "channel",
            "synthetic_id",
            "file_name",
            "source_file_name",
        ]
        if column in columns
    ]
    dtype_map = {
        "sample_idx": "int32",
        "point_idx": "int16",
        "time_s": "float32",
        "potential_v": "float32",
        "current_a": "float32",
        "ppm": "float32",
        "inh_id": "float32",
        "channel": "float32",
    }

    frame = pd.read_csv(
        csv_path,
        usecols=usecols,
        dtype={k: v for k, v in dtype_map.items() if k in usecols},
        low_memory=False,
    )

    if "synthetic_id" in frame.columns:
        frame["cycle_uid"] = frame["synthetic_id"].astype(str)
        frame["source_type"] = "synthetic"
    else:
        frame["cycle_uid"] = "real_" + frame["sample_idx"].astype(str)
        frame["source_type"] = "real"

    point_counts = frame.groupby("cycle_uid")["point_idx"].nunique()
    target_points = int(point_counts.max())

    meta_columns = [
        column
        for column in [
            "cycle_uid",
            "sample_idx",
            "ppm",
            "inh_id",
            "channel",
            "file_name",
            "source_file_name",
            "synthetic_id",
            "source_type",
        ]
        if column in frame.columns
    ]
    meta = frame[meta_columns].drop_duplicates(subset="cycle_uid").reset_index(drop=True)
    meta["original_points"] = meta["cycle_uid"].map(point_counts).astype(int)

    if reference_real_meta is not None and "inh_id" not in meta.columns:
        join_columns = [c for c in ["sample_idx", "inh_id", "channel"] if c in reference_real_meta.columns]
        meta = meta.merge(
            reference_real_meta[join_columns].drop_duplicates(subset="sample_idx"),
            on="sample_idx",
            how="left",
            validate="m:1",
        )

    target_grid = np.linspace(0.0, 1.0, num=target_points, dtype=np.float32)

    curve_order = []
    time_rows = []
    potential_rows = []
    current_rows = []

    for cycle_uid, group in frame.groupby("cycle_uid", sort=False):
        group = group.sort_values("point_idx")
        original_length = len(group)
        original_grid = np.linspace(0.0, 1.0, num=original_length, dtype=np.float32)

        curve_order.append(str(cycle_uid))
        time_rows.append(np.interp(target_grid, original_grid, group["time_s"].to_numpy(dtype=np.float32)).astype(np.float32))
        potential_rows.append(np.interp(target_grid, original_grid, group["potential_v"].to_numpy(dtype=np.float32)).astype(np.float32))
        current_rows.append(np.interp(target_grid, original_grid, group["current_a"].to_numpy(dtype=np.float32)).astype(np.float32))

    time_matrix = np.stack(time_rows, axis=0).astype(np.float32)
    potential_matrix = np.stack(potential_rows, axis=0).astype(np.float32)
    current_matrix = np.stack(current_rows, axis=0).astype(np.float32)

    if current_matrix.shape[1] % 2 != 0:
        raise ValueError(f"{dataset_name}: odd number of resampled points = {current_matrix.shape[1]}")

    meta = meta.set_index("cycle_uid").loc[curve_order].reset_index()

    return CurveDataset(
        name=dataset_name,
        meta=meta,
        time=time_matrix,
        potential=potential_matrix,
        current=current_matrix,
    )


def build_feature_matrix(curves: CurveDataset) -> FeatureBundle:
    n_points = curves.current.shape[1]
    half_points = n_points // 2

    scalar_feature_names = [
        "time_min_s",
        "time_max_s",
        "time_range_s",
        "time_step_mean_s",
        "time_step_std_s",
        "potential_min_v",
        "potential_max_v",
        "potential_range_v",
        "current_min_a",
        "current_max_a",
        "current_range_a",
        "current_center",
        "current_scale",
        "current_norm_mean",
        "current_norm_std",
        "fwd_dI_dE_mean",
        "fwd_dI_dE_std",
        "rev_dI_dE_mean",
        "rev_dI_dE_std",
        "Epa_v",
        "Epc_v",
        "delta_E_v",
        "area_anodic",
        "area_cathodic",
        "area_ratio_anodic_to_cathodic",
        "hysteresis_mean_gap",
        "hysteresis_max_gap",
        "hysteresis_branch_corr",
        "roughness_mean_abs_diff",
        "curvature_mean_abs_diff2",
    ]
    fwd_current_columns = [f"fwd_current_norm_{i:03d}" for i in range(half_points)]
    rev_current_columns = [f"rev_current_norm_{i:03d}" for i in range(half_points)]
    fwd_derivative_columns = [f"fwd_dI_dE_{i:03d}" for i in range(half_points)]
    rev_derivative_columns = [f"rev_dI_dE_{i:03d}" for i in range(half_points)]

    feature_names = scalar_feature_names + fwd_current_columns + rev_current_columns + fwd_derivative_columns + rev_derivative_columns

    time_matrix = curves.time
    potential_matrix = curves.potential
    current_matrix = curves.current

    fwd_potential = potential_matrix[:, :half_points]
    rev_potential = potential_matrix[:, half_points:]
    fwd_current = current_matrix[:, :half_points]
    rev_current = current_matrix[:, half_points:]

    current_center, current_scale = robust_center_scale(current_matrix)
    current_norm = (current_matrix - current_center[:, None]) / current_scale[:, None]
    fwd_norm = current_norm[:, :half_points]
    rev_norm = current_norm[:, half_points:]

    fwd_derivative = compute_branch_derivative(fwd_current, fwd_potential)
    rev_derivative = compute_branch_derivative(rev_current, rev_potential)

    time_step = np.diff(time_matrix, axis=1)
    current_gap = np.abs(fwd_current - rev_current)
    first_diff = np.diff(current_matrix, axis=1)
    second_diff = np.diff(current_matrix, axis=1, n=2)
    area_anodic = np.trapezoid(fwd_current, fwd_potential, axis=1)
    area_cathodic = np.trapezoid(rev_current, rev_potential, axis=1)

    ipa_idx = np.argmax(fwd_current, axis=1)
    ipc_idx = np.argmin(rev_current, axis=1)
    row_index = np.arange(len(curves.meta))
    epa = fwd_potential[row_index, ipa_idx]
    epc = rev_potential[row_index, ipc_idx]

    scalar_data = np.column_stack(
        [
            time_matrix.min(axis=1),
            time_matrix.max(axis=1),
            np.ptp(time_matrix, axis=1),
            time_step.mean(axis=1),
            time_step.std(axis=1),
            potential_matrix.min(axis=1),
            potential_matrix.max(axis=1),
            np.ptp(potential_matrix, axis=1),
            current_matrix.min(axis=1),
            current_matrix.max(axis=1),
            np.ptp(current_matrix, axis=1),
            current_center,
            current_scale,
            current_norm.mean(axis=1),
            current_norm.std(axis=1),
            fwd_derivative.mean(axis=1),
            fwd_derivative.std(axis=1),
            rev_derivative.mean(axis=1),
            rev_derivative.std(axis=1),
            epa,
            epc,
            epa - epc,
            area_anodic,
            area_cathodic,
            np.divide(
                area_anodic,
                area_cathodic,
                out=np.zeros_like(area_anodic, dtype=np.float32),
                where=np.abs(area_cathodic) > 1e-8,
            ),
            current_gap.mean(axis=1),
            current_gap.max(axis=1),
            rowwise_corrcoef(fwd_current, rev_current),
            np.mean(np.abs(first_diff), axis=1),
            np.mean(np.abs(second_diff), axis=1),
        ],
    ).astype(np.float32)

    profile_data = np.concatenate([fwd_norm, rev_norm, fwd_derivative, rev_derivative], axis=1).astype(np.float32)

    feature_frame = pd.concat(
        [
            curves.meta.reset_index(drop=True),
            pd.DataFrame(scalar_data, columns=scalar_feature_names),
            pd.DataFrame(
                profile_data,
                columns=fwd_current_columns + rev_current_columns + fwd_derivative_columns + rev_derivative_columns,
            ),
        ],
        axis=1,
    )

    if feature_frame[feature_names].isna().any().any():
        raise ValueError(f"NaNs in features: {curves.name}")

    return FeatureBundle(
        name=curves.name,
        frame=feature_frame,
        feature_names=feature_names,
        scalar_feature_names=scalar_feature_names,
    )


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred_raw: np.ndarray,
    known_levels: np.ndarray,
) -> tuple[dict[str, float], dict[str, float], np.ndarray]:
    y_pred_calibrated = maybe_snap_predictions(y_pred_raw.astype(np.float32), known_levels)
    raw_metrics = compute_metrics(y_true, y_pred_raw.astype(np.float32))
    calibrated_metrics = compute_metrics(y_true, y_pred_calibrated)
    return raw_metrics, calibrated_metrics, y_pred_calibrated


def train_model(
    train_bundle: FeatureBundle,
    valid_bundle: FeatureBundle,
    feature_names: list[str],
    sample_weight: np.ndarray | None = None,
) -> CatBoostRegressor:
    model = CatBoostRegressor(
        loss_function=LOSS_FUNCTION,
        eval_metric=EVAL_METRIC,
        iterations=ITERATIONS,
        learning_rate=LEARNING_RATE,
        depth=DEPTH,
        l2_leaf_reg=L2_LEAF_REG,
        random_seed=SEED,
        use_best_model=True,
        verbose=False,
        allow_writing_files=False,
    )

    train_X = train_bundle.frame[feature_names]
    train_y = train_bundle.frame["ppm"].to_numpy(dtype=np.float32)
    valid_X = valid_bundle.frame[feature_names]
    valid_y = valid_bundle.frame["ppm"].to_numpy(dtype=np.float32)

    fit_kwargs: dict[str, Any] = {"eval_set": (valid_X, valid_y)}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight

    model.fit(train_X, train_y, **fit_kwargs)
    return model


def collect_run_outputs(
    name: str,
    model: CatBoostRegressor,
    train_bundle: FeatureBundle,
    valid_bundle: FeatureBundle,
    test_bundle: FeatureBundle,
    feature_names: list[str],
    known_levels: np.ndarray,
    synthetic_weight: float | None,
) -> TrainedRun:
    split_bundles = {"train": train_bundle, "valid": valid_bundle, "test": test_bundle}
    metrics_rows = []
    prediction_rows = []
    per_ppm_rows = []

    for split_name, bundle in split_bundles.items():
        X = bundle.frame[feature_names]
        y_true = bundle.frame["ppm"].to_numpy(dtype=np.float32)
        y_pred_raw = model.predict(X).astype(np.float32)
        raw_metrics, calibrated_metrics, y_pred_calibrated = evaluate_predictions(y_true, y_pred_raw, known_levels)

        for metric_space, metrics_dict in (("raw", raw_metrics), ("calibrated", calibrated_metrics)):
            metrics_rows.append(
                {
                    "mode": name,
                    "split": split_name,
                    "metric_space": metric_space,
                    "mae": metrics_dict["mae"],
                    "rmse": metrics_dict["rmse"],
                    "r2": metrics_dict["r2"],
                    "n_samples": len(y_true),
                }
            )

        pred_frame = bundle.frame[
            [c for c in ["cycle_uid", "sample_idx", "ppm", "inh_id", "channel", "source_type"] if c in bundle.frame.columns]
        ].copy()
        pred_frame = pred_frame.rename(columns={"ppm": "ppm_true"})
        pred_frame["mode"] = name
        pred_frame["split"] = split_name
        pred_frame["ppm_pred_raw"] = y_pred_raw
        pred_frame["ppm_pred_calibrated"] = y_pred_calibrated
        prediction_rows.append(pred_frame)

        if split_name == "test":
            for ppm_value, group in pred_frame.groupby("ppm_true"):
                y_group = group["ppm_true"].to_numpy(dtype=np.float32)
                raw_group = group["ppm_pred_raw"].to_numpy(dtype=np.float32)
                calibrated_group = group["ppm_pred_calibrated"].to_numpy(dtype=np.float32)

                for metric_space, preds in (("raw", raw_group), ("calibrated", calibrated_group)):
                    group_metrics = compute_metrics(y_group, preds)
                    per_ppm_rows.append(
                        {
                            "mode": name,
                            "ppm_true": float(ppm_value),
                            "metric_space": metric_space,
                            "mae": group_metrics["mae"],
                            "rmse": group_metrics["rmse"],
                            "r2": group_metrics["r2"],
                            "n_samples": len(group),
                        }
                    )

    evals_result = model.get_evals_result()
    learn_mae = evals_result.get("learn", {}).get(EVAL_METRIC, [])
    valid_mae = evals_result.get("validation", {}).get(EVAL_METRIC, []) or evals_result.get("validation_0", {}).get(EVAL_METRIC, [])
    history_length = max(len(learn_mae), len(valid_mae))

    eval_history = pd.DataFrame(
        {
            "iteration": np.arange(1, history_length + 1, dtype=np.int32),
            "train_mae": learn_mae[:history_length],
            "valid_mae": valid_mae[:history_length],
        }
    )
    if not eval_history.empty:
        eval_history["mode"] = name

    return TrainedRun(
        name=name,
        model=model,
        sample_weight=synthetic_weight,
        eval_history=eval_history,
        metrics=pd.DataFrame(metrics_rows),
        predictions=pd.concat(prediction_rows, ignore_index=True),
        per_ppm_metrics=pd.DataFrame(per_ppm_rows),
        best_iteration=int(model.get_best_iteration()),
    )


def select_best_synthetic_weight(
    train_real: FeatureBundle,
    train_synthetic: FeatureBundle,
    valid_real: FeatureBundle,
    feature_names: list[str],
    known_levels: np.ndarray,
) -> tuple[float, pd.DataFrame]:
    results = []

    X_real = train_real.frame[feature_names].to_numpy(dtype=np.float32)
    y_real = train_real.frame["ppm"].to_numpy(dtype=np.float32)
    X_syn = train_synthetic.frame[feature_names].to_numpy(dtype=np.float32)
    y_syn = train_synthetic.frame["ppm"].to_numpy(dtype=np.float32)

    X_train = np.concatenate([X_real, X_syn], axis=0)
    y_train = np.concatenate([y_real, y_syn], axis=0)

    valid_X = valid_real.frame[feature_names]
    valid_y = valid_real.frame["ppm"].to_numpy(dtype=np.float32)

    for weight in SYNTHETIC_WEIGHT_GRID:
        sample_weight = np.concatenate(
            [
                np.ones(len(y_real), dtype=np.float32),
                np.full(len(y_syn), weight, dtype=np.float32),
            ]
        )

        train_frame = pd.DataFrame(X_train, columns=feature_names)
        train_frame["ppm"] = y_train

        temp_train_bundle = FeatureBundle(
            name=f"train_aug_weight_{weight}",
            frame=train_frame,
            feature_names=feature_names,
            scalar_feature_names=train_real.scalar_feature_names,
        )

        model = train_model(
            train_bundle=temp_train_bundle,
            valid_bundle=valid_real,
            feature_names=feature_names,
            sample_weight=sample_weight,
        )

        valid_pred_raw = model.predict(valid_X).astype(np.float32)
        raw_metrics, calibrated_metrics, _ = evaluate_predictions(valid_y, valid_pred_raw, known_levels)

        results.append(
            {
                "synthetic_weight": weight,
                "best_iteration": int(model.get_best_iteration()),
                "valid_raw_mae": raw_metrics["mae"],
                "valid_raw_rmse": raw_metrics["rmse"],
                "valid_raw_r2": raw_metrics["r2"],
                "valid_calibrated_mae": calibrated_metrics["mae"],
                "valid_calibrated_rmse": calibrated_metrics["rmse"],
                "valid_calibrated_r2": calibrated_metrics["r2"],
            }
        )

    result_frame = pd.DataFrame(results).sort_values(
        ["valid_calibrated_mae", "valid_calibrated_rmse", "valid_calibrated_r2"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    best_weight = float(result_frame.iloc[0]["synthetic_weight"])
    return best_weight, result_frame


def plot_learning_curves(runs: list[TrainedRun], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for run in runs:
        if run.eval_history.empty:
            continue
        ax.plot(run.eval_history["iteration"], run.eval_history["train_mae"], label=f"{run.name} train", linewidth=1.2)
        ax.plot(run.eval_history["iteration"], run.eval_history["valid_mae"], label=f"{run.name} valid", linewidth=1.8)
    ax.set_title("CatBoost Learning Curves (MAE)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("MAE")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_tuning_curve(tuning_results: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(
        tuning_results["synthetic_weight"],
        tuning_results["valid_calibrated_mae"],
        marker="o",
        linewidth=1.8,
        label="Validation calibrated MAE",
    )
    ax.set_title("Synthetic Weight Search")
    ax.set_xlabel("Synthetic sample weight")
    ax.set_ylabel("Validation MAE")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_predicted_vs_true(runs: list[TrainedRun], output_path: Path) -> None:
    fig, axes = plt.subplots(1, len(runs), figsize=(7 * len(runs), 5.5), sharex=True, sharey=True)
    if len(runs) == 1:
        axes = [axes]

    lower = min(run.predictions.loc[run.predictions["split"] == "test", "ppm_true"].min() for run in runs)
    upper = max(run.predictions.loc[run.predictions["split"] == "test", "ppm_true"].max() for run in runs)

    for ax, run in zip(axes, runs):
        test_predictions = run.predictions.loc[run.predictions["split"] == "test"].copy()
        test_metrics = run.metrics.query("split == 'test' and metric_space == 'calibrated'").iloc[0]

        ax.scatter(
            test_predictions["ppm_true"],
            test_predictions["ppm_pred_calibrated"],
            alpha=0.68,
            s=28,
        )
        ax.plot([lower, upper], [lower, upper], linestyle="--", color="black", linewidth=1.2)
        ax.set_title(
            f"{run.name}\nMAE={test_metrics['mae']:.3f} | RMSE={test_metrics['rmse']:.3f} | R2={test_metrics['r2']:.3f}"
        )
        ax.set_xlabel("True ppm")
        ax.set_ylabel("Predicted ppm")
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def print_run_summary(run: TrainedRun) -> None:
    print(f"\n===== {run.name.upper()} =====")
    print(f"best_iteration: {run.best_iteration}")

    metrics = run.metrics.sort_values(["split", "metric_space"]).reset_index(drop=True)
    print(metrics.to_string(index=False))

    print("\nper-ppm test metrics:")
    ppm_metrics = run.per_ppm_metrics.sort_values(["metric_space", "ppm_true"]).reset_index(drop=True)
    print(ppm_metrics.to_string(index=False))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_real_curves = load_curve_dataset(TRAIN_REAL_PATH, "train_real")
    train_synthetic_curves = load_curve_dataset(
        TRAIN_SYNTHETIC_PATH,
        "train_synthetic",
        reference_real_meta=train_real_curves.meta,
    )
    val_real_curves = load_curve_dataset(VAL_REAL_PATH, "val_real")
    test_real_curves = load_curve_dataset(TEST_REAL_PATH, "test_real")

    train_real_features = build_feature_matrix(train_real_curves)
    train_synthetic_features = build_feature_matrix(train_synthetic_curves)
    val_real_features = build_feature_matrix(val_real_curves)
    test_real_features = build_feature_matrix(test_real_curves)

    feature_names = train_real_features.feature_names
    known_levels = np.sort(train_real_features.frame["ppm"].unique().astype(np.float32))

    chosen_weight, tuning_results = select_best_synthetic_weight(
        train_real=train_real_features,
        train_synthetic=train_synthetic_features,
        valid_real=val_real_features,
        feature_names=feature_names,
        known_levels=known_levels,
    )

    baseline_model = train_model(
        train_bundle=train_real_features,
        valid_bundle=val_real_features,
        feature_names=feature_names,
        sample_weight=None,
    )
    baseline_run = collect_run_outputs(
        name="baseline",
        model=baseline_model,
        train_bundle=train_real_features,
        valid_bundle=val_real_features,
        test_bundle=test_real_features,
        feature_names=feature_names,
        known_levels=known_levels,
        synthetic_weight=None,
    )

    augmented_frame = pd.concat(
        [train_real_features.frame, train_synthetic_features.frame],
        ignore_index=True,
    )
    augmented_train_bundle = FeatureBundle(
        name="train_augmented",
        frame=augmented_frame,
        feature_names=feature_names,
        scalar_feature_names=train_real_features.scalar_feature_names,
    )
    augmented_sample_weight = np.concatenate(
        [
            np.ones(len(train_real_features.frame), dtype=np.float32),
            np.full(len(train_synthetic_features.frame), chosen_weight, dtype=np.float32),
        ]
    )

    augmented_model = train_model(
        train_bundle=augmented_train_bundle,
        valid_bundle=val_real_features,
        feature_names=feature_names,
        sample_weight=augmented_sample_weight,
    )
    augmented_run = collect_run_outputs(
        name="augmented",
        model=augmented_model,
        train_bundle=augmented_train_bundle,
        valid_bundle=val_real_features,
        test_bundle=test_real_features,
        feature_names=feature_names,
        known_levels=known_levels,
        synthetic_weight=chosen_weight,
    )

    plot_learning_curves([baseline_run, augmented_run], OUTPUT_DIR / "learning_curves.png")
    plot_tuning_curve(tuning_results, OUTPUT_DIR / "synthetic_weight_tuning.png")
    plot_predicted_vs_true([baseline_run, augmented_run], OUTPUT_DIR / "predicted_vs_true.png")

    print("\nTraining finished.")
    print(f"selected synthetic weight: {chosen_weight:.4f}")
    print(f"plots saved to: {OUTPUT_DIR.resolve()}")

    print("\n===== SYNTHETIC WEIGHT SEARCH =====")
    print(tuning_results.to_string(index=False))

    print_run_summary(baseline_run)
    print_run_summary(augmented_run)

    baseline_test = baseline_run.metrics.query("split == 'test' and metric_space == 'calibrated'").iloc[0]
    augmented_test = augmented_run.metrics.query("split == 'test' and metric_space == 'calibrated'").iloc[0]

    print("\n===== FINAL TEST COMPARISON (CALIBRATED) =====")
    print(
        f"baseline : MAE={baseline_test['mae']:.6f} RMSE={baseline_test['rmse']:.6f} R2={baseline_test['r2']:.6f}"
    )
    print(
        f"augmented: MAE={augmented_test['mae']:.6f} RMSE={augmented_test['rmse']:.6f} R2={augmented_test['r2']:.6f}"
    )


if __name__ == "__main__":
    main()