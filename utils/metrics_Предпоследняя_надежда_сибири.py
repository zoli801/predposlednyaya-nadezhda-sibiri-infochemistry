from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CurveMetrics:
    mae: float
    rmse: float
    corr: float
    dtw: float
    epa_abs_err: float
    ipa_abs_err: float
    epc_abs_err: float
    ipc_abs_err: float
    delta_e_abs_err: float
    anodic_area_abs_err: float
    cathodic_area_abs_err: float


def _as_float_vector(values: np.ndarray | list[float]) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64).reshape(-1)
    if vector.size == 0:
        raise ValueError("Curve vector is empty")
    return vector


def corrcoef_safe(left: np.ndarray, right: np.ndarray) -> float:
    left = _as_float_vector(left)
    right = _as_float_vector(right)
    if left.size != right.size:
        raise ValueError("Curves must have the same length")
    left_centered = left - left.mean()
    right_centered = right - right.mean()
    denominator = np.linalg.norm(left_centered) * np.linalg.norm(right_centered)
    if denominator == 0:
        return 0.0
    return float(np.dot(left_centered, right_centered) / denominator)


def dtw_distance(left: np.ndarray, right: np.ndarray) -> float:
    left = _as_float_vector(left)
    right = _as_float_vector(right)
    prev = np.full(right.size + 1, np.inf, dtype=np.float64)
    curr = np.full(right.size + 1, np.inf, dtype=np.float64)
    prev[0] = 0.0
    for value_left in left:
        curr[0] = np.inf
        costs = np.abs(value_left - right)
        for index, cost in enumerate(costs, start=1):
            curr[index] = cost + min(curr[index - 1], prev[index], prev[index - 1])
        prev, curr = curr, prev
    return float(prev[-1] / (left.size + right.size))


def peak_features(potential_v: np.ndarray, current_a: np.ndarray) -> dict[str, float]:
    potential = _as_float_vector(potential_v)
    current = _as_float_vector(current_a)
    if potential.size != current.size:
        raise ValueError("Potential and current must have the same length")

    anodic_idx = int(np.argmax(current))
    cathodic_idx = int(np.argmin(current))
    half = current.size // 2

    return {
        "Epa": float(potential[anodic_idx]),
        "Ipa": float(current[anodic_idx]),
        "Epc": float(potential[cathodic_idx]),
        "Ipc": float(current[cathodic_idx]),
        "deltaE": float(abs(potential[anodic_idx] - potential[cathodic_idx])),
        "anodic_area": float(np.trapz(np.maximum(current[:half], 0.0), potential[:half])),
        "cathodic_area": float(np.trapz(np.minimum(current[half:], 0.0), potential[half:])),
    }


def compare_curves(
    potential_v: np.ndarray,
    real_current_a: np.ndarray,
    generated_current_a: np.ndarray,
) -> CurveMetrics:
    real = _as_float_vector(real_current_a)
    generated = _as_float_vector(generated_current_a)
    if real.size != generated.size:
        raise ValueError("Real and generated curves must have the same length")

    real_features = peak_features(potential_v, real)
    generated_features = peak_features(potential_v, generated)

    return CurveMetrics(
        mae=float(np.mean(np.abs(real - generated))),
        rmse=float(np.sqrt(np.mean((real - generated) ** 2))),
        corr=corrcoef_safe(real, generated),
        dtw=dtw_distance(real, generated),
        epa_abs_err=abs(real_features["Epa"] - generated_features["Epa"]),
        ipa_abs_err=abs(real_features["Ipa"] - generated_features["Ipa"]),
        epc_abs_err=abs(real_features["Epc"] - generated_features["Epc"]),
        ipc_abs_err=abs(real_features["Ipc"] - generated_features["Ipc"]),
        delta_e_abs_err=abs(real_features["deltaE"] - generated_features["deltaE"]),
        anodic_area_abs_err=abs(real_features["anodic_area"] - generated_features["anodic_area"]),
        cathodic_area_abs_err=abs(real_features["cathodic_area"] - generated_features["cathodic_area"]),
    )
