from __future__ import annotations

import logging
import re
import shutil
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, medfilt, peak_widths, savgol_filter

from descriptors_gen_Предпоследняя_Надежда_Сибири import (
    DESCRIPTOR_BASE_COLUMNS,
    QUANTUM_FP_COLUMNS,
    QUANTUM_PROPERTY_COLUMNS,
    generate_descriptor_table,
)
from project_paths import resolve_data_root, resolve_input_root

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LOGGER = logging.getLogger("training_batch_builder")

ROOT = Path(__file__).resolve().parent
INPUT_ROOT = resolve_input_root(ROOT)
OUTPUT_ROOT = ROOT / "output_data"
FIGURES_ROOT = OUTPUT_ROOT / "figures"

POINTS_PER_BRANCH = 256
CHUNK_SIZE = 400
MIN_CYCLE_POINTS = 50
MIN_BRANCH_POINTS = 12
MIN_VALID_BRANCH_RATIO = 0.85
PCA_SIGNAL_POINTS = 32
MAX_EXAMPLE_CYCLES = 6
CORRELATION_THRESHOLD = 0.98
FIGURE_DPI = 180

POINT_COLUMNS = [
    "cycle_uid",
    "source_file",
    "edf_name",
    "inhibitor_id",
    "inhibitor_num",
    "ppm",
    "cycle_number",
    "cr",
    "branch_id",
    "point_idx",
    "bn",
    "cn",
    "ws",
    "sc",
    "cs",
    "pe",
    "pi",
    "pq",
    "time_s",
    "potential_v",
    "potential_v_norm",
    "current_a",
    "current_a_smooth",
    "current_a_norm",
    "dI_dE",
    "current_center",
    "current_scale",
    *QUANTUM_PROPERTY_COLUMNS,
    *QUANTUM_FP_COLUMNS,
    *DESCRIPTOR_BASE_COLUMNS,
]
BATCH_DROP_COLUMNS = {"cycle_uid", "source_file", "edf_name", "inhibitor_id", "inhibitor_num"}
BATCH_POINT_COLUMNS = [column for column in POINT_COLUMNS if column not in BATCH_DROP_COLUMNS]


@dataclass
class ParsedCycle:
    meta: dict[str, Any]
    points: pd.DataFrame


@dataclass
class ParsedEDF:
    source_file: Path
    source_relpath: Path
    edf_stem: str
    inhibitor_id: str | None
    inhibitor_num: float
    ppm: float
    file_meta: dict[str, Any]
    cycles: list[ParsedCycle]


def to_number(value: Any) -> float | int | str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    text = text.replace(",", ".")
    try:
        if re.fullmatch(r"[-+]?\d+", text):
            return int(text)
        return float(text)
    except ValueError:
        return text


def safe_read_text(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp1251", "latin-1"):
        try:
            return path.read_text(encoding=encoding, errors="replace")
        except Exception:
            continue
    raise ValueError(f"Cannot read EDF file: {path}")


def extract_file_context(path: Path) -> tuple[str | None, float]:
    rel_text = path.as_posix()
    inhibitor_match = re.search(r"(inh_\d+)", rel_text)
    inhibitor_id = inhibitor_match.group(1) if inhibitor_match else None

    ppm_value = np.nan
    for part in path.parts:
        ppm_match = re.search(r"(\d+(?:\.\d+)?)\s*ppm", part, flags=re.IGNORECASE)
        if ppm_match:
            ppm_value = float(ppm_match.group(1))
            break

    return inhibitor_id, ppm_value


def time_reset_segments(points: list[tuple[float, float, float]]) -> list[tuple[int, int]]:
    if not points:
        return []

    times = np.asarray([row[0] for row in points], dtype=float)
    diffs = np.diff(times)
    resets = np.where(diffs < 0)[0] + 1
    boundaries = [0, *resets.tolist(), len(points)]
    return [(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]


def slice_points_by_counts(
    cycles_meta: list[dict[str, Any]],
    points: list[tuple[float, float, float]],
) -> list[pd.DataFrame]:
    if not cycles_meta:
        return [pd.DataFrame(points, columns=["time_s", "potential_v", "current_a"])]

    counts: list[int | None] = []
    for meta in cycles_meta:
        pc_value = meta.get("pc")
        pc_int = int(pc_value) if isinstance(pc_value, (int, float)) and float(pc_value) > 0 else None
        counts.append(pc_int)

    all_known = all(count is not None for count in counts)
    total_points = len(points)

    if all_known:
        known_counts = [int(count) for count in counts if count is not None]
        diff = total_points - sum(known_counts)
        if abs(diff) <= max(5, len(known_counts)):
            known_counts[-1] += diff
            segments: list[pd.DataFrame] = []
            start = 0
            for count in known_counts:
                stop = max(start, start + count)
                chunk = points[start:stop]
                segments.append(pd.DataFrame(chunk, columns=["time_s", "potential_v", "current_a"]))
                start = stop
            if start == total_points:
                return segments

    reset_segments = time_reset_segments(points)
    if len(reset_segments) == len(cycles_meta):
        segments = []
        for start, stop in reset_segments:
            segments.append(pd.DataFrame(points[start:stop], columns=["time_s", "potential_v", "current_a"]))
        return segments

    if all_known and sum(int(count or 0) for count in counts) >= total_points:
        segments = []
        start = 0
        for idx, count in enumerate(counts):
            count_int = int(count or 0)
            stop = total_points if idx == len(counts) - 1 else min(total_points, start + count_int)
            segments.append(pd.DataFrame(points[start:stop], columns=["time_s", "potential_v", "current_a"]))
            start = stop
        return segments

    LOGGER.warning(
        "Could not align EDF points to declared cycles cleanly, fallback to a single cycle (%s points, %s cycles).",
        total_points,
        len(cycles_meta),
    )
    return [pd.DataFrame(points, columns=["time_s", "potential_v", "current_a"])]


def parse_edf_file(path: Path, data_root: Path) -> ParsedEDF:
    path = path.resolve()
    data_root = data_root.resolve()
    text = safe_read_text(path)
    source_relpath = path.relative_to(data_root)
    inhibitor_id, ppm = extract_file_context(source_relpath)
    inhibitor_num = float(inhibitor_id.split("_")[1]) if inhibitor_id else np.nan

    file_meta: dict[str, Any] = {}
    cycles_meta: list[dict[str, Any]] = []
    current_cycle: dict[str, Any] | None = None
    points: list[tuple[float, float, float]] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.lower().startswith("dp"):
            values = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line.replace(",", "."))
            if len(values) >= 3:
                try:
                    points.append((float(values[0]), float(values[1]), float(values[2])))
                except ValueError:
                    continue
            continue

        parts = line.split(maxsplit=1)
        key = parts[0].lower()
        value = parts[1].strip() if len(parts) > 1 else ""
        parsed = to_number(value)

        if key == "cy":
            current_cycle = {"cy": int(parsed) if isinstance(parsed, (int, float)) else parsed}
            cycles_meta.append(current_cycle)
            continue

        if current_cycle is None:
            if key in {"bn", "cn", "da", "ti", "us", "is", "bi"}:
                file_meta[key] = parsed
            continue

        if key in {"cr", "sc", "cs", "ws", "pc", "pe", "pi", "pq"}:
            current_cycle[key] = parsed

    cycle_frames = slice_points_by_counts(cycles_meta, points)
    parsed_cycles: list[ParsedCycle] = []

    if not cycles_meta:
        cycles_meta = [{"cy": 1}]

    for idx, frame in enumerate(cycle_frames):
        meta = cycles_meta[idx] if idx < len(cycles_meta) else {"cy": idx + 1}
        parsed_cycles.append(ParsedCycle(meta=meta, points=frame))

    return ParsedEDF(
        source_file=path,
        source_relpath=source_relpath,
        edf_stem=path.stem,
        inhibitor_id=inhibitor_id,
        inhibitor_num=inhibitor_num,
        ppm=ppm,
        file_meta=file_meta,
        cycles=parsed_cycles,
    )


def smooth_signal(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return values.copy()

    kernel = 5 if len(values) >= 5 else (3 if len(values) >= 3 else 1)
    filtered = medfilt(values, kernel_size=kernel) if kernel > 1 else values.copy()

    if len(values) < 7:
        return filtered

    window = min(21, len(values) if len(values) % 2 == 1 else len(values) - 1)
    if window < 5:
        return filtered

    poly_order = 3 if window >= 7 else 2
    try:
        return savgol_filter(filtered, window_length=window, polyorder=poly_order, mode="interp")
    except Exception:
        return filtered


def robust_center_scale(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    center = float(np.nanmedian(values))
    q25 = float(np.nanpercentile(values, 25))
    q75 = float(np.nanpercentile(values, 75))
    scale = q75 - q25
    if not np.isfinite(scale) or scale <= 0:
        scale = float(np.nanstd(values))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return center, scale


def split_cycle_branches(cycle_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    potentials = cycle_df["potential_v"].to_numpy(dtype=float)
    if len(potentials) < 6:
        return cycle_df.copy(), cycle_df.iloc[0:0].copy()

    window = min(31, len(potentials) if len(potentials) % 2 == 1 else len(potentials) - 1)
    if window >= 5:
        try:
            smooth_potential = savgol_filter(potentials, window_length=window, polyorder=3 if window >= 7 else 2, mode="interp")
        except Exception:
            smooth_potential = potentials
    else:
        smooth_potential = potentials

    derivative = np.gradient(smooth_potential)
    sign = np.sign(derivative)

    for idx in range(1, len(sign)):
        if sign[idx] == 0:
            sign[idx] = sign[idx - 1]
    for idx in range(len(sign) - 2, -1, -1):
        if sign[idx] == 0:
            sign[idx] = sign[idx + 1]

    if np.all(sign == 0):
        midpoint = len(cycle_df) // 2
        return cycle_df.iloc[:midpoint].copy(), cycle_df.iloc[midpoint:].copy()

    forward = cycle_df[sign >= 0].copy()
    reverse = cycle_df[sign < 0].copy()

    if forward.empty or reverse.empty:
        midpoint = len(cycle_df) // 2
        return cycle_df.iloc[:midpoint].copy(), cycle_df.iloc[midpoint:].copy()

    return forward, reverse


def interpolate_branch(branch_df: pd.DataFrame, potential_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    branch_df = branch_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["potential_v", "time_s", "current_a_raw", "current_a_smooth"])
    if len(branch_df) < MIN_BRANCH_POINTS:
        return None

    grouped = (
        branch_df.sort_values("potential_v", kind="stable")
        .groupby("potential_v", as_index=False)
        .agg({"time_s": "mean", "current_a_raw": "mean", "current_a_smooth": "mean"})
    )
    if len(grouped) < MIN_BRANCH_POINTS:
        return None

    x = grouped["potential_v"].to_numpy(dtype=float)
    time_values = grouped["time_s"].to_numpy(dtype=float)
    raw_values = grouped["current_a_raw"].to_numpy(dtype=float)
    smooth_values = grouped["current_a_smooth"].to_numpy(dtype=float)

    valid = (potential_grid >= x.min()) & (potential_grid <= x.max())
    valid_ratio = float(np.mean(valid))
    if valid_ratio < MIN_VALID_BRANCH_RATIO:
        return None

    interp_time = np.interp(potential_grid, x, time_values)
    interp_raw = np.interp(potential_grid, x, raw_values)
    interp_smooth = np.interp(potential_grid, x, smooth_values)
    return interp_time, interp_raw, interp_smooth, valid_ratio


def cycle_uid_for(source_relpath: Path, cycle_number: int) -> str:
    base = source_relpath.with_suffix("").as_posix().replace("/", "__")
    return f"{base}__cy_{int(cycle_number):03d}"


def load_descriptors() -> tuple[pd.DataFrame, str, str]:
    descriptor_df, descriptor_source, quantum_source = generate_descriptor_table(output_root=OUTPUT_ROOT)
    return descriptor_df, descriptor_source, quantum_source


def describe_cycle(
    prepared_cycle: pd.DataFrame,
    raw_noise: np.ndarray,
) -> dict[str, float]:
    features: dict[str, float] = {}
    forward_frame = prepared_cycle[prepared_cycle["branch_id"] == 0].copy()
    reverse_frame = prepared_cycle[prepared_cycle["branch_id"] == 1].copy()
    fwd_grid = forward_frame["potential_v"].to_numpy(dtype=float)
    rev_grid = reverse_frame["potential_v"].to_numpy(dtype=float)
    fwd = forward_frame["current_a_smooth"].to_numpy(dtype=float)
    rev = reverse_frame["current_a_smooth"].to_numpy(dtype=float)

    if len(fwd):
        ipa_idx = int(np.nanargmax(fwd))
        features["Epa"] = float(fwd_grid[ipa_idx])
        features["Ipa"] = float(fwd[ipa_idx])
        features["area_anodic"] = float(np.trapezoid(fwd, fwd_grid))
    else:
        features["Epa"] = np.nan
        features["Ipa"] = np.nan
        features["area_anodic"] = np.nan

    if len(rev):
        ipc_idx = int(np.nanargmin(rev))
        features["Epc"] = float(rev_grid[ipc_idx])
        features["Ipc"] = float(rev[ipc_idx])
        features["area_cathodic"] = float(np.trapezoid(rev, rev_grid))
    else:
        features["Epc"] = np.nan
        features["Ipc"] = np.nan
        features["area_cathodic"] = np.nan

    if np.isfinite(features["Epa"]) and np.isfinite(features["Epc"]):
        features["delta_E"] = float(features["Epa"] - features["Epc"])
    else:
        features["delta_E"] = np.nan

    if len(fwd) and len(rev):
        branch_gap = np.abs(fwd - rev)
        features["hysteresis_area"] = float(np.trapezoid(branch_gap, fwd_grid))
        features["hysteresis_mean_gap"] = float(np.nanmean(branch_gap))
        features["hysteresis_max_gap"] = float(np.nanmax(branch_gap))
        features["hysteresis_signed_area"] = float(np.trapezoid(fwd - rev, fwd_grid))
        if len(fwd) > 1 and np.nanstd(fwd) > 0 and np.nanstd(rev) > 0:
            features["hysteresis_branch_corr"] = float(np.corrcoef(fwd, rev)[0, 1])
        else:
            features["hysteresis_branch_corr"] = np.nan
    else:
        features["hysteresis_area"] = np.nan
        features["hysteresis_mean_gap"] = np.nan
        features["hysteresis_max_gap"] = np.nan
        features["hysteresis_signed_area"] = np.nan
        features["hysteresis_branch_corr"] = np.nan

    if np.isfinite(features["area_anodic"]) and np.isfinite(features["area_cathodic"]) and features["area_cathodic"] != 0:
        features["area_ratio_anodic_to_cathodic"] = float(features["area_anodic"] / features["area_cathodic"])
    else:
        features["area_ratio_anodic_to_cathodic"] = np.nan

    peak_count = 0
    prominences: list[float] = []
    widths: list[float] = []
    grid_step = float(fwd_grid[1] - fwd_grid[0]) if len(fwd_grid) > 1 else np.nan

    for values in (fwd, -rev):
        if len(values) < 5:
            continue
        prominence_threshold = max(float(np.nanstd(values)) * 0.2, 1e-12)
        peaks, peak_props = find_peaks(values, prominence=prominence_threshold)
        peak_count += len(peaks)
        prominences.extend(list(peak_props.get("prominences", [])))
        if len(peaks):
            try:
                widths_idx = peak_widths(values, peaks, rel_height=0.5)[0]
                widths.extend(list(widths_idx * grid_step))
            except Exception:
                pass

    features["peak_count"] = float(peak_count)
    features["peak_prominence"] = float(np.nanmax(prominences)) if prominences else np.nan
    features["peak_width"] = float(np.nanmax(widths)) if widths else np.nan

    combined_x = np.concatenate([fwd_grid, rev_grid])
    combined_y = np.concatenate([fwd, rev])
    edge_count = max(3, int(len(combined_x) * 0.1))
    edge_x = np.concatenate([combined_x[:edge_count], combined_x[-edge_count:]])
    edge_y = np.concatenate([combined_y[:edge_count], combined_y[-edge_count:]])
    try:
        slope, offset = np.polyfit(edge_x, edge_y, 1)
        features["baseline_slope"] = float(slope)
        features["baseline_offset"] = float(offset)
    except Exception:
        features["baseline_slope"] = np.nan
        features["baseline_offset"] = np.nan

    noise_std = float(np.nanstd(raw_noise)) if len(raw_noise) else np.nan
    signal_range = float(np.nanmax(combined_y) - np.nanmin(combined_y)) if len(combined_y) else np.nan
    features["noise_std"] = noise_std
    features["signal_range"] = signal_range
    features["snr"] = float(signal_range / noise_std) if np.isfinite(noise_std) and noise_std > 0 else np.nan
    return features


def prepare_cycle(
    parsed_edf: ParsedEDF,
    cycle: ParsedCycle,
    potential_grid: np.ndarray,
    static_features: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]] | None:
    cycle_number = int(cycle.meta.get("cy", 1)) if cycle.meta.get("cy") is not None else 1
    cycle_uid = cycle_uid_for(parsed_edf.source_relpath, cycle_number)

    raw_df = cycle.points.copy()
    if raw_df.empty:
        return None

    raw_df = raw_df.apply(pd.to_numeric, errors="coerce")
    nan_point_count = int(raw_df.isna().any(axis=1).sum())
    raw_df = raw_df.replace([np.inf, -np.inf], np.nan).dropna(subset=["time_s", "potential_v", "current_a"])
    duplicate_point_count = int(raw_df.duplicated(subset=["time_s", "potential_v", "current_a"], keep="first").sum())
    raw_df = raw_df.drop_duplicates(subset=["time_s", "potential_v", "current_a"], keep="first")
    raw_df = raw_df.sort_values("time_s", kind="stable").reset_index(drop=True)

    if len(raw_df) < MIN_CYCLE_POINTS:
        return None

    is_time_monotonic = bool(np.all(np.diff(raw_df["time_s"].to_numpy(dtype=float)) >= 0))
    raw_currents = raw_df["current_a"].to_numpy(dtype=float)
    center_raw = float(np.nanmedian(raw_currents))
    mad_raw = float(np.nanmedian(np.abs(raw_currents - center_raw)))
    if not np.isfinite(mad_raw) or mad_raw <= 0:
        mad_raw = float(np.nanstd(raw_currents))
    if not np.isfinite(mad_raw) or mad_raw <= 0:
        mad_raw = 1.0

    outlier_mask = np.abs(raw_currents - center_raw) > 8.0 * mad_raw
    outlier_point_count = int(np.sum(outlier_mask))
    corrected_current = raw_currents.copy()
    if outlier_point_count:
        median_reference = medfilt(corrected_current, kernel_size=5 if len(corrected_current) >= 5 else 3)
        corrected_current[outlier_mask] = median_reference[outlier_mask]

    raw_df["current_a_raw"] = corrected_current
    raw_df["current_a_smooth"] = smooth_signal(corrected_current)

    forward_raw, reverse_raw = split_cycle_branches(raw_df)
    forward_interp = interpolate_branch(forward_raw, potential_grid)
    reverse_interp = interpolate_branch(reverse_raw, potential_grid)
    if forward_interp is None or reverse_interp is None:
        return None

    fwd_time, fwd_raw, fwd_smooth, fwd_ratio = forward_interp
    rev_time, rev_raw, rev_smooth, rev_ratio = reverse_interp

    current_center, current_scale = robust_center_scale(np.concatenate([fwd_smooth, rev_smooth]))
    fwd_norm = (fwd_smooth - current_center) / current_scale
    rev_norm = (rev_smooth - current_center) / current_scale
    fwd_d = np.gradient(fwd_smooth, potential_grid)
    rev_d = np.gradient(rev_smooth, potential_grid)
    potential_norm = np.linspace(-1.0, 1.0, len(potential_grid))

    point_rows: list[dict[str, Any]] = []
    for branch_id, time_values, raw_values, smooth_values, norm_values, deriv_values in (
        (0, fwd_time, fwd_raw, fwd_smooth, fwd_norm, fwd_d),
        (1, rev_time, rev_raw, rev_smooth, rev_norm, rev_d),
    ):
        for point_idx, potential_value in enumerate(potential_grid):
            point_rows.append(
                {
                    "cycle_uid": cycle_uid,
                    "source_file": parsed_edf.source_relpath.as_posix(),
                    "edf_name": parsed_edf.edf_stem,
                    "inhibitor_id": parsed_edf.inhibitor_id,
                    "inhibitor_num": float(parsed_edf.inhibitor_num),
                    "ppm": float(parsed_edf.ppm),
                    "cycle_number": cycle_number,
                    "cr": cycle.meta.get("cr", np.nan),
                    "bn": parsed_edf.file_meta.get("bn", np.nan),
                    "cn": parsed_edf.file_meta.get("cn", np.nan),
                    "ws": cycle.meta.get("ws", np.nan),
                    "sc": cycle.meta.get("sc", np.nan),
                    "cs": cycle.meta.get("cs", np.nan),
                    "pe": cycle.meta.get("pe", np.nan),
                    "pi": cycle.meta.get("pi", np.nan),
                    "pq": cycle.meta.get("pq", np.nan),
                    "branch_id": branch_id,
                    "point_idx": point_idx,
                    "potential_v": float(potential_value),
                    "potential_v_norm": float(potential_norm[point_idx]),
                    "time_s": float(time_values[point_idx]),
                    "current_a": float(raw_values[point_idx]),
                    "current_a_smooth": float(smooth_values[point_idx]),
                    "current_a_norm": float(norm_values[point_idx]),
                    "dI_dE": float(deriv_values[point_idx]),
                    "current_center": float(current_center),
                    "current_scale": float(current_scale),
                    **static_features,
                }
            )

    prepared_cycle = pd.DataFrame(point_rows)
    raw_noise = raw_df["current_a_raw"].to_numpy(dtype=float) - raw_df["current_a_smooth"].to_numpy(dtype=float)
    features = describe_cycle(prepared_cycle, raw_noise)
    signal_profile = build_signal_profile(prepared_cycle)
    raw_potential = raw_df["potential_v"].to_numpy(dtype=float)

    cycle_info: dict[str, Any] = {
        "cycle_uid": cycle_uid,
        "source_file": parsed_edf.source_relpath.as_posix(),
        "edf_name": parsed_edf.edf_stem,
        "inhibitor_id": parsed_edf.inhibitor_id,
        "inhibitor_num": float(parsed_edf.inhibitor_num),
        "ppm": float(parsed_edf.ppm),
        "cycle_number": cycle_number,
        "cr": cycle.meta.get("cr", np.nan),
        "sc": cycle.meta.get("sc", np.nan),
        "cs": cycle.meta.get("cs", np.nan),
        "bn": parsed_edf.file_meta.get("bn", np.nan),
        "cn": parsed_edf.file_meta.get("cn", np.nan),
        "ws": cycle.meta.get("ws", np.nan),
        "pc_expected": cycle.meta.get("pc", np.nan),
        "pe": cycle.meta.get("pe", np.nan),
        "pi": cycle.meta.get("pi", np.nan),
        "pq": cycle.meta.get("pq", np.nan),
        "raw_point_count": int(len(raw_df)),
        "nan_point_count": nan_point_count,
        "duplicate_point_count": duplicate_point_count,
        "outlier_point_count": outlier_point_count,
        "is_time_monotonic": int(is_time_monotonic),
        "point_count_ok": int(len(raw_df) >= MIN_CYCLE_POINTS),
        "cycle_duration_s": float(raw_df["time_s"].max() - raw_df["time_s"].min()),
        "potential_min_raw": float(np.nanmin(raw_potential)),
        "potential_max_raw": float(np.nanmax(raw_potential)),
        "potential_range_raw": float(np.nanmax(raw_potential) - np.nanmin(raw_potential)),
        "current_min_raw": float(np.nanmin(corrected_current)),
        "current_max_raw": float(np.nanmax(corrected_current)),
        "current_range_raw": float(np.nanmax(corrected_current) - np.nanmin(corrected_current)),
        "nan_point_ratio": float(nan_point_count / max(len(cycle.points), 1)),
        "outlier_point_ratio": float(outlier_point_count / max(len(raw_df), 1)),
        "valid_forward_ratio": float(fwd_ratio),
        "valid_reverse_ratio": float(rev_ratio),
        "current_center": float(current_center),
        "current_scale": float(current_scale),
    }
    cycle_info.update(features)
    return prepared_cycle, cycle_info, signal_profile


def grid_from_ranges(cycle_ranges: list[tuple[float, float]]) -> np.ndarray:
    if not cycle_ranges:
        return np.linspace(-1.0, 1.0, POINTS_PER_BRANCH, dtype=np.float64)

    minima = np.asarray([row[0] for row in cycle_ranges], dtype=float)
    maxima = np.asarray([row[1] for row in cycle_ranges], dtype=float)

    lower = float(np.nanquantile(minima, 0.75))
    upper = float(np.nanquantile(maxima, 0.25))

    if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
        lower = float(np.nanmin(minima))
        upper = float(np.nanmax(maxima))

    if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
        lower, upper = -1.0, 1.0

    return np.linspace(lower, upper, POINTS_PER_BRANCH, dtype=np.float64)


def batch_dir_for(batch_root: Path, relpath: Path) -> Path:
    return batch_root / relpath.with_suffix("")


def write_chunked_batches(df: pd.DataFrame, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    chunk_count = 0
    for chunk_idx, start in enumerate(range(0, len(df), CHUNK_SIZE), start=1):
        chunk = df.iloc[start : start + CHUNK_SIZE].copy()
        keep_columns = [column for column in BATCH_POINT_COLUMNS if column in chunk.columns]
        chunk = chunk[keep_columns]
        chunk.to_csv(out_dir / f"chunk_{chunk_idx:04d}.csv", index=False, encoding="utf-8")
        chunk_count += 1
    return chunk_count


def build_signal_profile(prepared_cycle: pd.DataFrame) -> dict[str, Any]:
    profile: dict[str, Any] = {
        "cycle_uid": prepared_cycle["cycle_uid"].iloc[0],
    }

    for prefix, branch_id in (("fwd", 0), ("rev", 1)):
        branch = prepared_cycle[prepared_cycle["branch_id"] == branch_id].sort_values("point_idx", kind="stable")
        profile[f"{prefix}_points"] = int(len(branch))
        if branch.empty:
            continue

        currents = branch["current_a_smooth"].to_numpy(dtype=float)
        currents_norm = branch["current_a_norm"].to_numpy(dtype=float)
        derivatives = branch["dI_dE"].to_numpy(dtype=float)

        profile[f"{prefix}_current_mean"] = float(np.nanmean(currents))
        profile[f"{prefix}_current_std"] = float(np.nanstd(currents))
        profile[f"{prefix}_current_norm_mean"] = float(np.nanmean(currents_norm))
        profile[f"{prefix}_current_norm_std"] = float(np.nanstd(currents_norm))

        for point_idx, (_, row) in enumerate(branch.iterrows()):
            profile[f"{prefix}_current_norm_{point_idx:03d}"] = float(row["current_a_norm"])
            profile[f"{prefix}_dI_dE_{point_idx:03d}"] = float(row["dI_dE"])

        derivative_q95 = float(np.nanpercentile(np.abs(derivatives), 95)) if len(derivatives) else np.nan
        profile[f"{prefix}_derivative_q95"] = derivative_q95

    return profile


def summarize_numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    numeric_df = df.select_dtypes(include=[np.number]).copy()
    if numeric_df.empty:
        return pd.DataFrame()

    summary = numeric_df.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
    summary.index.name = "feature"
    return summary.reset_index()


def select_correlated_features(
    df: pd.DataFrame,
    threshold: float,
    protected_columns: set[str] | None = None,
) -> tuple[list[str], pd.DataFrame]:
    if df.empty:
        return [], pd.DataFrame(columns=["feature", "correlated_with", "abs_correlation"])

    protected_columns = protected_columns or set()
    corr = df.corr().abs()
    original_order = list(df.columns)
    ordered_columns = [column for column in original_order if column in protected_columns] + [
        column for column in original_order if column not in protected_columns
    ]

    kept: list[str] = []
    dropped_rows: list[dict[str, Any]] = []
    for column in ordered_columns:
        if column not in corr.columns:
            continue

        partner = None
        partner_corr = np.nan
        for kept_column in kept:
            value = corr.loc[kept_column, column]
            if np.isfinite(value) and value >= threshold:
                partner = kept_column
                partner_corr = float(value)
                break

        if partner is None:
            kept.append(column)
            continue

        dropped_rows.append(
            {
                "feature": column,
                "correlated_with": partner,
                "abs_correlation": partner_corr,
            }
        )

    kept_set = set(kept)
    kept_in_original_order = [column for column in original_order if column in kept_set]
    dropped_df = pd.DataFrame(dropped_rows)
    return kept_in_original_order, dropped_df


def compute_pca_projection(df: pd.DataFrame, feature_columns: list[str]) -> tuple[np.ndarray, np.ndarray] | None:
    usable_columns = [column for column in feature_columns if column in df.columns]
    if len(usable_columns) < 2 or len(df) < 2:
        return None

    matrix = df[usable_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if matrix.size == 0:
        return None

    col_means = np.nanmean(matrix, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    nan_mask = ~np.isfinite(matrix)
    if nan_mask.any():
        matrix[nan_mask] = np.take(col_means, np.where(nan_mask)[1])

    col_stds = np.nanstd(matrix, axis=0)
    valid_columns = np.isfinite(col_stds) & (col_stds > 0)
    if int(np.sum(valid_columns)) < 2:
        return None

    matrix = matrix[:, valid_columns]
    matrix = (matrix - matrix.mean(axis=0, keepdims=True)) / matrix.std(axis=0, keepdims=True)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)

    _, singular_values, vt = np.linalg.svd(matrix, full_matrices=False)
    components = vt[:2].T
    transformed = matrix @ components

    explained = singular_values**2
    explained_ratio = explained / explained.sum() if np.sum(explained) > 0 else np.zeros_like(explained)
    return transformed[:, :2], explained_ratio[:2]


def save_signal_distribution_figure(cycle_features_df: pd.DataFrame, out_path: Path) -> None:
    if cycle_features_df.empty:
        return

    columns = [
        ("raw_point_count", "Points per cycle"),
        ("noise_std", "Noise std"),
        ("peak_count", "Peak count"),
        ("delta_E", "Delta E"),
        ("Epa", "Epa"),
        ("Ipa", "Ipa"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    for axis, (column, title) in zip(axes.flat, columns):
        series = pd.to_numeric(cycle_features_df[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if series.empty:
            axis.set_visible(False)
            continue
        axis.hist(series, bins=min(40, max(10, int(np.sqrt(len(series))))), color="#1f77b4", alpha=0.85, edgecolor="white")
        axis.set_title(title)
        axis.grid(alpha=0.25)

    fig.suptitle("Signal parameter distributions")
    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def save_signal_examples_figure(example_cycles: list[tuple[pd.DataFrame, dict[str, Any]]], out_path: Path) -> None:
    if not example_cycles:
        return

    ncols = 2
    nrows = int(np.ceil(len(example_cycles) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows), squeeze=False)

    for axis in axes.flat:
        axis.set_visible(False)

    for axis, (prepared_cycle, cycle_info) in zip(axes.flat, example_cycles):
        axis.set_visible(True)
        for prefix, branch_id, color in (("anodic", 0, "#d62728"), ("cathodic", 1, "#1f77b4")):
            branch = prepared_cycle[prepared_cycle["branch_id"] == branch_id].sort_values("point_idx", kind="stable")
            if branch.empty:
                continue
            axis.plot(
                branch["potential_v"].to_numpy(dtype=float),
                branch["current_a_smooth"].to_numpy(dtype=float),
                lw=1.5,
                label=prefix,
                color=color,
            )
        axis.set_title(
            f"{cycle_info.get('inhibitor_id', 'unknown')} | {cycle_info.get('ppm', np.nan)} ppm | "
            f"cycle {cycle_info.get('cycle_number', np.nan)} | SNR {cycle_info.get('snr', np.nan):.2f}"
        )
        axis.set_xlabel("Potential, V")
        axis.set_ylabel("Current, A")
        axis.grid(alpha=0.25)
        axis.legend(loc="best")

    fig.suptitle("Aligned smoothed voltammogram examples")
    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def save_feature_correlation_figure(cycle_features_df: pd.DataFrame, out_path: Path) -> None:
    if cycle_features_df.empty:
        return

    interesting_columns = [
        "ppm",
        "cycle_number",
        "raw_point_count",
        "potential_range_raw",
        "current_range_raw",
        "Epa",
        "Ipa",
        "Epc",
        "Ipc",
        "delta_E",
        "area_anodic",
        "area_cathodic",
        "hysteresis_area",
        "hysteresis_mean_gap",
        "hysteresis_max_gap",
        "peak_count",
        "peak_prominence",
        "peak_width",
        "noise_std",
        "snr",
        "MolWt",
        "MolLogP",
        "TPSA",
        "NumHDonors",
        "NumHAcceptors",
        "RingCount",
        "NumAromaticRings",
        "quantum_mu",
        "quantum_alpha",
        "quantum_homo",
        "quantum_lumo",
        "quantum_gap",
    ]
    usable = [column for column in interesting_columns if column in cycle_features_df.columns]
    if len(usable) < 2:
        return

    corr = cycle_features_df[usable].apply(pd.to_numeric, errors="coerce").corr()
    if corr.empty:
        return

    fig, axis = plt.subplots(figsize=(0.55 * len(usable) + 4, 0.55 * len(usable) + 3))
    image = axis.imshow(corr.to_numpy(dtype=float), cmap="coolwarm", vmin=-1.0, vmax=1.0)
    axis.set_xticks(range(len(usable)))
    axis.set_yticks(range(len(usable)))
    axis.set_xticklabels(usable, rotation=60, ha="right")
    axis.set_yticklabels(usable)
    axis.set_title("Correlation heatmap for scalar features")
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def save_final_projection_figure(final_feature_df: pd.DataFrame, scalar_columns: list[str], out_path: Path) -> None:
    if final_feature_df.empty:
        return

    downsample_idx = np.linspace(0, POINTS_PER_BRANCH - 1, PCA_SIGNAL_POINTS, dtype=int)
    signal_columns = [
        f"{prefix}_current_norm_{idx:03d}"
        for prefix in ("fwd", "rev")
        for idx in downsample_idx
        if f"{prefix}_current_norm_{idx:03d}" in final_feature_df.columns
    ]
    projection_columns = [column for column in scalar_columns if column in final_feature_df.columns] + signal_columns
    pca_result = compute_pca_projection(final_feature_df, projection_columns)
    if pca_result is None:
        return

    embedding, explained = pca_result
    projection_df = final_feature_df.copy()
    projection_df["pc1"] = embedding[:, 0]
    projection_df["pc2"] = embedding[:, 1]

    fig, axis = plt.subplots(figsize=(10, 7))
    categories = projection_df["inhibitor_id"].fillna("unknown").astype(str)
    unique_categories = list(pd.unique(categories))
    colors = plt.get_cmap("tab10", max(len(unique_categories), 1))

    for idx, category in enumerate(unique_categories):
        mask = categories == category
        axis.scatter(
            projection_df.loc[mask, "pc1"],
            projection_df.loc[mask, "pc2"],
            s=24,
            alpha=0.75,
            color=colors(idx),
            label=category,
        )

    axis.set_xlabel(f"PC1 ({explained[0] * 100:.1f}% var)")
    axis.set_ylabel(f"PC2 ({explained[1] * 100:.1f}% var)")
    axis.set_title("Final feature distribution (PCA projection)")
    axis.grid(alpha=0.25)
    axis.legend(title="Inhibitor", loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def write_preprocessing_report(
    out_path: Path,
    manifest_df: pd.DataFrame,
    cycle_features_df: pd.DataFrame,
    final_feature_df: pd.DataFrame,
    selected_feature_df: pd.DataFrame,
    feature_selection_df: pd.DataFrame,
    potential_grid: np.ndarray,
    descriptor_source: str,
    quantum_source: str,
) -> None:
    cycles_saved = int(len(cycle_features_df))
    files_total = int(len(manifest_df))
    files_with_data = int((manifest_df["cycles_saved"] > 0).sum()) if not manifest_df.empty else 0
    outlier_share = (
        float(cycle_features_df["outlier_point_count"].sum() / cycle_features_df["raw_point_count"].sum())
        if cycles_saved and float(cycle_features_df["raw_point_count"].sum()) > 0
        else 0.0
    )
    nan_share = (
        float(cycle_features_df["nan_point_count"].sum() / cycle_features_df["raw_point_count"].sum())
        if cycles_saved and float(cycle_features_df["raw_point_count"].sum()) > 0
        else 0.0
    )

    lines = [
        "# Предобработка ВАХ-данных",
        "",
        "## 1. Статистический анализ",
        f"- Обработано EDF-файлов: {files_total}, с валидными циклами: {files_with_data}.",
        f"- Сохранено циклов: {cycles_saved}. Общая сетка потенциалов: {len(potential_grid)} точек на ветвь в диапазоне [{potential_grid[0]:.6f}, {potential_grid[-1]:.6f}] В.",
        "- По каждому циклу рассчитаны распределения числа точек, диапазонов потенциалов и токов, шума, числа пиков и характеристик гистерезиса.",
        "",
        "## 2. Очистка и нормализация",
        f"- Пропущенные значения и бесконечности удаляются на уровне исходного EDF; доля строк с NaN до очистки: {nan_share:.4%}.",
        f"- Выбросы по току определяются через MAD-критерий |I - median(I)| > 8 * MAD и заменяются локальной медианой; доля исправленных точек: {outlier_share:.4%}.",
        "- Для подавления импульсного шума сначала применяется медианная фильтрация, затем сглаживание Савицкого-Голея. Такая связка хорошо сохраняет положение и форму электрохимических пиков.",
        "- Нормализация выполнена как robust z-score: центр = median(I), масштаб = IQR(I). Это устойчивее к редким выбросам, чем min-max и классический z-score.",
        "",
        "## 3. Выравнивание по длине и потенциалу",
        "- Анодная и катодная ветви автоматически разделяются по знаку производной потенциала.",
        f"- Каждая ветвь интерполируется на общую равномерную сетку из {len(potential_grid)} точек линейной интерполяцией.",
        f"- Сетка строится по перекрывающемуся диапазону экспериментов: нижняя граница = 75-й процентиль минимумов, верхняя = 25-й процентиль максимумов; циклы с покрытием ниже {MIN_VALID_BRANCH_RATIO:.0%} отбрасываются.",
        "",
        "## 4. Извлечение характеристик",
        "- Для каждого цикла автоматически извлекаются Epa, Ipa, Epc, Ipc, delta_E, площади анодной и катодной ветвей, площадь/амплитуда/корреляция гистерезиса, метрики шума и параметры базовой линии.",
        "",
        "## 5. Химические дескрипторы",
        f"- RDKit/кэш-дескрипторы сохранены отдельно. Источник структурных признаков: {descriptor_source}. Источник квантовых признаков: {quantum_source}.",
        "- Используются физико-химические признаки, отражающие размер, полярность, донорно-акцепторные свойства, ароматичность и частичные заряды молекул.",
        "",
        "## 6. Финальный набор признаков",
        f"- Полный цикл-уровневый датасет: {len(final_feature_df)} строк, {len(final_feature_df.columns)} столбцов.",
        f"- После отбора сильно коррелированных скалярных признаков осталось {len(selected_feature_df.columns)} столбцов; удалено {len(feature_selection_df)} признаков с |r| >= {CORRELATION_THRESHOLD:.2f}.",
        "- Визуализации сохранены в output_data/figures: распределения, примеры выровненных кривых, тепловая карта корреляций и PCA-проекция итогового пространства признаков.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def process_all_files() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    output_batches = OUTPUT_ROOT / "batches"
    output_prepared = OUTPUT_ROOT / "prepared_data.csv"
    output_cycles = OUTPUT_ROOT / "cycle_features.csv"
    output_manifest = OUTPUT_ROOT / "batch_manifest.csv"
    output_descriptors = OUTPUT_ROOT / "descriptors.csv"
    output_final_features = OUTPUT_ROOT / "final_feature_dataset.csv"
    output_final_features_selected = OUTPUT_ROOT / "final_feature_dataset_selected.csv"
    output_feature_correlation = OUTPUT_ROOT / "feature_correlation.csv"
    output_feature_selection = OUTPUT_ROOT / "feature_selection.csv"
    output_signal_stats = OUTPUT_ROOT / "signal_statistics.csv"
    output_group_stats = OUTPUT_ROOT / "group_feature_statistics.csv"
    output_potential_grid = OUTPUT_ROOT / "potential_grid.csv"
    output_report = OUTPUT_ROOT / "preprocessing_report.md"

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for path in (
        output_prepared,
        output_cycles,
        output_manifest,
        output_descriptors,
        output_final_features,
        output_final_features_selected,
        output_feature_correlation,
        output_feature_selection,
        output_signal_stats,
        output_group_stats,
        output_potential_grid,
        output_report,
    ):
        if path.exists():
            path.unlink()
    if output_batches.exists():
        shutil.rmtree(output_batches)
    if FIGURES_ROOT.exists():
        shutil.rmtree(FIGURES_ROOT)
    output_batches.mkdir(parents=True, exist_ok=True)
    FIGURES_ROOT.mkdir(parents=True, exist_ok=True)

    data_root = resolve_data_root(INPUT_ROOT)

    edf_files = sorted(path for path in data_root.rglob("*.edf") if path.is_file())
    if not edf_files:
        raise FileNotFoundError(f"No EDF files were found under {data_root}")

    descriptor_df, descriptor_source, quantum_source = load_descriptors()
    descriptor_df = descriptor_df.copy()
    descriptor_columns = ["inhibitor_id", *DESCRIPTOR_BASE_COLUMNS, *QUANTUM_PROPERTY_COLUMNS, *QUANTUM_FP_COLUMNS]
    for column in descriptor_columns:
        if column not in descriptor_df.columns:
            descriptor_df[column] = np.nan
    descriptor_df = descriptor_df[descriptor_columns].copy()
    descriptor_df.to_csv(output_descriptors, index=False, encoding="utf-8")

    descriptor_map = {
        str(row["inhibitor_id"]).strip(): row.drop(labels=["inhibitor_id"]).to_dict()
        for _, row in descriptor_df.iterrows()
    }

    cycle_ranges: list[tuple[float, float]] = []

    LOGGER.info("Scanning EDF files to estimate the common potential grid...")
    for path in edf_files:
        parsed = parse_edf_file(path, data_root)
        for cycle in parsed.cycles:
            cycle_df = cycle.points.apply(pd.to_numeric, errors="coerce")
            cycle_df = cycle_df.dropna(subset=["potential_v"])
            if len(cycle_df) >= MIN_CYCLE_POINTS:
                cycle_ranges.append(
                    (
                        float(np.nanmin(cycle_df["potential_v"].to_numpy(dtype=float))),
                        float(np.nanmax(cycle_df["potential_v"].to_numpy(dtype=float))),
                    )
                )

    potential_grid = grid_from_ranges(cycle_ranges)
    LOGGER.info(
        "Potential grid prepared: %s points per branch, range [%.6f, %.6f].",
        POINTS_PER_BRANCH,
        potential_grid[0],
        potential_grid[-1],
    )

    point_header_written = False
    cycle_rows: list[dict[str, Any]] = []
    signal_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    total_rows = 0
    total_cycles = 0
    saved_cycles = 0
    example_cycles: OrderedDict[str, tuple[pd.DataFrame, dict[str, Any]]] = OrderedDict()

    for path in edf_files:
        parsed = parse_edf_file(path, data_root)
        file_rows: list[pd.DataFrame] = []
        file_cycle_count = 0
        file_saved_cycles = 0

        descriptor_values = descriptor_map.get(parsed.inhibitor_id or "", {})

        for cycle in parsed.cycles:
            file_cycle_count += 1
            total_cycles += 1
            prepared = prepare_cycle(parsed, cycle, potential_grid, descriptor_values)
            if prepared is None:
                continue

            points_df, cycle_info, signal_profile = prepared
            enriched_cycle_info = {**cycle_info, **descriptor_values}
            cycle_rows.append(enriched_cycle_info)
            signal_rows.append(signal_profile)
            file_rows.append(points_df)
            saved_cycles += 1
            file_saved_cycles += 1

            example_key = f"{cycle_info.get('inhibitor_id')}::{cycle_info.get('ppm')}"
            if example_key not in example_cycles and len(example_cycles) < MAX_EXAMPLE_CYCLES:
                example_cycles[example_key] = (
                    points_df[
                        [
                            "cycle_uid",
                            "branch_id",
                            "point_idx",
                            "potential_v",
                            "current_a_smooth",
                            "current_a_norm",
                            "dI_dE",
                        ]
                    ].copy(),
                    enriched_cycle_info.copy(),
                )

        if not file_rows:
            manifest_rows.append(
                {
                    "source_file": parsed.source_relpath.as_posix(),
                    "edf_name": parsed.edf_stem,
                    "inhibitor_id": parsed.inhibitor_id,
                    "inhibitor_num": parsed.inhibitor_num,
                    "ppm": parsed.ppm,
                    "cycles_total": file_cycle_count,
                    "cycles_saved": 0,
                    "rows_written": 0,
                    "chunks_written": 0,
                }
            )
            continue

        prepared_df = pd.concat(file_rows, ignore_index=True)
        prepared_df = prepared_df.sort_values(["cycle_number", "branch_id", "point_idx"], kind="stable").reset_index(drop=True)
        for column in POINT_COLUMNS:
            if column not in prepared_df.columns:
                prepared_df[column] = np.nan
        prepared_df = prepared_df[POINT_COLUMNS]

        prepared_df.to_csv(
            output_prepared,
            mode="a",
            header=not point_header_written,
            index=False,
            encoding="utf-8",
        )
        point_header_written = True

        total_rows += len(prepared_df)
        chunks_written = write_chunked_batches(prepared_df, batch_dir_for(output_batches, parsed.source_relpath))

        manifest_rows.append(
            {
                "source_file": parsed.source_relpath.as_posix(),
                "edf_name": parsed.edf_stem,
                "inhibitor_id": parsed.inhibitor_id,
                "inhibitor_num": parsed.inhibitor_num,
                "ppm": parsed.ppm,
                "cycles_total": file_cycle_count,
                "cycles_saved": file_saved_cycles,
                "rows_written": int(len(prepared_df)),
                "chunks_written": chunks_written,
            }
        )
        LOGGER.info(
            "Prepared %s: %s/%s cycles saved, %s rows, %s chunks.",
            parsed.source_relpath.as_posix(),
            file_saved_cycles,
            file_cycle_count,
            len(prepared_df),
            chunks_written,
        )

    cycle_features_df = pd.DataFrame(cycle_rows)
    if not cycle_features_df.empty:
        descriptor_feature_columns = [
            column
            for column in [*DESCRIPTOR_BASE_COLUMNS, *QUANTUM_PROPERTY_COLUMNS, *QUANTUM_FP_COLUMNS]
            if column in cycle_features_df.columns
        ]
        ordered_cycle_columns = [
            "cycle_uid",
            "source_file",
            "edf_name",
            "inhibitor_id",
            "inhibitor_num",
            "ppm",
            "cycle_number",
            "cr",
            "sc",
            "cs",
            "bn",
            "cn",
            "ws",
            "pc_expected",
            "pe",
            "pi",
            "pq",
            "raw_point_count",
            "nan_point_count",
            "nan_point_ratio",
            "duplicate_point_count",
            "outlier_point_count",
            "outlier_point_ratio",
            "is_time_monotonic",
            "point_count_ok",
            "cycle_duration_s",
            "potential_min_raw",
            "potential_max_raw",
            "potential_range_raw",
            "current_min_raw",
            "current_max_raw",
            "current_range_raw",
            "valid_forward_ratio",
            "valid_reverse_ratio",
            "current_center",
            "current_scale",
            "Epa",
            "Ipa",
            "Epc",
            "Ipc",
            "delta_E",
            "area_anodic",
            "area_cathodic",
            "area_ratio_anodic_to_cathodic",
            "hysteresis_area",
            "hysteresis_mean_gap",
            "hysteresis_max_gap",
            "hysteresis_signed_area",
            "hysteresis_branch_corr",
            "peak_count",
            "peak_prominence",
            "peak_width",
            "baseline_slope",
            "baseline_offset",
            "noise_std",
            "signal_range",
            "snr",
            *descriptor_feature_columns,
        ]
        for column in ordered_cycle_columns:
            if column not in cycle_features_df.columns:
                cycle_features_df[column] = np.nan
        cycle_features_df = cycle_features_df[ordered_cycle_columns]
    cycle_features_df.to_csv(output_cycles, index=False, encoding="utf-8")

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(output_manifest, index=False, encoding="utf-8")

    potential_grid_df = pd.DataFrame(
        {
            "point_idx": np.arange(len(potential_grid), dtype=int),
            "potential_v": potential_grid,
            "potential_v_norm": np.linspace(-1.0, 1.0, len(potential_grid)),
        }
    )
    potential_grid_df.to_csv(output_potential_grid, index=False, encoding="utf-8")

    signal_profile_df = pd.DataFrame(signal_rows)
    if not cycle_features_df.empty and not signal_profile_df.empty:
        final_feature_df = cycle_features_df.merge(signal_profile_df, on="cycle_uid", how="left")
    else:
        final_feature_df = cycle_features_df.copy()
    final_feature_df.to_csv(output_final_features, index=False, encoding="utf-8")

    signal_feature_columns = [
        column
        for column in final_feature_df.columns
        if column.startswith(("fwd_current_norm_", "rev_current_norm_", "fwd_dI_dE_", "rev_dI_dE_"))
    ]
    scalar_numeric_df = final_feature_df.select_dtypes(include=[np.number]).copy()
    scalar_numeric_df = scalar_numeric_df.loc[:, scalar_numeric_df.nunique(dropna=True) > 1]
    scalar_numeric_columns = [column for column in scalar_numeric_df.columns if column not in signal_feature_columns]

    if scalar_numeric_columns:
        correlation_df = final_feature_df[scalar_numeric_columns].apply(pd.to_numeric, errors="coerce").corr()
        correlation_df.to_csv(output_feature_correlation, index=True, encoding="utf-8")
        kept_scalar_columns, feature_selection_df = select_correlated_features(
            final_feature_df[scalar_numeric_columns].apply(pd.to_numeric, errors="coerce"),
            threshold=CORRELATION_THRESHOLD,
            protected_columns={"inhibitor_num", "ppm", "cycle_number", "bn", "cn", "cr", "sc", "cs", "ws", "pe", "pi", "pq"},
        )
    else:
        correlation_df = pd.DataFrame()
        correlation_df.to_csv(output_feature_correlation, index=True, encoding="utf-8")
        kept_scalar_columns, feature_selection_df = [], pd.DataFrame(columns=["feature", "correlated_with", "abs_correlation"])

    feature_selection_df.to_csv(output_feature_selection, index=False, encoding="utf-8")

    meta_columns = [column for column in ["cycle_uid", "source_file", "edf_name", "inhibitor_id"] if column in final_feature_df.columns]
    selected_keep = set(meta_columns + kept_scalar_columns + signal_feature_columns)
    if selected_keep:
        final_feature_selected_df = final_feature_df[[column for column in final_feature_df.columns if column in selected_keep]].copy()
    else:
        final_feature_selected_df = final_feature_df.copy()
    final_feature_selected_df.to_csv(output_final_features_selected, index=False, encoding="utf-8")

    signal_statistics_df = summarize_numeric_frame(cycle_features_df)
    signal_statistics_df.to_csv(output_signal_stats, index=False, encoding="utf-8")

    if not cycle_features_df.empty:
        group_feature_df = (
            cycle_features_df.groupby(["inhibitor_id", "ppm"], dropna=False)
            .agg(
                cycle_count=("cycle_uid", "count"),
                mean_Epa=("Epa", "mean"),
                mean_Ipa=("Ipa", "mean"),
                mean_Epc=("Epc", "mean"),
                mean_Ipc=("Ipc", "mean"),
                mean_delta_E=("delta_E", "mean"),
                mean_hysteresis_area=("hysteresis_area", "mean"),
                mean_peak_count=("peak_count", "mean"),
                mean_noise_std=("noise_std", "mean"),
                mean_snr=("snr", "mean"),
            )
            .reset_index()
        )
    else:
        group_feature_df = pd.DataFrame(
            columns=[
                "inhibitor_id",
                "ppm",
                "cycle_count",
                "mean_Epa",
                "mean_Ipa",
                "mean_Epc",
                "mean_Ipc",
                "mean_delta_E",
                "mean_hysteresis_area",
                "mean_peak_count",
                "mean_noise_std",
                "mean_snr",
            ]
        )
    group_feature_df.to_csv(output_group_stats, index=False, encoding="utf-8")

    save_signal_distribution_figure(cycle_features_df, FIGURES_ROOT / "signal_parameter_distributions.png")
    save_signal_examples_figure(list(example_cycles.values()), FIGURES_ROOT / "signal_examples.png")
    save_feature_correlation_figure(cycle_features_df, FIGURES_ROOT / "scalar_feature_correlations.png")
    save_final_projection_figure(final_feature_selected_df, kept_scalar_columns, FIGURES_ROOT / "final_feature_projection.png")

    write_preprocessing_report(
        output_report,
        manifest_df=manifest_df,
        cycle_features_df=cycle_features_df,
        final_feature_df=final_feature_df,
        selected_feature_df=final_feature_selected_df,
        feature_selection_df=feature_selection_df,
        potential_grid=potential_grid,
        descriptor_source=descriptor_source,
        quantum_source=quantum_source,
    )

    if not point_header_written:
        pd.DataFrame(columns=POINT_COLUMNS).to_csv(output_prepared, index=False, encoding="utf-8")

    print(f"EDF files processed: {len(edf_files)}")
    print(f"cycles found: {total_cycles}")
    print(f"cycles saved: {saved_cycles}")
    print(f"point rows saved: {total_rows}")
    print(f"descriptor source: {descriptor_source}")
    print(f"quantum source: {quantum_source}")
    print(f"final feature rows saved: {len(final_feature_df)}")
    print(f"selected feature columns: {len(final_feature_selected_df.columns)}")


if __name__ == "__main__":
    process_all_files()
