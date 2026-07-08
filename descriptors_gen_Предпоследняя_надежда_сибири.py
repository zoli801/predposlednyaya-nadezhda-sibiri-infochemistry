from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from project_paths import resolve_input_root


LOGGER = logging.getLogger("descriptor_generator")

ROOT = Path(__file__).resolve().parent
INPUT_ROOT = resolve_input_root(ROOT)
OUTPUT_ROOT = ROOT / "output_data"
SMILES_CSV = INPUT_ROOT / "inhibitors_smiles.csv"
DESCRIPTORS_OUTPUT_CSV = OUTPUT_ROOT / "descriptors.csv"
QUANTUM_OUTPUT_CSV = OUTPUT_ROOT / "quantum_descriptors.csv"
REPORT_OUTPUT_MD = OUTPUT_ROOT / "descriptors_report.md"

DESCRIPTOR_BASE_COLUMNS = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "NumAromaticRings",
    "FractionCSP3",
    "HeavyAtomCount",
    "FormalCharge",
    "MaxPartialCharge",
    "MinPartialCharge",
    "N_count",
    "S_count",
    "O_count",
]

QUANTUM_CHANNELS = [
    "mu",
    "alpha",
    "homo",
    "lumo",
    "gap",
    "r2",
    "zpve",
    "u0",
    "u298",
    "h298",
    "g298",
    "cv",
]
QUANTUM_PROPERTY_COLUMNS = [f"quantum_{name}" for name in QUANTUM_CHANNELS]
QUANTUM_THRESHOLDS = (-1.0, -0.25, 0.25, 1.0)
QUANTUM_FP_COLUMNS = [f"qfp_{idx}" for idx in range(len(QUANTUM_CHANNELS) * len(QUANTUM_THRESHOLDS))]


def load_smiles_table(path: Path = SMILES_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"SMILES file was not found: {path}")

    smiles_df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    smiles_df["inhibitor_id"] = smiles_df["In_data"].astype(str).str.strip()
    smiles_df["SMILES"] = smiles_df["SMILES"].astype(str).str.strip().str.rstrip("_")
    return smiles_df[["inhibitor_id", "SMILES"]].copy()


def build_quantum_fingerprint_frame(quantum_df: pd.DataFrame) -> pd.DataFrame:
    if quantum_df.empty:
        return pd.DataFrame(columns=QUANTUM_FP_COLUMNS)

    values = quantum_df[QUANTUM_PROPERTY_COLUMNS].apply(pd.to_numeric, errors="coerce")
    mean_values = values.mean(axis=0, skipna=True)
    std_values = values.std(axis=0, skipna=True, ddof=0).replace(0, np.nan)
    z_scores = ((values - mean_values) / std_values).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    fp_data: dict[str, pd.Series] = {}
    bit_idx = 0
    for column in QUANTUM_PROPERTY_COLUMNS:
        for threshold in QUANTUM_THRESHOLDS:
            fp_data[f"qfp_{bit_idx}"] = (z_scores[column] > threshold).astype(int)
            bit_idx += 1
    return pd.DataFrame(fp_data)


def _empty_quantum_frame(smiles_df: pd.DataFrame) -> pd.DataFrame:
    base = smiles_df[["inhibitor_id"]].copy()
    for column in [*QUANTUM_PROPERTY_COLUMNS, *QUANTUM_FP_COLUMNS]:
        base[column] = np.nan
    return base


def _normalize_quantum_cache(cached: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        column: f"quantum_{column}"
        for column in QUANTUM_CHANNELS
        if column in cached.columns and f"quantum_{column}" not in cached.columns
    }
    if rename_map:
        cached = cached.rename(columns=rename_map)

    for column in ["inhibitor_id", *QUANTUM_PROPERTY_COLUMNS, *QUANTUM_FP_COLUMNS]:
        if column not in cached.columns:
            cached[column] = np.nan
    return cached[["inhibitor_id", *QUANTUM_PROPERTY_COLUMNS, *QUANTUM_FP_COLUMNS]].copy()


def load_quantum_descriptors(
    smiles_df: pd.DataFrame | None = None,
    output_root: Path = OUTPUT_ROOT,
) -> tuple[pd.DataFrame, str]:
    output_root.mkdir(parents=True, exist_ok=True)
    cache_path = output_root / QUANTUM_OUTPUT_CSV.name
    smiles_df = load_smiles_table() if smiles_df is None else smiles_df.copy()

    if cache_path.exists():
        cached = _normalize_quantum_cache(pd.read_csv(cache_path))
        if set(cached["inhibitor_id"].astype(str)) >= set(smiles_df["inhibitor_id"].astype(str)):
            return cached, f"cache:{cache_path.name}"

    try:
        import torch
        from transformers import AutoModel

        model = AutoModel.from_pretrained(
            "mist-models/mist-26.9M-kkgx0omx-qm9",
            trust_remote_code=True,
        )
        model.eval()
        if torch.cuda.is_available():
            model = model.to("cuda")

        predictions = model.predict(smiles_df["SMILES"].tolist(), return_dict=False)
        if hasattr(predictions, "detach"):
            prediction_array = predictions.detach().cpu().numpy()
        else:
            prediction_array = np.asarray(predictions, dtype=float)

        if prediction_array.ndim != 2 or prediction_array.shape[1] != len(QUANTUM_CHANNELS):
            raise ValueError(
                f"Unexpected QM9 prediction shape: {prediction_array.shape}, expected (*, {len(QUANTUM_CHANNELS)})."
            )

        quantum_df = smiles_df[["inhibitor_id"]].copy()
        for channel_idx, channel_name in enumerate(QUANTUM_CHANNELS):
            quantum_df[f"quantum_{channel_name}"] = prediction_array[:, channel_idx].astype(float)
        quantum_df = pd.concat([quantum_df, build_quantum_fingerprint_frame(quantum_df)], axis=1)
        quantum_df.to_csv(cache_path, index=False, encoding="utf-8")
        return quantum_df, "mist-qm9"
    except Exception as exc:
        if cache_path.exists():
            cached = _normalize_quantum_cache(pd.read_csv(cache_path))
            LOGGER.warning("Quantum descriptor model unavailable, using cached quantum descriptors: %s", exc)
            return cached, f"fallback:{cache_path.name}"

        LOGGER.warning("Quantum descriptor model unavailable and no cache was found. Quantum columns will be NaN. Reason: %s", exc)
        return _empty_quantum_frame(smiles_df), "missing"


def build_rdkit_descriptors(smiles_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, rdMolDescriptors
    except Exception as exc:
        raise ImportError(
            "RDKit is required to build descriptors. Run this script with the project .venv "
            "where RDKit is installed."
        ) from exc

    rows: list[dict[str, Any]] = []
    for _, row in smiles_df.iterrows():
        inhibitor_id = row["inhibitor_id"]
        smiles = row["SMILES"]
        mol = Chem.MolFromSmiles(smiles)
        base = {"inhibitor_id": inhibitor_id}

        if mol is None:
            for column in DESCRIPTOR_BASE_COLUMNS:
                base[column] = np.nan
            rows.append(base)
            continue

        try:
            AllChem.ComputeGasteigerCharges(mol)
            charges = [
                float(atom.GetProp("_GasteigerCharge"))
                for atom in mol.GetAtoms()
                if atom.HasProp("_GasteigerCharge")
            ]
        except Exception:
            charges = []

        base.update(
            {
                "MolWt": float(Descriptors.MolWt(mol)),
                "MolLogP": float(Crippen.MolLogP(mol)),
                "TPSA": float(rdMolDescriptors.CalcTPSA(mol)),
                "NumHDonors": float(Lipinski.NumHDonors(mol)),
                "NumHAcceptors": float(Lipinski.NumHAcceptors(mol)),
                "NumRotatableBonds": float(Lipinski.NumRotatableBonds(mol)),
                "RingCount": float(rdMolDescriptors.CalcNumRings(mol)),
                "NumAromaticRings": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
                "FractionCSP3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
                "HeavyAtomCount": float(mol.GetNumHeavyAtoms()),
                "FormalCharge": float(sum(atom.GetFormalCharge() for atom in mol.GetAtoms())),
                "MaxPartialCharge": float(np.nanmax(charges)) if charges else np.nan,
                "MinPartialCharge": float(np.nanmin(charges)) if charges else np.nan,
                "N_count": float(sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() == "N")),
                "S_count": float(sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() == "S")),
                "O_count": float(sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() == "O")),
            }
        )
        rows.append(base)

    return pd.DataFrame(rows), "rdkit"


def generate_descriptor_table(output_root: Path = OUTPUT_ROOT) -> tuple[pd.DataFrame, str, str]:
    output_root.mkdir(parents=True, exist_ok=True)
    smiles_df = load_smiles_table()
    descriptor_df, descriptor_source = build_rdkit_descriptors(smiles_df)
    quantum_df, quantum_source = load_quantum_descriptors(smiles_df=smiles_df, output_root=output_root)

    for column in ["inhibitor_id", *DESCRIPTOR_BASE_COLUMNS]:
        if column not in descriptor_df.columns:
            descriptor_df[column] = np.nan
    descriptor_df = descriptor_df[["inhibitor_id", *DESCRIPTOR_BASE_COLUMNS]].copy()

    for column in ["inhibitor_id", *QUANTUM_PROPERTY_COLUMNS, *QUANTUM_FP_COLUMNS]:
        if column not in quantum_df.columns:
            quantum_df[column] = np.nan
    quantum_df = quantum_df[["inhibitor_id", *QUANTUM_PROPERTY_COLUMNS, *QUANTUM_FP_COLUMNS]].copy()

    merged = descriptor_df.merge(quantum_df, on="inhibitor_id", how="left")
    merged.to_csv(output_root / DESCRIPTORS_OUTPUT_CSV.name, index=False, encoding="utf-8")

    report_lines = [
        "# Генерация химических дескрипторов",
        "",
        f"- Входной файл: {SMILES_CSV.name}",
        f"- Количество ингибиторов: {len(merged)}",
        f"- Источник структурных дескрипторов: {descriptor_source}",
        f"- Источник квантовых дескрипторов: {quantum_source}",
        f"- Итоговый файл: {(output_root / DESCRIPTORS_OUTPUT_CSV.name).name}",
    ]
    (output_root / REPORT_OUTPUT_MD.name).write_text("\n".join(report_lines), encoding="utf-8")
    return merged, descriptor_source, quantum_source


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    descriptor_df, descriptor_source, quantum_source = generate_descriptor_table()
    print(f"smiles rows processed: {len(descriptor_df)}")
    print(f"descriptor source: {descriptor_source}")
    print(f"quantum source: {quantum_source}")
    print(f"saved to: {DESCRIPTORS_OUTPUT_CSV}")


if __name__ == "__main__":
    main()
