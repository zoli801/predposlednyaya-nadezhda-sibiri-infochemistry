from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
TEAM_NAME = "Предпоследняя надежда Сибири"
SEED = 42

REQUIRED_PATHS = [
    "README.md",
    "requirements.txt",
    "input_data",
    "input_data/inhibitors_smiles.csv",
    "output_data/prepared_data.csv",
    "output_data/descriptors.csv",
    "models/model_cgan_Предпоследняя_надежда_сибири.py",
    "models/model_cvae_Предпоследняя_надежда_сибири.py",
    "models/downstream_model_Предпоследняя_надежда_сибири.py",
    "utils/metrics_Предпоследняя_надежда_сибири.py",
    "weights/best_gan.pth",
    "3-stage/weights/model_ElectroGAN-CondFormer_best.pth",
    "4-task/GAN метрики/metrics/summary_metrics_test.json",
    "fifth_stage/results/predicted_vs_true.png",
    "6-stage/main.py",
    "Задание_6_отчет_Предпоследняя_надежда_сибири.pdf",
]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


def read_json(relative_path: str) -> dict:
    with (PROJECT_ROOT / relative_path).open("r", encoding="utf-8") as file:
        return json.load(file)


def check_project() -> int:
    missing = [path for path in REQUIRED_PATHS if not (PROJECT_ROOT / path).exists()]

    gan_metrics = read_json("4-task/GAN метрики/metrics/summary_metrics_test.json")["summary"]
    split_info = read_json("split_info.json") if (PROJECT_ROOT / "split_info.json").exists() else {}

    manifest = {
        "team": TEAM_NAME,
        "status": "ready" if not missing else "missing_files",
        "missing": missing,
        "final_model": "ElectroGAN-CondFormer",
        "seed": SEED,
        "gan_test_metrics": {
            "mae_mean": gan_metrics.get("mae_mean"),
            "dtw_mean": gan_metrics.get("dtw_mean"),
            "corr_mean": gan_metrics.get("corr_mean"),
        },
        "split_info": split_info,
    }

    docs_dir = PROJECT_ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)
    with (docs_dir / "project_manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)

    print(f"Project: {TEAM_NAME}")
    print(f"Final model: {manifest['final_model']}")
    print(
        "GAN metrics: "
        f"MAE={gan_metrics.get('mae_mean'):.6f}, "
        f"DTW={gan_metrics.get('dtw_mean'):.6f}, "
        f"Corr={gan_metrics.get('corr_mean'):.3f}"
    )
    if split_info:
        print(
            "Split: "
            f"train={split_info.get('train_size')}, "
            f"val={split_info.get('val_size')}, "
            f"test={split_info.get('test_size')}"
        )
    if missing:
        print("Missing files:")
        for path in missing:
            print(f"  - {path}")
        return 1

    print("Structure check passed. Manifest: docs/project_manifest.json")
    return 0


def stable_condition_vector(inhibitor_name: str, ppm: float, cond_dim: int):
    import torch

    digest = hashlib.sha256(inhibitor_name.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
    rng = np.random.default_rng(seed)
    cond = np.zeros(cond_dim, dtype=np.float32)
    if cond_dim > 1:
        cond[:-1] = rng.normal(0, 1, cond_dim - 1).astype(np.float32)
    cond[-1] = ppm / 200.0
    return torch.tensor(cond, dtype=torch.float32).unsqueeze(0)


def build_template_grid(seq_len: int):
    import torch

    time_s = np.linspace(0.0, 1.0, seq_len, dtype=np.float32)
    half = seq_len // 2
    pot_up = np.linspace(-1.0, 1.0, half, dtype=np.float32)
    pot_down = np.linspace(1.0, -1.0, seq_len - half, dtype=np.float32)
    potential_v = np.concatenate([pot_up, pot_down]).astype(np.float32)
    grid = torch.tensor(np.stack([time_s, potential_v], axis=0), dtype=torch.float32).unsqueeze(0)
    mask_1d = torch.ones((1, seq_len), dtype=torch.float32)
    return grid, mask_1d, time_s, potential_v


def generate_sample(inhibitor: str, ppm: float, output_path: Path) -> int:
    import torch

    set_seed()
    stage_dir = PROJECT_ROOT / "6-stage"
    sys.path.insert(0, str(stage_dir))
    from model_ElectroGAN_penultimate_hope_of_siberia import Generator

    weights_path = stage_dir / "model_ElectroGAN-CondFormer_best.pth"
    checkpoint = torch.load(weights_path, map_location="cpu")
    state_dict = checkpoint.get("G", checkpoint.get("generator", checkpoint.get("model", checkpoint)))

    cond_dim = state_dict["cond_enc.net.0.weight"].shape[1]
    cond_hidden = state_dict["cond_enc.net.0.weight"].shape[0]
    base_ch = state_dict["grid_proj.weight"].shape[0]
    noise_dim = state_dict["noise_proj.weight"].shape[1] - cond_hidden

    model = Generator(
        cond_dim=cond_dim,
        base_ch=base_ch,
        cond_hidden=cond_hidden,
        noise_dim=noise_dim,
        nhead=8,
        ff_dim=256,
        num_transformer_layers=3,
        dropout=0.1,
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    grid, mask_1d, time_s, potential_v = build_template_grid(seq_len=256)
    cond = stable_condition_vector(inhibitor, ppm, cond_dim)
    z = torch.randn(1, noise_dim)

    with torch.no_grad():
        current = model(grid, cond, z, mask_1d=mask_1d).squeeze(0).squeeze(0).cpu().numpy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "time_s": time_s,
            "potential_v": potential_v,
            "generated_current_a": current,
            "inhibitor": inhibitor,
            "ppm": ppm,
        }
    ).to_csv(output_path, index=False)
    print(f"Generated sample saved to {output_path.relative_to(PROJECT_ROOT)}")
    return 0


def launch_ui() -> int:
    command = [sys.executable, "-m", "streamlit", "run", "main.py"]
    return subprocess.call(command, cwd=PROJECT_ROOT / "6-stage")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Final pipeline launcher for NTO Infochemistry project")
    parser.add_argument("--check", action="store_true", help="validate project structure and metrics")
    parser.add_argument("--generate-sample", action="store_true", help="generate a demo CVA CSV from saved weights")
    parser.add_argument("--ui", action="store_true", help="launch Streamlit interface")
    parser.add_argument("--inhibitor", default="inh_1", help="inhibitor name for sample generation")
    parser.add_argument("--ppm", type=float, default=50.0, help="concentration for sample generation")
    parser.add_argument(
        "--output",
        default="output_data/generated_cva/demo_generated_cva.csv",
        help="relative output CSV path for sample generation",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.ui:
        return launch_ui()
    if args.generate_sample:
        return generate_sample(args.inhibitor, args.ppm, PROJECT_ROOT / args.output)
    return check_project()


if __name__ == "__main__":
    raise SystemExit(main())
