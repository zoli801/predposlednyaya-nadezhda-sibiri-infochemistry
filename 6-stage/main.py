import os
from pathlib import Path

import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from model_ElectroGAN_penultimate_hope_of_siberia import Generator

# =========================================================
# CONFIG
# =========================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
APP_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = APP_DIR / "model_ElectroGAN-CondFormer_best.pth"

MODEL_PARAMS = {
    "cond_dim": 32,          # исправлено
    "base_ch": 64,           # исправлено
    "cond_hidden": 64,
    "noise_dim": 64,         # исправлено
    "nhead": 8,
    "ff_dim": 256,           # лучше так, это дефолт из модели
    "num_transformer_layers": 3,
    "dropout": 0.1,
}

SEQ_LEN = 256


# =========================================================
# HELPERS
# =========================================================
def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        if "G" in checkpoint:
            return checkpoint["G"]
        if "generator" in checkpoint:
            return checkpoint["generator"]
        if "model" in checkpoint:
            return checkpoint["model"]
    return checkpoint


def infer_model_params_from_state_dict(state_dict):
    cond_dim = state_dict["cond_enc.net.0.weight"].shape[1]
    cond_hidden = state_dict["cond_enc.net.0.weight"].shape[0]
    base_ch = state_dict["grid_proj.weight"].shape[0]

    noise_plus_cond = state_dict["noise_proj.weight"].shape[1]
    noise_dim = noise_plus_cond - cond_hidden

    return {
        "cond_dim": cond_dim,
        "base_ch": base_ch,
        "cond_hidden": cond_hidden,
        "noise_dim": noise_dim,
    }


@st.cache_resource
def load_model():
    if not os.path.exists(WEIGHTS_PATH):
        st.error(f"Файл весов не найден: {WEIGHTS_PATH}")
        return None

    try:
        checkpoint = torch.load(WEIGHTS_PATH, map_location=DEVICE)
        state_dict = extract_state_dict(checkpoint)

        inferred = infer_model_params_from_state_dict(state_dict)

        model_params = {
            "cond_dim": inferred["cond_dim"],
            "base_ch": inferred["base_ch"],
            "cond_hidden": inferred["cond_hidden"],
            "noise_dim": inferred["noise_dim"],
            "nhead": 8,
            "ff_dim": 256,
            "num_transformer_layers": 3,
            "dropout": 0.1,
        }

        model = Generator(**model_params)
        model.load_state_dict(state_dict, strict=True)
        model.to(DEVICE)
        model.eval()

        st.sidebar.caption(
            "Checkpoint: "
            f"cond_dim={model_params['cond_dim']}, "
            f"noise_dim={model_params['noise_dim']}, "
            f"base_ch={model_params['base_ch']}"
        )
        return model, model_params

    except Exception as e:
        st.error(f"Ошибка инициализации: {e}")
        return None, None


def get_condition_vector(inhibitor_name: str, ppm: float, cond_dim: int):
    """
    Демонстрационный condition-вектор для интерфейса.
    В полном пайплайне он должен совпадать с preprocessing из обучения.
    """
    cond = np.zeros(cond_dim, dtype=np.float32)

    rng = np.random.default_rng(abs(hash(inhibitor_name)) % (2**32))
    if cond_dim > 1:
        cond[:-1] = rng.normal(0, 1, cond_dim - 1).astype(np.float32)
    cond[-1] = ppm / 200.0

    return torch.tensor(cond, dtype=torch.float32).unsqueeze(0).to(DEVICE)


def build_template_grid(seq_len=SEQ_LEN):
    time_s = np.linspace(0.0, 1.0, seq_len, dtype=np.float32)

    half = seq_len // 2
    pot_up = np.linspace(-1.0, 1.0, half, dtype=np.float32)
    pot_down = np.linspace(1.0, -1.0, seq_len - half, dtype=np.float32)
    potential_v = np.concatenate([pot_up, pot_down]).astype(np.float32)

    grid = np.stack([time_s, potential_v], axis=0)
    grid = torch.tensor(grid, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    mask_1d = torch.ones((1, seq_len), dtype=torch.float32, device=DEVICE)

    return grid, mask_1d, time_s, potential_v


def generate_curve(model, model_params, cond_tensor):
    with torch.no_grad():
        grid, mask_1d, time_s, potential_v = build_template_grid()
        z = torch.randn(1, model_params["noise_dim"], device=DEVICE)

        pred_current = model(grid, cond_tensor, z, mask_1d=mask_1d)
        pred_current = pred_current.squeeze(0).squeeze(0).cpu().numpy()

    df = pd.DataFrame({
        "time_s": time_s,
        "potential_v": potential_v,
        "generated_current_a": pred_current,
    })
    return df


# =========================================================
# UI
# =========================================================
st.set_page_config(
    page_title="ElectroGAN | Предпоследняя надежда Сибири",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1180px;
    }
    h1 {
        letter-spacing: 0;
    }
    [data-testid="stMetric"] {
        background: #f7f7f4;
        border: 1px solid #e1ded7;
        padding: 0.85rem 1rem;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("ElectroGAN: цифровой двойник ВАХ")
st.caption("НТО 2026 | Инфохимия | Команда: Предпоследняя надежда Сибири")

metric_cols = st.columns(3)
metric_cols[0].metric("MAE test", "0.001356")
metric_cols[1].metric("DTW test", "0.000344")
metric_cols[2].metric("Corr test", "0.896")

st.sidebar.header("Параметры генерации")

model, model_params = load_model()

if model is not None:
    st.sidebar.success("Модель загружена")

    option = st.sidebar.selectbox(
        "Ингибитор",
        ["inh_1", "inh_2", "inh_3", "inh_4", "Свой SMILES"]
    )

    inhibitor_name = option
    if option == "Свой SMILES":
        inhibitor_name = st.sidebar.text_input("Введите SMILES", "C1=CC=CC=C1")

    ppm = st.sidebar.slider("Концентрация ppm", 0, 200, 50)

    if st.sidebar.button("Сгенерировать CVA", type="primary", use_container_width=True):
        with st.spinner("Генерация..."):
            cond = get_condition_vector(inhibitor_name, ppm, model_params["cond_dim"])
            df = generate_curve(model, model_params, cond)

        st.subheader(f"Сгенерированная кривая: {inhibitor_name}, {ppm} ppm")

        fig, ax = plt.subplots(figsize=(11, 5.5))
        ax.plot(df["potential_v"], df["generated_current_a"], lw=2)
        ax.set_xlabel("Potential (V)")
        ax.set_ylabel("Current (A)")
        ax.grid(True, linestyle="--", alpha=0.6)
        st.pyplot(fig)

        with st.expander("Таблица точек CVA"):
            st.dataframe(df.head(30))
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("Скачать CSV", csv, "generated_cva.csv", "text/csv")

else:
    st.warning("Модель пока не загружена.")

st.markdown("---")
st.caption("Финальный прототип использует сохраненные веса ElectroGAN-CondFormer.")
