from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="KAPIT — Rice Agroecosystem Early Warning",
    page_icon="🌾",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

st.title("🌾 KAPIT — Agroecosystem Early-Warning Dashboard")
st.caption(
    "Label-free self-supervised framework combining Critical Slowing Down (CSD) "
    "and a Masked TCN Autoencoder | Davao del Norte, 2019–2025"
)

def find_file(name: str):
    for sub in ["", "metrics", "figures"]:
        path = (OUTPUTS / sub / name) if sub else (OUTPUTS / name)
        if path.exists():
            return path
    # Fallback: recursive search anywhere under repo root
    matches = list(ROOT.rglob(name))
    return matches[0] if matches else None

def load_csv(name: str):
    path = find_file(name)
    if path is not None:
        return pd.read_csv(path)
    st.warning(f"CSV `{name}` not found in repository.")
    return None

def show_image(name: str, caption: str):
    path = find_file(name)
    if path is not None:
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Figure `{name}` not found in repository.")

tab1, tab2, tab3, tab4 = st.tabs([
    "Timeline & Alerts",
    "Benchmarks & Ablations",
    "Spatial & 2×2 Holdouts",
    "Drought Audit & CSD Sensitivity",
])

with tab1:
    st.subheader("Basin-Mean K_t Timeline & SSL-Only D_M (2019–2025)")
    show_image(
        "kapit_v1_davao_timeline.png",
        "2019–2025 basin-mean K_t and SSL-only D_M timeline with 2024 El Niño evaluation window.",
    )
    timeline = load_csv("kapit_v1_davao_timeline.csv")
    if timeline is not None:
        st.markdown("**Recent / Top Timeline Records**")
        st.dataframe(timeline, use_container_width=True)

with tab2:
    st.subheader("Benchmark & Ablation Comparison (2024–2025 Test Split)")
    show_image(
        "kapit_v1_davao_ablations.png",
        "PR-AUC and ROC-AUC horizontal bar comparison with 1,000-iteration bootstrap 95% CIs.",
    )
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Standard Bootstrap Ablations**")
        df_abl = load_csv("kapit_v1_davao_benchmark_ablations.csv")
        if df_abl is not None:
            st.dataframe(df_abl, use_container_width=True)
    with col2:
        st.markdown("**Circular Block Bootstrap (L=6, B=2,000)**")
        df_blk = load_csv("kapit_v1_davao_block_bootstrap.csv")
        if df_blk is not None:
            st.dataframe(df_blk, use_container_width=True)

with tab3:
    st.subheader("Spatio-Temporal & Separated 2×2 Holdouts")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Spatial Block Holdout (West → East, 2024–2025)**")
        df_sp = load_csv("kapit_v1_davao_spatial_holdout.csv")
        if df_sp is not None:
            st.dataframe(df_sp, use_container_width=True)
    with col2:
        st.markdown("**Separated Spatial vs. Temporal Holdouts (2×2)**")
        df_2x2 = load_csv("kapit_v1_davao_2x2_holdouts.csv")
        if df_2x2 is not None:
            st.dataframe(df_2x2, use_container_width=True)

with tab4:
    st.subheader("Multi-Window Drought Audit & CSD Window Sensitivity")
    st.markdown("**Meteorological vs. Agricultural Drought Audit**")
    df_audit = load_csv("kapit_v1_davao_multi_event_audit.csv")
    if df_audit is not None:
        st.dataframe(df_audit, use_container_width=True)

    st.markdown("**CSD Window-Size Sensitivity (W = 8, 12, 16)**")
    df_csd = load_csv("kapit_v1_davao_csd_window_sensitivity.csv")
    if df_csd is not None:
        st.dataframe(df_csd, use_container_width=True)
