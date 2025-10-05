# streamlit_green_ai_dashboard_app.py
# Run: streamlit run streamlit_green_ai_dashboard_app.py

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path

# =========================
# ------ CONFIG / PATH ----
# =========================
# Excel file in the same folder as this app
EXCEL_PATH = Path("Excel_Sheet_ComparAI.xlsx")  # 👉 change if needed

# =========================
# --------- UTILS ---------
# =========================

REQUIRED_COLS = [
    "prompt",               # str or int id
    "model",                # model name
    "answer_quality",       # numeric 0-5
    "energy",               # numeric (kWh or Wh — consistent within file)
    "inference_seconds",    # numeric seconds
]

RENAME_RULES = {
    # common variants -> canonical names
    "Prompt": "prompt",
    "prompt": "prompt",
    "Model": "model",
    "Model ": "model",
    "model": "model",
    # type model (exact header you provided)
    "type_model(small, medium,large)": "type_model",
    "Type_model": "type_model",
    "type_model": "type_model",

    "Answer_quality": "answer_quality",
    "Answer quality": "answer_quality",
    "Answer_quality (1-5: 0 if it's wrong)": "answer_quality",
    "Answer_quality (1-5, 0 if it's wrong)": "answer_quality",
    "Quality": "answer_quality",

    "Electricity_consumption": "energy",
    "Electricity": "energy",
    "Energy": "energy",
    "Energy_kWh": "energy",
    "Energy_Wh": "energy",

    "CO2_emission": "co2_emission",
    "CO₂_emission": "co2_emission",

    "Inference_timing (seconds)": "inference_seconds",
    "Inference_timing": "inference_seconds",
    "Latency": "inference_seconds",
    "Latency_seconds": "inference_seconds",

    "Cost": "cost",
    "Prix": "cost",
    "Coût": "cost",
}

@st.cache_data(show_spinner=False)
def read_excel_source(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Excel file not found: {path.resolve()}")
    # Return only sheet names (pickle-serializable)
    with pd.ExcelFile(path) as xls:
        return xls.sheet_names

@st.cache_data(show_spinner=False)
def load_sheet(path: Path, sheet_name: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet_name)
    # Trim headers and rename known variants
    df = df.rename(columns={c: str(c).strip() for c in df.columns})
    for k, v in RENAME_RULES.items():
        if k in df.columns:
            df = df.rename(columns={k: v})

    # Validate minimal schema
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in sheet '{sheet_name}': {missing}. Found: {list(df.columns)}")

    # Types
    numeric_cols = ["answer_quality", "energy", "inference_seconds"]
    if "cost" in df.columns:
        numeric_cols.append("cost")
    if "co2_emission" in df.columns:
        numeric_cols.append("co2_emission")

    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Clean + canonicalize type_model values if present
    if "type_model" in df.columns:
        df["type_model"] = (
            df["type_model"].astype(str)
                           .str.strip()
                           .str.lower()
                           .replace({"small":"small","medium":"medium","large":"large"})
        )

    df = df.dropna(subset=["model", "prompt"]).reset_index(drop=True)

    # Derived metrics
    df["quality_per_second"] = df["answer_quality"] / df["inference_seconds"].replace(0, np.nan)
    df["quality_per_energy"] = df["answer_quality"] / df["energy"].replace(0, np.nan)
    if "cost" in df.columns:
        df["quality_per_cost"] = df["answer_quality"] / df["cost"].replace(0, np.nan)

    # Normalization for composite score (higher is better)
    def _norm_max(series: pd.Series) -> pd.Series:
        return (series - series.min()) / (series.max() - series.min() + 1e-9)

    # quality (max), speed = 1/latency (max), energy (min), cost (min), CO2 (min)
    df["_n_quality"] = _norm_max(df["answer_quality"])
    df["_n_speed"] = _norm_max(1.0 / df["inference_seconds"].replace(0, np.nan))
    df["_n_energy_inv"] = _norm_max(1.0 / df["energy"].replace(0, np.nan))
    if "co2_emission" in df.columns:
        df["_n_co2_inv"] = _norm_max(1.0 / df["co2_emission"].replace(0, np.nan))
    if "cost" in df.columns:
        df["_n_cost_inv"] = _norm_max(1.0 / df["cost"].replace(0, np.nan))

    return df


def compute_ranking(df: pd.DataFrame, w_quality: float, w_latency: float, w_energy: float, w_cost: float | None) -> pd.DataFrame:
    """Aggregate by model and compute a weighted composite score (higher = better).
    Also returns mean energy, latency, CO2 (if present), and cost (if present).
    """
    agg_dict = {
        "prompts": ("prompt", "nunique"),
        "mean_quality": ("answer_quality", "mean"),
        "mean_energy": ("energy", "mean"),
        "mean_latency": ("inference_seconds", "mean"),
        "mean_qps": ("quality_per_second", "mean"),
        "mean_qpe": ("quality_per_energy", "mean"),
    }
    if "co2_emission" in df.columns:
        agg_dict["mean_co2"] = ("co2_emission", "mean")
    if "cost" in df.columns:
        agg_dict["mean_cost"] = ("cost", "mean")

    agg = df.groupby("model", as_index=False).agg(**agg_dict)

    def _norm_max(series: pd.Series) -> pd.Series:
        return (series - series.min()) / (series.max() - series.min() + 1e-9)

    agg["n_quality"] = _norm_max(agg["mean_quality"])
    agg["n_speed"] = _norm_max(1.0 / agg["mean_latency"].replace(0, np.nan))
    agg["n_energy_inv"] = _norm_max(1.0 / agg["mean_energy"].replace(0, np.nan))
    if "mean_co2" in agg.columns:
        agg["n_co2_inv"] = _norm_max(1.0 / agg["mean_co2"].replace(0, np.nan))
    if "mean_cost" in agg.columns:
        agg["n_cost_inv"] = _norm_max(1.0 / agg["mean_cost"].replace(0, np.nan))

    use_cost = ("mean_cost" in agg.columns)
    weights = np.array([w_quality, w_latency, w_energy] + ([w_cost] if use_cost else []))
    weights = weights / (weights.sum() + 1e-12)

    agg["composite_score"] = (
        weights[0] * agg["n_quality"] +
        weights[1] * agg["n_speed"] +
        weights[2] * agg["n_energy_inv"] +
        (weights[3] * agg["n_cost_inv"] if use_cost else 0)
    )

    # Note: by default we don't include CO₂ in the composite score
    # (easy to add later with a dedicated weight if you want)
    agg = agg.sort_values("composite_score", ascending=False).reset_index(drop=True)
    return agg


# =========================
# --------- UI ------------
# =========================

st.set_page_config(page_title="Green AI: Model Trade-off Dashboard", layout="wide", page_icon="⚖️")

# ---- Header
st.markdown(
    """
    <div style="display:flex;align-items:center;gap:12px;">
      <span style="font-size:2rem">⚖️</span>
      <div>
        <h2 style="margin:0">Green AI — Model Trade-off Dashboard</h2>
        <p style="margin:0;color:#6b7280">Data source: <code>Excel_Sheet_ComparAI.xlsx</code></p>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Weights (Composite Score)")
    w_quality = st.slider("Quality weight", 0.0, 1.0, 0.5, 0.05)
    w_latency = st.slider("Latency weight (lower is better)", 0.0, 1.0, 0.2, 0.05)
    w_energy = st.slider("Energy weight (lower is better)", 0.0, 1.0, 0.2, 0.05)
    w_cost = st.slider("Cost weight (lower is better)", 0.0, 1.0, 0.1, 0.05)

    st.markdown("---")
    # Read Excel sheets
    try:
        sheet_names = read_excel_source(EXCEL_PATH)
        sheet_sel = st.selectbox("Excel sheet", sheet_names, index=0)
    except Exception as e:
        st.error(str(e))
        st.stop()

# Load data
try:
    df = load_sheet(EXCEL_PATH, sheet_sel)
    st.success(f"Loaded sheet: '{sheet_sel}' — {len(df)} rows, {df['model'].nunique()} models, {df['prompt'].nunique()} prompts")
except Exception as e:
    st.error(str(e))
    st.stop()

# Filters
with st.sidebar:
    st.markdown("---")
    st.header("🎯 Filters")
    prompt_opts = sorted(df["prompt"].astype(str).unique())
    model_opts = sorted(df["model"].unique())
    type_opts = sorted(df["type_model"].dropna().unique()) if "type_model" in df.columns else []

    sel_prompts = st.multiselect("Prompts", prompt_opts, default=prompt_opts)
    sel_models = st.multiselect("Models", model_opts, default=model_opts)
    if type_opts:
        sel_types = st.multiselect("Type (small/medium/large)", type_opts, default=type_opts)
    else:
        sel_types = []

mask = (
    df["prompt"].astype(str).isin(sel_prompts)
    & df["model"].isin(sel_models)
    & (df["type_model"].isin(sel_types) if sel_types else True)
)
df_f = df.loc[mask].copy()

# Ranking (Best trade-off table)
use_cost_weight = w_cost if ("cost" in df_f.columns) else None
rank = compute_ranking(df_f, w_quality, w_latency, w_energy, use_cost_weight)

# Attach type_model to rank if available (for coloring the bar chart)
if "type_model" in df_f.columns:
    type_by_model = (
        df_f[["model", "type_model"]]
        .dropna()
        .groupby("model")["type_model"]
        .agg(lambda s: s.mode().iat[0] if not s.mode().empty else s.iloc[0])
        .reset_index()
    )
    rank = rank.merge(type_by_model, on="model", how="left")

# =========================
# -------- KPI Row --------
# =========================

if "co2_emission" in df_f.columns:
    k1, k2, k3, k4, k5 = st.columns(5)
else:
    k1, k2, k3, k4 = st.columns(4)

k1.metric("# Prompts", f"{df_f['prompt'].nunique()}")
k2.metric("# Models", f"{df_f['model'].nunique()}")
k3.metric("Mean Quality", f"{df_f['answer_quality'].mean():.2f}")
k4.metric("Mean Latency (s)", f"{df_f['inference_seconds'].mean():.2f}")

# Optional CO2 KPI if available
if "co2_emission" in df_f.columns:
    k5.metric("Mean CO₂", f"{df_f['co2_emission'].mean():.4f}")


st.markdown("---")

# =========================
# 🥇 Best model per prompt
# =========================

st.subheader("Best model per prompt")

# Row-level composite using the same active weights
_has_cost = "_n_cost_inv" in df_f.columns
_w = np.array([w_quality, w_latency, w_energy] + ([w_cost] if _has_cost else []))
_w = _w / (_w.sum() + 1e-12)
_components = [df_f["_n_quality"], df_f["_n_speed"], df_f["_n_energy_inv"]] + ([df_f["_n_cost_inv"]] if _has_cost else [])
df_f["_row_composite"] = sum(w * comp for w, comp in zip(_w, _components))

_best = (
    df_f.sort_values(["prompt", "_row_composite"], ascending=[True, False])
        .groupby("prompt", as_index=False)
        .first()
)

_best_display_cols = ["prompt", "model", "answer_quality", "energy"]
if "co2_emission" in df_f.columns:
    _best_display_cols.append("co2_emission")
_best_display_cols += ["inference_seconds", "_row_composite"]

st.dataframe(
    _best[_best_display_cols].rename(columns={"_row_composite": "composite_score"}).style.format({
        "answer_quality": "{:.2f}",
        "energy": "{:.4f}",
        "co2_emission": "{:.4f}" if "co2_emission" in df_f.columns else "{:.4f}",
        "inference_seconds": "{:.2f}",
        "composite_score": "{:.3f}",
    }),
    use_container_width=True,
)


st.markdown("---")

# =========================
# Visual comparisons
# =========================

st.subheader("Visual comparisons")

(tab_bar, tab_q_energy, tab_q_co2, tab_q_lat, tab_radar, tab_box) = st.tabs([
    "Bar: Composite score",
    "Scatter: Quality vs Energy",
    "Scatter: Quality vs CO₂",
    "Scatter: Quality vs Latency",
    "Radar by model",
    "Boxplots by model",
])

with tab_bar:
    fig_bar = px.bar(
        rank, x="model", y="composite_score",
        color=("type_model" if "type_model" in rank.columns else None),
        title="Composite score by model",
        text=rank["composite_score"].round(3),
        template="simple_white"
    )
    fig_bar.update_traces(textposition="outside")
    fig_bar.update_layout(xaxis_title="", yaxis_title="Score (0–1)")
    st.plotly_chart(fig_bar, use_container_width=True)

with tab_q_energy:
    color_col = "type_model" if "type_model" in df_f.columns else "model"
    fig_qe = px.scatter(
        df_f, x="energy", y="answer_quality", color=color_col,
        hover_data=["model", "prompt", "inference_seconds", "co2_emission"] if "co2_emission" in df_f.columns else ["model", "prompt", "inference_seconds"],
        title="Quality vs Energy",
        template="simple_white"
    )
    fig_qe.update_layout(xaxis_title="Energy (consistent unit)", yaxis_title="Answer quality")
    st.plotly_chart(fig_qe, use_container_width=True)

with tab_q_co2:
    if "co2_emission" in df_f.columns:
        color_col = "type_model" if "type_model" in df_f.columns else "model"
        fig_co2 = px.scatter(
            df_f, x="co2_emission", y="answer_quality", color=color_col,
            hover_data=["model", "prompt", "inference_seconds"],
            title="Quality vs CO₂",
            template="simple_white"
        )
        fig_co2.update_layout(xaxis_title="CO₂ (consistent unit)", yaxis_title="Answer quality")
        st.plotly_chart(fig_co2, use_container_width=True)
    else:
        st.info("Column `CO2_emission` not found in this sheet.")

with tab_q_lat:
    color_col = "type_model" if "type_model" in df_f.columns else "model"
    fig_lat2 = px.scatter(
        df_f, x="inference_seconds", y="answer_quality", color=color_col,
        hover_data=["model", "prompt"],
        title="Quality vs Latency",
        template="simple_white"
    )
    fig_lat2.update_layout(xaxis_title="Latency (s)", yaxis_title="Answer quality")
    st.plotly_chart(fig_lat2, use_container_width=True)

with tab_radar:
    st.write("Select 2–6 models to compare on a normalized radar.")
    models_all = sorted(df_f["model"].unique())
    sel_models_radar = st.multiselect("Models (radar)", models_all, default=models_all[: min(5, len(models_all))], key="radar_models")
    radar_df = (
        df_f[df_f["model"].isin(sel_models_radar)]
        .groupby("model", as_index=False)
        .agg(
            q=("_n_quality", "mean"),
            spd=("_n_speed", "mean"),
            co2=("_n_co2_inv", "mean") if "_n_co2_inv" in df_f.columns else ("_n_energy_inv", "mean"),
        )
    )
    # Rename for display
    radar_df = radar_df.rename(columns={
        "q": "Quality (norm.) ↑",
        "spd": "Speed (norm.) ↑",
        "co2": "CO₂ (norm.) ↑ (lower = better)",
    })
    categories = ["Quality (norm.) ↑", "Speed (norm.) ↑", "CO₂ (norm.) ↑ (lower = better)"]
    fig_radar = go.Figure()
    for _, row in radar_df.iterrows():
        fig_radar.add_trace(go.Scatterpolar(r=row[categories].values, theta=categories, fill='toself', name=row["model"]))
    fig_radar.update_layout(title="Normalized radar (higher = better)", polar=dict(radialaxis=dict(visible=True, range=[0, 1])))
    st.plotly_chart(fig_radar, use_container_width=True)

with tab_box:
    colA, colB = st.columns(2)
    with colA:
        fig_bq = px.box(df_f, x="model", y="answer_quality", points="all", title="Quality distribution by model", template="simple_white")
        st.plotly_chart(fig_bq, use_container_width=True)
    with colB:
        fig_bl = px.box(df_f, x="model", y="inference_seconds", points="all", title="Latency distribution by model (s)", template="simple_white")
        st.plotly_chart(fig_bl, use_container_width=True)



st.markdown("---")

# =========================
# 🌿 CO₂ ranking by model
# =========================
if "co2_emission" in df_f.columns:
    st.subheader("🌿 CO₂ by model")

    co2_rank = (
        df_f.groupby("model", as_index=False)
            .agg(
                mean_co2=("co2_emission", "mean"),
                prompts=("prompt", "nunique"),
                mean_quality=("answer_quality", "mean"),
                mean_latency=("inference_seconds", "mean"),
            )
            .sort_values("mean_co2", ascending=True)
    )

    # Top-3 cards (lower = better)
    top_n = min(3, len(co2_rank))
    if top_n > 0:
        cols = st.columns(top_n)
        for i in range(top_n):
            row = co2_rank.iloc[i]
            cols[i].metric(
                label=f"#{i+1} {row['model']}",
                value=f"{row['mean_co2']:.4f}",
                help="Lower is better (mean CO₂)"
            )

    # Bar chart
    fig_co2bar = px.bar(
        co2_rank, x="model", y="mean_co2",
        title="Mean CO₂ by model (lower = better)",
        text=co2_rank["mean_co2"].round(4),
        template="simple_white"
    )
    fig_co2bar.update_traces(textposition="outside")
    fig_co2bar.update_layout(xaxis_title="", yaxis_title="Mean CO₂")
    st.plotly_chart(fig_co2bar, use_container_width=True)

    # Detailed table
    st.dataframe(
        co2_rank.style.format({
            "mean_co2": "{:.4f}",
            "mean_quality": "{:.2f}",
            "mean_latency": "{:.2f}",
        }),
        use_container_width=True,
    )

    st.markdown("---")


# =========================
# ---- Best trade-off ------
# =========================

st.subheader("🏁 Final Best Trade-off Table (by composite score)")

# Dynamic columns (add mean_co2 / mean_cost if present)
show_cols = ["model", "prompts", "mean_quality", "mean_latency", "mean_energy"]
if "mean_co2" in rank.columns:
    show_cols.append("mean_co2")
if "mean_cost" in rank.columns:
    show_cols.append("mean_cost")
show_cols.append("composite_score")

# Dynamic formatting
fmt = {
    "mean_quality": "{:.2f}",
    "mean_latency": "{:.2f}",
    "mean_energy": "{:.4f}",
    "composite_score": "{:.3f}",
}
if "mean_co2" in rank.columns:
    fmt["mean_co2"] = "{:.4f}"
if "mean_cost" in rank.columns:
    fmt["mean_cost"] = "{:.4f}"

st.dataframe(
    rank[show_cols].style.format(fmt),
    use_container_width=True,
)

# =========================
# ------ Downloads --------
# =========================

st.markdown("---")
st.subheader("📤 Export")
col1, col2 = st.columns(2)
with col1:
    st.download_button(
        "Download filtered rows (CSV)",
        data=df_f.to_csv(index=False).encode("utf-8"),
        file_name="filtered_rows.csv",
        mime="text/csv",
    )
with col2:
    st.download_button(
        "Download trade-off table (CSV)",
        data=rank.to_csv(index=False).encode("utf-8"),
        file_name="best_tradeoff_table.csv",
        mime="text/csv",
    )

st.caption("Tip: adjust the weights in the sidebar to reflect your Green AI priorities (quality vs speed vs energy vs cost).")
