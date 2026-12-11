import os
import re
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tabpfn import TabPFNClassifier
    HAS_TABPFN = True
except ImportError:
    HAS_TABPFN = False

# ==============================================================================
# KONFIGURASI HALAMAN & SECRET TOKEN
# ==============================================================================
st.set_page_config(
    page_title="IDX UMA Surveillance — Early-Warning Benchmark",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "TABPFN_TOKEN" in st.secrets:
    os.environ["TABPFN_TOKEN"] = st.secrets["TABPFN_TOKEN"]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==============================================================================
# CUSTOM CSS: BENTO GRID ASLI DENGAN BORDERED CONTAINER & 1-ROW FULL NAVBAR
# ==============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    background-color: #F4F5F7;
    color: #18181B;
}

.stApp {
    background-color: #F4F5F7;
}

header[data-testid="stHeader"] { display: none; }
footer { display: none; }

.block-container {
    padding-top: 1.1rem !important;
    padding-bottom: 2rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 100% !important;
}

/* Brand Logo Kiri */
.top-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 800;
    font-size: 1.2rem;
    color: #18181B;
    height: 44px;
}
.brand-badge {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: linear-gradient(135deg, #FF6B3D 0%, #F95A2C 100%);
    color: white;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 0.95rem;
    box-shadow: 0 4px 10px rgba(249, 90, 44, 0.25);
    flex-shrink: 0;
}

/* Navbar Pill 1 Baris Penuh (Tidak Boleh Wrap ke 2 Baris) */
div[data-testid="stRadio"] {
    width: 100%;
    display: flex;
    justify-content: center;
}
div[data-testid="stRadio"] > div {
    background-color: #FFFFFF;
    padding: 4px 6px;
    border-radius: 999px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.03);
    display: flex !important;
    flex-wrap: nowrap !important;
    justify-content: space-between;
    width: 100%;
    border: 1px solid #E5E7EB;
    gap: 2px;
}
div[data-testid="stRadio"] > div > label {
    background-color: transparent !important;
    padding: 6px 12px !important;
    border-radius: 999px !important;
    margin: 0 !important;
    cursor: pointer;
    white-space: nowrap !important;
    flex: 1;
    text-align: center;
    justify-content: center;
    transition: all 0.15s ease;
}
div[data-testid="stRadio"] > div > label p {
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    color: #52525B !important;
    white-space: nowrap !important;
}
div[data-testid="stRadio"] > div > label:has(input:checked) {
    background-color: #18181B !important;
}
div[data-testid="stRadio"] > div > label:has(input:checked) p {
    color: #FFFFFF !important;
}
div[data-testid="stRadio"] > div > label > div:first-child {
    display: none !important;
}

/* Style st.container(border=True) menjadi Kartu Bento Putih Murni */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border-radius: 20px !important;
    border: 1px solid #EAECEF !important;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.03) !important;
    padding: 18px 20px !important;
}

/* Typography & Badges */
.card-eyebrow {
    font-size: 0.82rem;
    font-weight: 600;
    color: #71717A;
}
.hero-number {
    font-size: 2.25rem;
    font-weight: 800;
    color: #18181B;
    letter-spacing: -0.03em;
    line-height: 1.1;
    margin: 4px 0 8px 0;
}
.pill-green {
    display: inline-block;
    background-color: #ECFDF5;
    color: #059669;
    font-weight: 700;
    font-size: 0.74rem;
    padding: 2px 9px;
    border-radius: 999px;
}
.pill-coral {
    display: inline-block;
    background-color: #FFF7ED;
    color: #F95A2C;
    font-weight: 700;
    font-size: 0.74rem;
    padding: 2px 9px;
    border-radius: 999px;
}

/* 4-Model Strip di Kartu Kiri */
.model-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin-top: 12px;
}
.model-chip {
    background-color: #F8F9FA;
    border: 1px solid #ECEEF2;
    border-radius: 12px;
    padding: 9px 10px;
}
.model-chip-active {
    background-color: #FFF7ED;
    border: 1px solid #FDBA74;
    border-radius: 12px;
    padding: 9px 10px;
}
.model-chip-name {
    font-size: 0.72rem;
    font-weight: 700;
    color: #52525B;
}
.model-chip-val {
    font-size: 0.98rem;
    font-weight: 800;
    color: #18181B;
    margin-top: 2px;
}

/* 2x2 KPI Boxes di Kartu Tengah */
.kpi-grid-2x2 {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 12px;
}
.kpi-coral {
    background: linear-gradient(135deg, #FF7143 0%, #F95A2C 100%);
    color: #FFFFFF;
    border-radius: 16px;
    padding: 15px 16px;
    box-shadow: 0 6px 16px rgba(249, 90, 44, 0.22);
}
.kpi-neutral {
    background-color: #F8F9FA;
    border: 1px solid #ECEEF2;
    border-radius: 16px;
    padding: 15px 16px;
}
.kpi-lbl {
    font-size: 0.78rem;
    font-weight: 600;
    opacity: 0.88;
}
.kpi-val {
    font-size: 1.55rem;
    font-weight: 800;
    margin: 4px 0 2px 0;
    letter-spacing: -0.02em;
}
.kpi-foot {
    font-size: 0.72rem;
    opacity: 0.85;
}

/* Progress Bar Alert Budget */
.budget-bar-bg {
    width: 100%;
    height: 10px;
    background-color: #F1F2F4;
    border-radius: 999px;
    overflow: hidden;
    margin: 10px 0 6px 0;
}
.budget-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #FF784E 0%, #F95A2C 100%);
    border-radius: 999px;
}

/* Tombol Bulat */
div.stButton > button {
    border-radius: 999px !important;
    font-weight: 600 !important;
    font-size: 0.83rem !important;
    padding: 0.4rem 1rem !important;
    border: 1px solid #E4E4E7 !important;
}
div.stButton > button[kind="primary"] {
    background-color: #18181B !important;
    color: #FFFFFF !important;
    border: none !important;
}
div.stButton > button[kind="primary"]:hover {
    background-color: #F95A2C !important;
}
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# ARSITEKTUR MODEL SAMBA (BI-DIRECTIONAL SSM + ADAPTIVE GCN)
# ==============================================================================
class SelectiveSSMBlock(nn.Module):
    def __init__(self, d_model, d_state=16):
        super().__init__()
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, d_model * 2)
        self.dt_proj = nn.Linear(d_model, d_model)
        self.B_proj = nn.Linear(d_model, d_state)
        self.C_proj = nn.Linear(d_model, d_state)
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_model, 1))
        )
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, u):
        B, L, D = u.shape
        x, res = self.in_proj(u).chunk(2, dim=-1)
        x = F.silu(x)
        delta = F.softplus(self.dt_proj(x))
        B_t, C_t = self.B_proj(x), self.C_proj(x)
        A = -torch.exp(self.A_log)
        h = torch.zeros(B, D, self.d_state, device=u.device)
        outputs = []
        for s in range(L):
            h = (
                torch.exp(delta[:, s].unsqueeze(-1) * A.unsqueeze(0)) * h
                + (delta[:, s].unsqueeze(-1) * B_t[:, s].unsqueeze(1)) * x[:, s].unsqueeze(-1)
            )
            outputs.append(torch.sum(h * C_t[:, s].unsqueeze(1), dim=-1))
        return self.out_proj(torch.stack(outputs, dim=1) * F.silu(res))


class SAMBAClassifier(nn.Module):
    def __init__(self, n_features=10, d_model=32, d_state=16, dropout=0.2):
        super().__init__()
        self.input_embed = nn.Linear(n_features, d_model)
        self.fwd_ssm = SelectiveSSMBlock(d_model, d_state)
        self.bwd_ssm = SelectiveSSMBlock(d_model, d_state)
        self.norm = nn.LayerNorm(d_model)
        self.node_emb1 = nn.Parameter(torch.randn(d_model, 8))
        self.node_emb2 = nn.Parameter(torch.randn(8, d_model))
        self.gcn_weight = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.input_embed(x)
        z = self.norm(h + self.fwd_ssm(h) + torch.flip(self.bwd_ssm(torch.flip(h, dims=[1])), dims=[1]))
        adj = torch.softmax(torch.relu(self.node_emb1 @ self.node_emb2), dim=-1)
        z_gcn = torch.relu(self.gcn_weight(z @ adj))
        return self.head(self.dropout(z_gcn[:, -1, :])).squeeze(-1)


# ==============================================================================
# FEATURE ENGINEERING PIPELINE UNTUK DATA UPLOAD PENGGUNA
# ==============================================================================
def extract_features_for_inference(df_raw, lookback_L=5, roll_W=10):
    df = df_raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    required_cols = {"ticker", "date", "open", "high", "low", "close", "volume"}
    if not required_cols.issubset(set(df.columns)):
        missing = required_cols - set(df.columns)
        raise ValueError(f"Kolom CSV kurang: {missing}. Wajib memuat: {sorted(list(required_cols))}")

    df["date"] = pd.to_datetime(df["date"])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["ticker", "date", "open", "high", "low", "close", "volume"])
    df = df[df["volume"] > 0].sort_values(["ticker", "date"]).reset_index(drop=True)

    feature_cols = ["r_t", "R_t", "G_t", "VR_t", "vol_5", "vol_w", "CR_3", "CR_5", "z_r", "z_logV"]
    X_seq_list, X_flat_list, meta_list = [], [], []

    for ticker, grp in df.groupby("ticker"):
        grp = grp.sort_values("date").reset_index(drop=True)
        if len(grp) < (roll_W + lookback_L):
            continue

        grp["r_t"] = np.log(grp["close"] / grp["close"].shift(1))
        grp["R_t"] = (grp["high"] - grp["low"]) / grp["close"]
        grp["G_t"] = (grp["close"] - grp["open"]) / grp["open"]
        grp["VR_t"] = grp["volume"] / grp["volume"].shift(1).rolling(roll_W, min_periods=roll_W).mean()
        grp["vol_5"] = grp["r_t"].rolling(5, min_periods=5).std(ddof=1)
        grp["vol_w"] = grp["r_t"].rolling(roll_W, min_periods=roll_W).std(ddof=1)
        grp["CR_3"] = grp["r_t"].rolling(3, min_periods=3).sum()
        grp["CR_5"] = grp["r_t"].rolling(5, min_periods=5).sum()

        mu_rw = grp["r_t"].shift(1).rolling(roll_W, min_periods=roll_W).mean()
        sd_rw = grp["r_t"].shift(1).rolling(roll_W, min_periods=roll_W).std(ddof=1)
        grp["z_r"] = (grp["r_t"] - mu_rw) / (sd_rw + 1e-8)

        log_v = np.log(grp["volume"])
        mu_vw = log_v.shift(1).rolling(roll_W, min_periods=roll_W).mean()
        sd_vw = log_v.shift(1).rolling(roll_W, min_periods=roll_W).std(ddof=1)
        grp["z_logV"] = (log_v - mu_vw) / (sd_vw + 1e-8)

        feat_matrix = grp[feature_cols].values
        for t in range(lookback_L - 1, len(grp)):
            window = feat_matrix[t - lookback_L + 1 : t + 1]
            if not np.isfinite(window).all():
                continue
            row = grp.iloc[t]
            X_seq_list.append(window)
            X_flat_list.append(window.flatten())
            meta_list.append({
                "ticker": ticker,
                "date": row["date"],
                "close": float(row["close"]),
                "volume": int(row["volume"]),
                "r_t": float(row["r_t"]),
                "VR_t": float(row["VR_t"]),
                "CR_5": float(row["CR_5"]),
            })

    if not meta_list:
        raise ValueError("Tidak ada baris valid setelah warm-up 15 hari bursa. Pastikan tiap saham punya minimal 15 baris tanggal.")

    return (
        np.array(X_seq_list, dtype=np.float32),
        np.array(X_flat_list, dtype=np.float32),
        pd.DataFrame(meta_list),
    )


# ==============================================================================
# LOAD DATA CSV & MODEL LANGSUNG DARI ROOT DIRECTORY
# ==============================================================================
@st.cache_data
def load_all_data():
    preds = pd.read_csv(os.path.join(BASE_DIR, "dashboard_predictions.csv"))
    preds["date"] = pd.to_datetime(preds["date"])
    ohlcv = pd.read_csv(os.path.join(BASE_DIR, "ohlcv_idx_2026.csv"))
    ohlcv["date"] = pd.to_datetime(ohlcv["date"])
    uma = pd.read_csv(os.path.join(BASE_DIR, "uma_notices_2026.csv"))
    uma["uma_date"] = pd.to_datetime(uma["uma_date"])
    t1 = pd.read_csv(os.path.join(BASE_DIR, "table1_main_results.csv"))
    t2 = pd.read_csv(os.path.join(BASE_DIR, "table2_smote_replication.csv"))
    t3 = pd.read_csv(os.path.join(BASE_DIR, "table3_abrupt_vs_gradual.csv"))
    t4 = pd.read_csv(os.path.join(BASE_DIR, "table4_lift_decay.csv"))
    return preds, ohlcv, uma, t1, t2, t3, t4


@st.cache_resource
def load_trained_models():
    models = {}
    for k in [1, 3, 5]:
        bundle = {}
        rule_path = os.path.join(BASE_DIR, f"rule_k{k}.joblib")
        rf_path = os.path.join(BASE_DIR, f"rf_k{k}.joblib")
        tabpfn_path = os.path.join(BASE_DIR, f"tabpfn_ctx_k{k}.joblib")
        samba_path = os.path.join(BASE_DIR, f"samba_k{k}.pt")

        if os.path.exists(rule_path):
            bundle["rule"] = joblib.load(rule_path)
        if os.path.exists(rf_path):
            bundle["rf"] = joblib.load(rf_path)
        if os.path.exists(tabpfn_path):
            ctx_data = joblib.load(tabpfn_path)
            bundle["X_ctx"] = ctx_data["X_ctx"]
            bundle["y_ctx"] = ctx_data["y_ctx"]
        if os.path.exists(samba_path):
            states = torch.load(samba_path, map_location="cpu")
            samba_models = []
            for st_dict in states:
                m = SAMBAClassifier(n_features=10)
                m.load_state_dict(st_dict)
                m.eval()
                samba_models.append(m)
            bundle["samba"] = samba_models

        if bundle:
            models[k] = bundle
    return models


def run_live_prediction(X_seq, X_flat, meta_df, trained_models, horizon_k=3):
    m_bundle = trained_models.get(horizon_k, {})
    out = meta_df.copy()

    if "rule" in m_bundle:
        tau_r = m_bundle["rule"]["tau_r"]
        tau_vr = m_bundle["rule"]["tau_vr"]
        out["prob_rule"] = np.maximum(
            meta_df["r_t"].values / (tau_r + 1e-8),
            meta_df["VR_t"].values / (tau_vr + 1e-8),
        )
    else:
        out["prob_rule"] = np.nan

    if "rf" in m_bundle:
        out["prob_rf"] = m_bundle["rf"].predict_proba(X_flat)[:, 1]
    else:
        out["prob_rf"] = np.nan

    if HAS_TABPFN and "X_ctx" in m_bundle:
        tabpfn = TabPFNClassifier(device="cpu")
        tabpfn.fit(m_bundle["X_ctx"], m_bundle["y_ctx"])
        out["prob_tabpfn"] = np.nan_to_num(tabpfn.predict_proba(X_flat)[:, 1], nan=0.0)
    else:
        out["prob_tabpfn"] = np.nan

    if "samba" in m_bundle:
        with torch.no_grad():
            x_tensor = torch.tensor(X_seq, dtype=torch.float32)
            probs_seeds = [torch.sigmoid(m(x_tensor)).numpy() for m in m_bundle["samba"]]
        out["prob_samba"] = np.mean(probs_seeds, axis=0)
    else:
        out["prob_samba"] = np.nan

    return out


def parse_ci_string(val_str):
    nums = re.findall(r"[-+]?\d*\.\d+|\d+", str(val_str))
    if len(nums) >= 3:
        return float(nums[0]), float(nums[1]), float(nums[2])
    return 0.0, 0.0, 0.0


try:
    preds_df, ohlcv_df, uma_df, t1_df, t2_df, t3_df, t4_df = load_all_data()
    trained_models = load_trained_models()
except Exception as e:
    st.error(f"Gagal memuat file CSV dari direktori root. Detail: {e}")
    st.stop()

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Overview"

# ==============================================================================
# TOP NAVIGATION BAR — 1 BARIS PENUH POJOK KE POJOK
# ==============================================================================
nav_left, nav_mid, nav_right = st.columns([1.15, 3.65, 1.45], vertical_alignment="center")

with nav_left:
    st.markdown(
        '<div class="top-brand"><span class="brand-badge">U</span>IDX UMA Watch</div>',
        unsafe_allow_html=True,
    )

with nav_mid:
    pages = ["Overview", "Live Detector", "Ticker Inspector", "Lead-Time & Patterns", "SMOTE & UMA Log"]
    selected_page = st.radio(
        "Navigasi",
        options=pages,
        key="active_page",
        horizontal=True,
        label_visibility="collapsed",
    )

with nav_right:
    c_h, c_m = st.columns([0.85, 1.35])
    with c_h:
        selected_horizon = st.selectbox("Horizon", ["k=1", "k=3", "k=5"], index=1, label_visibility="collapsed")
    with c_m:
        model_map = {
            "SAMBA": "prob_samba",
            "TabPFN v2": "prob_tabpfn",
            "Random Forest": "prob_rf",
            "Threshold Rule": "prob_rule",
        }
        selected_model_short = st.selectbox("Model", list(model_map.keys()), index=0, label_visibility="collapsed")
        selected_model_col = model_map[selected_model_short]

horizon_k_int = int(selected_horizon.split("=")[1])

# ==============================================================================
# HEADER SUBTITLE & SLIDER ALERT BUDGET
# ==============================================================================
hdr_l, hdr_r = st.columns([3.4, 1.3], vertical_alignment="center")
with hdr_l:
    st.markdown(
        f"""
        <div style="margin: 4px 0 8px 0;">
            <div style="font-size: 1.75rem; font-weight: 800; color: #18181B; letter-spacing: -0.02em;">
                IDX Market Surveillance · Horizon {selected_horizon}
            </div>
            <div style="font-size: 0.86rem; color: #71717A;">
                Deteksi dini anomali harga & volume pra-UMA BEI ({horizon_k_int} hari bursa sebelum pengumuman resmi).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hdr_r:
    alert_pct = st.slider(
        "Kapasitas Investigasi Harian (Top-%)",
        min_value=1.0,
        max_value=10.0,
        value=2.0,
        step=0.5,
        format="Top %.1f%%",
    )

# Hitung Metrik Dinamis
sub_h = preds_df[preds_df["horizon"] == selected_horizon].copy()
threshold_val = float(np.quantile(sub_h[selected_model_col], 1.0 - (alert_pct / 100.0)))
sub_h["alert_triggered"] = (sub_h[selected_model_col] >= threshold_val).astype(int)

n_obs = len(sub_h)
n_pos = int(sub_h["actual_uma"].sum())
n_alerts = int(sub_h["alert_triggered"].sum())
tp = int(((sub_h["alert_triggered"] == 1) & (sub_h["actual_uma"] == 1)).sum())
prec_sim = tp / n_alerts if n_alerts > 0 else 0.0
rec_sim = tp / n_pos if n_pos > 0 else 0.0
lift_sim = (prec_sim / (n_pos / n_obs)) if (n_pos > 0 and n_obs > 0) else 0.0

parsed_t1 = t1_df.copy()
parsed_t1[["AP_Mean", "AP_Low", "AP_High"]] = parsed_t1["AP (95% CI)"].apply(lambda s: pd.Series(parse_ci_string(s)))
parsed_t1[["Lift_Mean", "Lift_Low", "Lift_High"]] = parsed_t1["Lift (95% CI)"].apply(lambda s: pd.Series(parse_ci_string(s)))
t1_h = parsed_t1[parsed_t1["Horizon"] == selected_horizon].set_index("Model")

lift_samba = t1_h.loc["SAMBA", "Lift_Mean"] if "SAMBA" in t1_h.index else 0.0
lift_tabpfn = t1_h.loc["TabPFN v2", "Lift_Mean"] if "TabPFN v2" in t1_h.index else 0.0
lift_rf = t1_h.loc["Random Forest", "Lift_Mean"] if "Random Forest" in t1_h.index else 0.0
lift_rule = t1_h.loc["Threshold Rule", "Lift_Mean"] if "Threshold Rule" in t1_h.index else 0.0
ap_active = t1_h.loc[selected_model_short, "AP_Mean"] if selected_model_short in t1_h.index else 0.0
lift_active_t1 = t1_h.loc[selected_model_short, "Lift_Mean"] if selected_model_short in t1_h.index else lift_sim

# ==============================================================================
# HALAMAN 1: OVERVIEW (BENTO GRID RAPI DENGAN CONTAINER ASLI)
# ==============================================================================
if selected_page == "Overview":
    # --- BARIS 1: 3 KARTU SEJAJAR DENGAN TINGGI SEIMBANG ---
    r1_c1, r1_c2, r1_c3 = st.columns([1.25, 1.05, 1.25], gap="medium")

    # KARTU 1: OPERATIONAL LIFT + AKSI CEPAT + PERBANDINGAN 4 MODEL
    with r1_c1:
        with st.container(border=True):
            st.markdown(
                f"""
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span class="card-eyebrow">Operational Lift · {selected_model_short}</span>
                    <span class="pill-coral">🇮🇩 BEI · {selected_horizon}</span>
                </div>
                <div class="hero-number">{lift_active_t1:.2f}× <span style="font-size:0.9rem; font-weight:600; color:#71717A;">vs random</span></div>
                <div style="margin-bottom:12px;">
                    <span class="pill-green">AP {ap_active:.4f}</span>
                    <span style="font-size:0.76rem; color:#71717A; margin-left:6px;">Base Rate {n_pos/n_obs:.2%}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            btn1, btn2 = st.columns(2)
            with btn1:
                st.button(
                    "🚀 Scan CSV Baru",
                    type="primary",
                    use_container_width=True,
                    on_click=lambda: st.session_state.update({"active_page": "Live Detector"}),
                )
            with btn2:
                st.button(
                    "🔍 Bedah Emiten",
                    use_container_width=True,
                    on_click=lambda: st.session_state.update({"active_page": "Ticker Inspector"}),
                )
            st.markdown(
                f"""
                <div style="margin-top:14px; font-size:0.78rem; font-weight:700; color:#18181B;">
                    Perbandingan Lift 4 Model ({selected_horizon})
                </div>
                <div class="model-strip">
                    <div class="{'model-chip-active' if selected_model_short=='SAMBA' else 'model-chip'}">
                        <div class="model-chip-name">SAMBA</div>
                        <div class="model-chip-val">{lift_samba:.2f}×</div>
                    </div>
                    <div class="{'model-chip-active' if selected_model_short=='TabPFN v2' else 'model-chip'}">
                        <div class="model-chip-name">TabPFN</div>
                        <div class="model-chip-val">{lift_tabpfn:.2f}×</div>
                    </div>
                    <div class="{'model-chip-active' if selected_model_short=='Random Forest' else 'model-chip'}">
                        <div class="model-chip-name">RF</div>
                        <div class="model-chip-val">{lift_rf:.2f}×</div>
                    </div>
                    <div class="{'model-chip-active' if selected_model_short=='Threshold Rule' else 'model-chip'}">
                        <div class="model-chip-name">Rule</div>
                        <div class="model-chip-val">{lift_rule:.2f}×</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # KARTU 2: 2x2 KPI MATRIX
    with r1_c2:
        with st.container(border=True):
            best_model_h = t1_h["Lift_Mean"].idxmax()
            best_lift_h = t1_h["Lift_Mean"].max()
            st.markdown(
                f"""
                <div class="kpi-grid-2x2">
                    <div class="kpi-coral">
                        <div class="kpi-lbl">Peak Lift ({selected_horizon})</div>
                        <div class="kpi-val">{best_lift_h:.2f}×</div>
                        <div class="kpi-foot">🏆 {best_model_h}</div>
                    </div>
                    <div class="kpi-neutral">
                        <div class="kpi-lbl">Alert Cutoff</div>
                        <div class="kpi-val">{threshold_val:.3f}</div>
                        <div class="kpi-foot">Top-{alert_pct:.1f}% Kuantil</div>
                    </div>
                    <div class="kpi-neutral">
                        <div class="kpi-lbl">UMA Tertangkap</div>
                        <div class="kpi-val">{tp} / {n_pos}</div>
                        <div class="kpi-foot"><span class="pill-green">Recall {rec_sim:.1%}</span></div>
                    </div>
                    <div class="kpi-neutral">
                        <div class="kpi-lbl">Sampel Uji</div>
                        <div class="kpi-val">{n_obs:,}</div>
                        <div class="kpi-foot">{sub_h['ticker'].nunique()} Saham BEI</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # KARTU 3: KURVA SENSITIVITAS LIFT LINTAS HORIZON (TERBUNGKUS RAPI DI DALAM KARTU)
    with r1_c3:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size:0.98rem; font-weight:800; color:#18181B;">Lead-Time Lift Trajectory (k = 1, 3, 5)</div>
                <div style="font-size:0.76rem; color:#71717A; margin-bottom:2px;">Daya deteksi 4 model menjelang pengumuman UMA</div>
                """,
                unsafe_allow_html=True,
            )
            fig_bento = px.line(
                parsed_t1,
                x="Horizon",
                y="Lift_Mean",
                color="Model",
                markers=True,
                color_discrete_map={
                    "SAMBA": "#F95A2C",
                    "TabPFN v2": "#18181B",
                    "Random Forest": "#10B981",
                    "Threshold Rule": "#9CA3AF",
                },
            )
            fig_bento.update_traces(line=dict(width=2.8), marker=dict(size=8))
            fig_bento.update_layout(
                height=195,
                margin=dict(l=5, r=5, t=25, b=5),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None, font=dict(size=10)),
                xaxis=dict(showgrid=False, title=None, tickfont=dict(weight="bold", color="#3F3F46")),
                yaxis=dict(showgrid=True, gridcolor="#F1F2F4", title=None, tickfont=dict(color="#71717A", size=10)),
            )
            st.plotly_chart(fig_bento, use_container_width=True, config={"displayModeBar": False})

    # --- BARIS 2: KIRI (MINI PREVIEW SAHAM UMA + BUDGET) & KANAN (TABEL SINYAL LENGKAP) ---
    r2_left, r2_right = st.columns([1.25, 2.3], gap="medium")

    with r2_left:
        with st.container(border=True):
            st.markdown(
                f"""
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:0.95rem; font-weight:800; color:#18181B;">Kuota Investigasi Harian</span>
                    <span class="pill-coral">{n_alerts:,} Alarm</span>
                </div>
                <div class="budget-bar-bg">
                    <div class="budget-bar-fill" style="width: {min(100, alert_pct * 10)}%;"></div>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:0.76rem; color:#71717A;">
                    <span>Top-{alert_pct:.1f}% kapasitas BEI</span>
                    <span>Total {n_obs:,} stock-days</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            all_tks = sorted(sub_h["ticker"].unique())
            if "DEWI" in all_tks:
                all_tks.remove("DEWI")
                preview_options = ["DEWI"] + all_tks
            else:
                preview_options = all_tks

            p_head1, p_head2 = st.columns([1.6, 1.0], vertical_alignment="center")
            with p_head1:
                st.markdown('<div style="font-size:0.95rem; font-weight:800; color:#18181B;">Quick Stock Chart</div>', unsafe_allow_html=True)
            with p_head2:
                quick_tk = st.selectbox("Quick Ticker", preview_options, index=0, label_visibility="collapsed")

            q_ohlcv = ohlcv_df[ohlcv_df["ticker"] == quick_tk].sort_values("date")
            q_uma_dates = uma_df[uma_df["ticker"] == quick_tk]["uma_date"].tolist()
            fig_mini = go.Figure()
            fig_mini.add_trace(
                go.Scatter(
                    x=q_ohlcv["date"],
                    y=q_ohlcv["close"],
                    mode="lines",
                    line=dict(color="#18181B", width=2),
                    fill="tozeroy",
                    fillcolor="rgba(249, 90, 44, 0.08)",
                    name="Close",
                )
            )
            for u_d in q_uma_dates:
                fig_mini.add_vline(x=u_d, line_width=1.5, line_dash="dash", line_color="#F95A2C")
            fig_mini.update_layout(
                height=165,
                margin=dict(l=5, r=5, t=10, b=5),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                xaxis=dict(showgrid=False, tickfont=dict(size=10, color="#71717A")),
                yaxis=dict(showgrid=True, gridcolor="#F1F2F4", tickfont=dict(size=10, color="#71717A")),
            )
            st.plotly_chart(fig_mini, use_container_width=True, config={"displayModeBar": False})

    with r2_right:
        with st.container(border=True):
            t_col1, t_col2, t_col3 = st.columns([1.7, 1.2, 1.0], vertical_alignment="center")
            with t_col1:
                st.markdown(
                    f'<div style="font-size:1.02rem; font-weight:800; color:#18181B;">Top Surveillance Signals ({selected_model_short})</div>',
                    unsafe_allow_html=True,
                )
            with t_col2:
                search_sig = st.text_input("Search", placeholder="🔍 Cari kode saham...", label_visibility="collapsed").strip().upper()
            with t_col3:
                only_uma_sig = st.selectbox("Filter", ["Semua Sinyal", "Actual UMA Only"], label_visibility="collapsed")

            sig_df = sub_h.sort_values(selected_model_col, ascending=False).copy()
            if search_sig:
                sig_df = sig_df[sig_df["ticker"].str.contains(search_sig)]
            if only_uma_sig == "Actual UMA Only":
                sig_df = sig_df[sig_df["actual_uma"] == 1]

            top_view = sig_df.head(9)[
                ["ticker", "date", "r_t", "VR_t", "prob_samba", "prob_tabpfn", "prob_rf", "actual_uma"]
            ].copy()
            top_view["date"] = top_view["date"].dt.strftime("%d %b %Y")
            top_view["r_t"] = top_view["r_t"].map(lambda x: f"{x*100:+.2f}%")
            top_view["VR_t"] = top_view["VR_t"].map(lambda x: f"{x:.2f}×")
            top_view["prob_samba"] = top_view["prob_samba"].map(lambda x: f"{x:.4f}")
            top_view["prob_tabpfn"] = top_view["prob_tabpfn"].map(lambda x: f"{x:.4f}")
            top_view["prob_rf"] = top_view["prob_rf"].map(lambda x: f"{x:.4f}")
            top_view["actual_uma"] = top_view["actual_uma"].map(lambda x: "🚨 UMA" if x == 1 else "🟡 Watch")
            top_view.columns = ["Emiten", "Tanggal", "Return", "Vol Ratio", "SAMBA", "TabPFN", "RF", "Status"]
            st.dataframe(top_view, use_container_width=True, hide_index=True, height=325)

# ==============================================================================
# HALAMAN 2: LIVE UMA DETECTOR (UPLOAD CSV PENGGUNA)
# ==============================================================================
elif selected_page == "Live Detector":
    with st.container(border=True):
        st.subheader(f"🚀 Live UMA Early-Warning Scanner ({selected_horizon})")
        st.markdown(
            "Unggah data OHLCV harian saham BEI (CSV) untuk memindai skor risiko pra-UMA menggunakan "
            "model terlatih yang tersimpan di direktori aplikasi."
        )

        col_up, col_tpl = st.columns([2.4, 1], vertical_alignment="center")
        with col_up:
            uploaded_file = st.file_uploader(
                "Upload CSV OHLCV (wajib: ticker, date, open, high, low, close, volume — minimal 15 hari bursa/saham)",
                type=["csv"],
            )
        with col_tpl:
            sample_tickers = ohlcv_df["ticker"].unique()[:5]
            sample_csv = ohlcv_df[ohlcv_df["ticker"].isin(sample_tickers)].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Sample CSV (5 Emiten)",
                data=sample_csv,
                file_name="sample_ohlcv_idx.csv",
                mime="text/csv",
                use_container_width=True,
            )

        if not trained_models:
            st.warning("File bobot model (`samba_k*.pt`, `tabpfn_ctx_k*.joblib`, dll.) belum ditemukan di direktori root.")
        elif uploaded_file is not None:
            try:
                user_df = pd.read_csv(uploaded_file)
                with st.spinner("Mengekstrak 10 fitur teknikal & menjalankan inferensi model..."):
                    X_seq_u, X_flat_u, meta_u = extract_features_for_inference(user_df)
                    res_u = run_live_prediction(X_seq_u, X_flat_u, meta_u, trained_models, horizon_k=horizon_k_int)

                active_col = selected_model_col
                if res_u[active_col].isna().all():
                    for fallback_col in ["prob_samba", "prob_tabpfn", "prob_rf", "prob_rule"]:
                        if not res_u[fallback_col].isna().all():
                            active_col = fallback_col
                            break

                ref_dist = sub_h[active_col].values
                live_cutoff = float(np.quantile(ref_dist, 1.0 - (alert_pct / 100.0)))
                watch_cutoff = float(np.quantile(ref_dist, 0.90))

                res_u["status_peringatan"] = np.where(
                    res_u[active_col] >= live_cutoff,
                    "🚨 HIGH RISK",
                    np.where(res_u[active_col] >= watch_cutoff, "⚠️ WATCHLIST", "✅ NORMAL"),
                )

                latest_per_ticker = (
                    res_u.sort_values("date")
                    .groupby("ticker", as_index=False)
                    .last()
                    .sort_values(active_col, ascending=False)
                )

                st.success(
                    f"Selesai memindai **{len(res_u):,}** observasi dari **{res_u['ticker'].nunique()}** emiten "
                    f"(Cutoff Top-{alert_pct:.1f}% = `{live_cutoff:.4f}`)."
                )

                disp_latest = latest_per_ticker[[
                    "ticker", "date", "close", "r_t", "VR_t",
                    "prob_samba", "prob_tabpfn", "prob_rf", "prob_rule", "status_peringatan"
                ]].copy()
                disp_latest["date"] = disp_latest["date"].dt.strftime("%Y-%m-%d")
                disp_latest["r_t"] = disp_latest["r_t"].map(lambda x: f"{x*100:+.2f}%")
                disp_latest["VR_t"] = disp_latest["VR_t"].map(lambda x: f"{x:.2f}×")
                for c_m in ["prob_samba", "prob_tabpfn", "prob_rf", "prob_rule"]:
                    disp_latest[c_m] = disp_latest[c_m].map(lambda x: f"{x:.4f}" if pd.notna(x) else "—")
                disp_latest.columns = [
                    "Emiten", "Tanggal", "Close", "Return 1D", "Vol Ratio",
                    "SAMBA", "TabPFN v2", "Random Forest", "Threshold Rule", "Status"
                ]
                st.dataframe(disp_latest, use_container_width=True, hide_index=True)

                sel_live_tk = st.selectbox("Grafik Evolusi Skor Risiko (Emiten Upload):", latest_per_ticker["ticker"].tolist())
                tk_live = res_u[res_u["ticker"] == sel_live_tk].sort_values("date")
                fig_live = go.Figure()
                if not tk_live["prob_samba"].isna().all():
                    fig_live.add_trace(go.Scatter(x=tk_live["date"], y=tk_live["prob_samba"], name="SAMBA", line=dict(color="#F95A2C", width=3)))
                if not tk_live["prob_tabpfn"].isna().all():
                    fig_live.add_trace(go.Scatter(x=tk_live["date"], y=tk_live["prob_tabpfn"], name="TabPFN v2", line=dict(color="#18181B", width=2.5, dash="dash")))
                if not tk_live["prob_rf"].isna().all():
                    fig_live.add_trace(go.Scatter(x=tk_live["date"], y=tk_live["prob_rf"], name="Random Forest", line=dict(color="#10B981", width=2, dash="dashdot")))
                if not tk_live["prob_rule"].isna().all():
                    fig_live.add_trace(go.Scatter(x=tk_live["date"], y=tk_live["prob_rule"], name="Threshold Rule", line=dict(color="#A1A1AA", width=1.8, dash="dot")))
                fig_live.add_hline(y=live_cutoff, line_dash="dot", line_color="#F95A2C", annotation_text=f"Cutoff ({live_cutoff:.4f})")
                fig_live.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10), hovermode="x unified", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_live, use_container_width=True)

                csv_out = res_u.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="💾 Download Hasil Deteksi Lengkap (CSV)",
                    data=csv_out,
                    file_name=f"uma_detection_{selected_horizon}.csv",
                    mime="text/csv",
                )
            except Exception as err:
                st.error(f"Error memproses CSV: {err}")

# ==============================================================================
# HALAMAN 3: TICKER INSPECTOR (CASE STUDY PER SAHAM)
# ==============================================================================
elif selected_page == "Ticker Inspector":
    with st.container(border=True):
        uma_tickers_in_test = sorted(sub_h.loc[sub_h["actual_uma"] == 1, "ticker"].unique())
        all_test_tickers = sorted(sub_h["ticker"].unique())

        c_f1, c_f2 = st.columns([1.5, 2], vertical_alignment="center")
        with c_f1:
            filter_only_uma = st.checkbox(
                f"Hanya emiten dengan pengumuman UMA pada {selected_horizon} ({len(uma_tickers_in_test)} emiten)",
                value=False,
            )
        with c_f2:
            ticker_options = uma_tickers_in_test if (filter_only_uma and uma_tickers_in_test) else all_test_tickers
            selected_ticker = st.selectbox("Pilih Kode Saham (Ticker)", ticker_options, index=0)

        tk_ohlcv = ohlcv_df[ohlcv_df["ticker"] == selected_ticker].sort_values("date")
        tk_preds = sub_h[sub_h["ticker"] == selected_ticker].sort_values("date")
        tk_umas = uma_df[uma_df["ticker"] == selected_ticker]["uma_date"].tolist()

        fig_stock = make_subplots(
            rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.42, 0.23, 0.35],
            subplot_titles=(
                f"{selected_ticker} — Harga Penutupan & Tanggal Pengumuman UMA",
                "Volume Perdagangan Harian",
                f"Evolusi Skor Risiko Ke-4 Model ({selected_horizon})",
            ),
        )
        fig_stock.add_trace(go.Scatter(x=tk_ohlcv["date"], y=tk_ohlcv["close"], mode="lines", name="Close", line=dict(color="#18181B", width=2.2)), row=1, col=1)
        fig_stock.add_trace(go.Bar(x=tk_ohlcv["date"], y=tk_ohlcv["volume"], name="Volume", marker_color="rgba(113, 113, 122, 0.45)"), row=2, col=1)

        for col_m, label_m, color_m, dash_m in [
            ("prob_samba", "SAMBA", "#F95A2C", "solid"),
            ("prob_tabpfn", "TabPFN v2", "#18181B", "dash"),
            ("prob_rf", "Random Forest", "#10B981", "dashdot"),
            ("prob_rule", "Threshold Rule", "#A1A1AA", "dot"),
        ]:
            fig_stock.add_trace(
                go.Scatter(x=tk_preds["date"], y=tk_preds[col_m], mode="lines+markers", name=label_m, line=dict(color=color_m, width=2, dash=dash_m), marker=dict(size=4)),
                row=3, col=1,
            )

        for u_dt in tk_umas:
            for r_idx in [1, 2, 3]:
                fig_stock.add_vline(x=u_dt, line_width=1.8, line_dash="dash", line_color="#F95A2C", row=r_idx, col=1)
            fig_stock.add_annotation(x=u_dt, y=1.0, yref="paper", text=f"🚨 UMA ({u_dt.strftime('%d %b')})", showarrow=False, font=dict(color="#F95A2C", size=11))

        fig_stock.update_layout(
            height=560, margin=dict(l=10, r=10, t=35, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
            hovermode="x unified", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_stock, use_container_width=True)

# ==============================================================================
# HALAMAN 4: LEAD-TIME & ABRUPT VS GRADUAL PATTERNS (TABLE 1, 3, 4)
# ==============================================================================
elif selected_page == "Lead-Time & Patterns":
    col_lt1, col_lt2 = st.columns(2, gap="medium")
    with col_lt1:
        with st.container(border=True):
            st.subheader("Kurva Sensitivitas Lift (k = 1, 3, 5)")
            fig_lift = px.line(
                parsed_t1, x="Horizon", y="Lift_Mean", color="Model", markers=True,
                color_discrete_map={"SAMBA": "#F95A2C", "TabPFN v2": "#18181B", "Random Forest": "#10B981", "Threshold Rule": "#A1A1AA"},
            )
            fig_lift.add_hline(y=1.0, line_dash="dot", line_color="gray")
            fig_lift.update_traces(line=dict(width=3), marker=dict(size=9))
            fig_lift.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_lift, use_container_width=True)

    with col_lt2:
        with st.container(border=True):
            st.subheader("Abrupt Spike vs. Gradual Accumulation")
            t3_melt = t3_df.melt(
                id_vars=["Horizon", "Model", "N_Abrupt", "N_Gradual"],
                value_vars=["Recall_Abrupt", "Recall_Gradual"],
                var_name="Pola", value_name="Recall",
            )
            t3_melt["Pola"] = t3_melt["Pola"].replace({"Recall_Abrupt": "Abrupt Spike", "Recall_Gradual": "Gradual Build-up"})
            fig_pat = px.bar(
                t3_melt, x="Model", y="Recall", color="Pola", barmode="group", facet_col="Horizon",
                color_discrete_map={"Gradual Build-up": "#F95A2C", "Abrupt Spike": "#18181B"},
            )
            fig_pat.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_pat, use_container_width=True)

    with st.container(border=True):
        st.markdown("**Table 1: Main Benchmark Results (95% Stock-Level Block Bootstrap CI)**")
        st.dataframe(t1_df, use_container_width=True, hide_index=True)
        st.markdown("**Table 4: Paired Bootstrap Lift Decay**")
        st.dataframe(t4_df, use_container_width=True, hide_index=True)

# ==============================================================================
# HALAMAN 5: SMOTE LEAKAGE AUDIT & UMA LOG (TABLE 2)
# ==============================================================================
elif selected_page == "SMOTE & UMA Log":
    with st.container(border=True):
        st.subheader("🧪 Audit Bias Evaluasi: Random-Split + SMOTE vs. Chronological Split")
        row_smote = t2_df.iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy (Random + SMOTE)", f"{row_smote['Acc_Random_SMOTE']:.2%}")
        m2.metric("Accuracy (Chronological)", f"{row_smote['Acc_Chrono']:.2%}")
        m3.metric("AP (Random + SMOTE)", f"{row_smote['AP_Random_SMOTE']:.4f}")
        m4.metric("AP (Chronological)", f"{row_smote['AP_Chrono']:.4f}", f"-{row_smote['Delta_AP']:.4f} (Anjlok >12×)", delta_color="inverse")
        st.dataframe(t2_df, use_container_width=True, hide_index=True)

    with st.container(border=True):
        st.subheader(f"📋 Arsip Pengumuman UMA BEI ({len(uma_df)} Event)")
        search_tk = st.text_input("Cari Kode Saham (contoh: ACST, DEWI, FILM):").strip().upper()
        uma_view = uma_df.copy()
        uma_view["uma_date"] = uma_view["uma_date"].dt.strftime("%Y-%m-%d")
        if search_tk:
            uma_view = uma_view[uma_view["ticker"].str.contains(search_tk)]
        st.dataframe(uma_view, use_container_width=True, hide_index=True)
