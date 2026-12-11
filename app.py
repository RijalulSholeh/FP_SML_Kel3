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
    page_title="IDX UMA Surveillance — Early-Warning Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "TABPFN_TOKEN" in st.secrets:
    os.environ["TABPFN_TOKEN"] = st.secrets["TABPFN_TOKEN"]

# ==============================================================================
# CUSTOM CSS: BENTO GRID, CORAL ORANGE (#F95A2C) & CHARCOAL (#18181B) THEME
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
    padding-top: 1.4rem !important;
    padding-bottom: 2rem !important;
    max-width: 1420px;
}

.top-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 800;
    font-size: 1.25rem;
    color: #18181B;
}
.brand-badge {
    width: 36px;
    height: 36px;
    border-radius: 50%;
    background: linear-gradient(135deg, #FF6B3D 0%, #F95A2C 100%);
    color: white;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 1rem;
    box-shadow: 0 4px 10px rgba(249, 90, 44, 0.28);
}

div[data-testid="stRadio"] > div {
    background-color: #FFFFFF;
    padding: 5px 8px;
    border-radius: 999px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.03);
    display: inline-flex;
    gap: 4px;
    border: 1px solid #ECEEF2;
}
div[data-testid="stRadio"] > div > label {
    background-color: transparent !important;
    padding: 6px 16px !important;
    border-radius: 999px !important;
    margin: 0 !important;
    cursor: pointer;
    transition: all 0.2s ease;
}
div[data-testid="stRadio"] > div > label[data-checked="true"],
div[data-testid="stRadio"] > div > label:has(input:checked) {
    background-color: #18181B !important;
    color: #FFFFFF !important;
}
div[data-testid="stRadio"] > div > label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}
div[data-testid="stRadio"] > div > label > div:first-child {
    display: none !important;
}

.bento-card {
    background-color: #FFFFFF;
    border-radius: 22px;
    padding: 20px 22px;
    box-shadow: 0 4px 20px rgba(15, 23, 42, 0.035);
    border: 1px solid #EFEFEF;
    margin-bottom: 16px;
}

.card-label {
    font-size: 0.85rem;
    font-weight: 600;
    color: #71717A;
    margin-bottom: 4px;
}

.big-metric {
    font-size: 2.15rem;
    font-weight: 800;
    color: #18181B;
    letter-spacing: -0.03em;
    line-height: 1.15;
}

.trend-pill-up {
    display: inline-block;
    background-color: #ECFDF5;
    color: #10B981;
    font-weight: 700;
    font-size: 0.75rem;
    padding: 2px 8px;
    border-radius: 999px;
}

.trend-pill-warn {
    display: inline-block;
    background-color: #FFF7ED;
    color: #F95A2C;
    font-weight: 700;
    font-size: 0.75rem;
    padding: 2px 8px;
    border-radius: 999px;
}

.mini-wallet-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-top: 14px;
}
.mini-wallet {
    background-color: #FAFAFA;
    border: 1px solid #EFEFEF;
    border-radius: 14px;
    padding: 12px;
}
.mini-wallet-title {
    font-size: 0.78rem;
    font-weight: 700;
    color: #18181B;
}
.mini-wallet-val {
    font-size: 1.05rem;
    font-weight: 800;
    color: #18181B;
    margin: 4px 0;
}
.status-active {
    font-size: 0.72rem;
    font-weight: 700;
    color: #10B981;
}
.status-baseline {
    font-size: 0.72rem;
    font-weight: 700;
    color: #71717A;
}

.grid-2x2 {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 12px;
}
.kpi-box-coral {
    background: linear-gradient(135deg, #FF7143 0%, #F95A2C 100%);
    color: #FFFFFF;
    border-radius: 18px;
    padding: 16px 18px;
    box-shadow: 0 8px 20px rgba(249, 90, 44, 0.24);
}
.kpi-box-coral .kpi-title {
    font-size: 0.82rem;
    font-weight: 600;
    color: rgba(255,255,255,0.9);
}
.kpi-box-coral .kpi-num {
    font-size: 1.7rem;
    font-weight: 800;
    margin: 6px 0 4px 0;
    color: #FFFFFF;
}
.kpi-box-coral .kpi-sub {
    font-size: 0.75rem;
    color: rgba(255,255,255,0.92);
}

.kpi-box-light {
    background-color: #F8F9FA;
    border: 1px solid #EFEFEF;
    border-radius: 18px;
    padding: 16px 18px;
}
.kpi-box-light .kpi-title {
    font-size: 0.82rem;
    font-weight: 600;
    color: #52525B;
}
.kpi-box-light .kpi-num {
    font-size: 1.7rem;
    font-weight: 800;
    margin: 6px 0 4px 0;
    color: #18181B;
}
.kpi-box-light .kpi-sub {
    font-size: 0.75rem;
    color: #71717A;
}

.progress-track {
    width: 100%;
    height: 12px;
    background-color: #F1F2F4;
    border-radius: 999px;
    overflow: hidden;
    margin: 12px 0 8px 0;
}
.progress-fill {
    height: 100%;
    background: linear-gradient(90deg, #FF784E 0%, #F95A2C 100%);
    border-radius: 999px;
}

.arch-card-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-top: 10px;
}
.arch-card-dark {
    background: linear-gradient(135deg, #27272A 0%, #121214 100%);
    color: white;
    border-radius: 18px;
    padding: 16px;
    position: relative;
}
.arch-card-coral {
    background: linear-gradient(135deg, #FF7448 0%, #F95A2C 100%);
    color: white;
    border-radius: 18px;
    padding: 16px;
    position: relative;
}
.pill-badge-white {
    display: inline-block;
    background: rgba(255,255,255,0.2);
    color: white;
    font-size: 0.7rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    margin-bottom: 14px;
}

div.stButton > button {
    border-radius: 999px !important;
    font-weight: 600 !important;
    padding: 0.45rem 1.2rem !important;
    border: 1px solid #E4E4E7 !important;
    transition: all 0.2s ease !important;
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
# LOAD DATA DARI outputs/ & MODEL DARI outputs/saved_models/
# ==============================================================================
def resolve_dir(candidates):
    for d in candidates:
        if os.path.exists(d):
            return d
    return "."


@st.cache_data
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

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
    model_dir = resolve_dir(["outputs/saved_models", "saved_models", "."])
    models = {}
    for k in [1, 3, 5]:
        bundle = {}
        rule_path = os.path.join(model_dir, f"rule_k{k}.joblib")
        rf_path = os.path.join(model_dir, f"rf_k{k}.joblib")
        tabpfn_path = os.path.join(model_dir, f"tabpfn_ctx_k{k}.joblib")
        samba_path = os.path.join(model_dir, f"samba_k{k}.pt")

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

    # 1. Threshold Rule
    if "rule" in m_bundle:
        tau_r = m_bundle["rule"]["tau_r"]
        tau_vr = m_bundle["rule"]["tau_vr"]
        out["prob_rule"] = np.maximum(
            meta_df["r_t"].values / (tau_r + 1e-8),
            meta_df["VR_t"].values / (tau_vr + 1e-8),
        )
    else:
        out["prob_rule"] = np.nan

    # 2. Random Forest
    if "rf" in m_bundle:
        out["prob_rf"] = m_bundle["rf"].predict_proba(X_flat)[:, 1]
    else:
        out["prob_rf"] = np.nan

    # 3. TabPFN v2
    if HAS_TABPFN and "X_ctx" in m_bundle:
        tabpfn = TabPFNClassifier(device="cpu")
        tabpfn.fit(m_bundle["X_ctx"], m_bundle["y_ctx"])
        out["prob_tabpfn"] = np.nan_to_num(tabpfn.predict_proba(X_flat)[:, 1], nan=0.0)
    else:
        out["prob_tabpfn"] = np.nan

    # 4. SAMBA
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
    st.error(f"Gagal memuat file CSV dari folder `outputs/`. Detail: {e}")
    st.stop()

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Overview"

# ==============================================================================
# TOP NAVIGATION BAR
# ==============================================================================
nav_c1, nav_c2, nav_c3 = st.columns([1.3, 3.0, 1.7])

with nav_c1:
    st.markdown(
        '<div class="top-brand"><span class="brand-badge">U</span>IDX Watch</div>',
        unsafe_allow_html=True,
    )

with nav_c2:
    pages = ["Overview", "Live Detector", "Ticker Inspector", "Lead-Time & Patterns", "SMOTE & UMA Log"]
    selected_page = st.radio(
        "Navigasi",
        options=pages,
        index=pages.index(st.session_state["active_page"]),
        horizontal=True,
        label_visibility="collapsed",
    )
    st.session_state["active_page"] = selected_page

with nav_c3:
    ctrl_1, ctrl_2 = st.columns([1, 1.35])
    with ctrl_1:
        selected_horizon = st.selectbox("Horizon", ["k=1", "k=3", "k=5"], index=1, label_visibility="collapsed")
    with ctrl_2:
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
# GREETING & SUBTITLE + SLIDER ALERT BUDGET
# ==============================================================================
hdr_left, hdr_right = st.columns([3.2, 1.3])
with hdr_left:
    st.markdown(
        f"""
        <div style="margin: 6px 0 14px 0;">
            <div style="font-size: 1.95rem; font-weight: 800; color: #18181B; letter-spacing: -0.02em;">
                IDX Market Surveillance, {selected_horizon}
            </div>
            <div style="font-size: 0.9rem; color: #71717A;">
                Monitor anomali pra-UMA BEI, evaluasi performa <b>SAMBA & TabPFN v2</b>, dan lacak sinyal emiten berisiko tinggi.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hdr_right:
    alert_pct = st.slider(
        "Alert Investigation Budget (Top-%)",
        min_value=1.0,
        max_value=10.0,
        value=2.0,
        step=0.5,
        format="Top %.1f%%",
    )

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
ap_active = t1_h.loc[selected_model_short, "AP_Mean"] if selected_model_short in t1_h.index else 0.0
lift_active_t1 = t1_h.loc[selected_model_short, "Lift_Mean"] if selected_model_short in t1_h.index else lift_sim

# ==============================================================================
# HALAMAN 1: OVERVIEW (BENTO GRID)
# ==============================================================================
if selected_page == "Overview":
    row1_c1, row1_c2, row1_c3 = st.columns([1.15, 1.1, 1.15])

    with row1_c1:
        st.markdown(
            f"""
            <div class="bento-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span class="card-label">Operational Lift ({selected_model_short})</span>
                    <span class="trend-pill-warn">🇮🇩 IDX · {selected_horizon}</span>
                </div>
                <div class="big-metric" style="margin-top:6px;">{lift_active_t1:.2f}× <span style="font-size:0.95rem; font-weight:600; color:#71717A;">vs random</span></div>
                <div style="margin-top:6px; margin-bottom:14px;">
                    <span class="trend-pill-up">↑ AP {ap_active:.4f}</span>
                    <span style="font-size:0.78rem; color:#71717A; margin-left:6px;">Prevalensi {n_pos/n_obs:.2%}</span>
                </div>
            """,
            unsafe_allow_html=True,
        )
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            if st.button("🚀 Live Scan CSV", type="primary", use_container_width=True):
                st.session_state["active_page"] = "Live Detector"
                st.rerun()
        with b_col2:
            if st.button("🔍 Inspect Saham", use_container_width=True):
                st.session_state["active_page"] = "Ticker Inspector"
                st.rerun()

        st.markdown(
            f"""
                <div style="margin-top:16px; font-size:0.8rem; font-weight:700; color:#18181B;">
                    Benchmark Models <span style="color:#A1A1AA; font-weight:500;">| Lift at {selected_horizon}</span>
                </div>
                <div class="mini-wallet-grid">
                    <div class="mini-wallet">
                        <div class="mini-wallet-title">🔴 SAMBA</div>
                        <div class="mini-wallet-val">{lift_samba:.2f}×</div>
                        <div class="status-active">Active · SSM</div>
                    </div>
                    <div class="mini-wallet">
                        <div class="mini-wallet-title">⚫ TabPFN v2</div>
                        <div class="mini-wallet-val">{lift_tabpfn:.2f}×</div>
                        <div class="status-active">Active · Prior</div>
                    </div>
                    <div class="mini-wallet">
                        <div class="mini-wallet-title">⚪ RandForest</div>
                        <div class="mini-wallet-val">{lift_rf:.2f}×</div>
                        <div class="status-baseline">Baseline</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with row1_c2:
        best_model_h = t1_h["Lift_Mean"].idxmax()
        best_lift_h = t1_h["Lift_Mean"].max()
        st.markdown(
            f"""
            <div class="bento-card">
                <div class="grid-2x2">
                    <div class="kpi-box-coral">
                        <div class="kpi-title">Top Lift ({selected_horizon})</div>
                        <div class="kpi-num">{best_lift_h:.2f}×</div>
                        <div class="kpi-sub">🏆 {best_model_h}</div>
                    </div>
                    <div class="kpi-box-light">
                        <div class="kpi-title">Alert Cutoff</div>
                        <div class="kpi-num">{threshold_val:.3f}</div>
                        <div class="kpi-sub">Top-{alert_pct:.1f}% Kuantil</div>
                    </div>
                    <div class="kpi-box-light">
                        <div class="kpi-title">True Positives</div>
                        <div class="kpi-num">{tp} / {n_pos}</div>
                        <div class="kpi-sub"><span class="trend-pill-up">Recall {rec_sim:.1%}</span></div>
                    </div>
                    <div class="kpi-box-light">
                        <div class="kpi-title">Observasi Test</div>
                        <div class="kpi-num">{n_obs:,}</div>
                        <div class="kpi-sub">{sub_h['ticker'].nunique()} Emiten BEI</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with row1_c3:
        st.markdown(
            """
            <div class="bento-card" style="padding-bottom: 8px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <div style="font-size:1.05rem; font-weight:800; color:#18181B;">Lead-Time Lift Comparison</div>
                        <div style="font-size:0.78rem; color:#71717A;">Perbandingan SAMBA (Coral) vs TabPFN v2 (Charcoal)</div>
                    </div>
                </div>
            """,
            unsafe_allow_html=True,
        )
        comp_df = parsed_t1[parsed_t1["Model"].isin(["SAMBA", "TabPFN v2"])].copy()
        fig_bento = go.Figure()
        for m_name, color_hex in [("TabPFN v2", "#18181B"), ("SAMBA", "#F95A2C")]:
            sub_m = comp_df[comp_df["Model"] == m_name].sort_values("Horizon")
            fig_bento.add_trace(
                go.Bar(
                    x=sub_m["Horizon"],
                    y=sub_m["Lift_Mean"],
                    name=m_name,
                    marker_color=color_hex,
                    marker_line_width=0,
                    width=0.32,
                )
            )
        fig_bento.update_layout(
            barmode="stack",
            height=225,
            margin=dict(l=10, r=10, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
            xaxis=dict(showgrid=False, tickfont=dict(weight="bold", color="#52525B")),
            yaxis=dict(showgrid=True, gridcolor="#F1F2F4", tickfont=dict(color="#71717A")),
        )
        st.plotly_chart(fig_bento, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    row2_left, row2_right = st.columns([1.15, 2.25])

    with row2_left:
        st.markdown(
            f"""
            <div class="bento-card">
                <div style="font-size:1rem; font-weight:800; color:#18181B;">Surveillance Investigation Limit</div>
                <div class="progress-track">
                    <div class="progress-fill" style="width: {min(100, alert_pct * 10)}%;"></div>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:0.8rem;">
                    <span><b>{n_alerts:,} signals</b> flagged</span>
                    <span style="color:#71717A;">out of {n_obs:,} stock-days</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="bento-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:1rem; font-weight:800; color:#18181B;">🧠 Active Architectures</span>
                    <span style="font-size:0.75rem; color:#71717A; font-weight:600;">4 Models Ready</span>
                </div>
                <div class="arch-card-grid">
                    <div class="arch-card-dark">
                        <span class="pill-badge-white">Sequence · SSM</span>
                        <div style="font-size:1.05rem; font-weight:800;">SAMBA</div>
                        <div style="font-size:0.75rem; color:#A1A1AA; margin-top:4px;">Bi-Mamba + Adaptive GCN</div>
                        <div style="font-size:0.78rem; font-weight:700; color:#10B981; margin-top:12px;">Best at Gradual Build-Up</div>
                    </div>
                    <div class="arch-card-coral">
                        <span class="pill-badge-white">Foundation · ICL</span>
                        <div style="font-size:1.05rem; font-weight:800;">TabPFN v2</div>
                        <div style="font-size:0.75rem; color:rgba(255,255,255,0.85); margin-top:4px;">In-Context Prior Transformer</div>
                        <div style="font-size:0.78rem; font-weight:700; color:#FFFFFF; margin-top:12px;">17.09× Lift at k=1</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with row2_right:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        tbl_hdr1, tbl_hdr2, tbl_hdr3 = st.columns([1.8, 1.3, 1.0])
        with tbl_hdr1:
            st.markdown(
                f'<div style="font-size:1.08rem; font-weight:800; color:#18181B; padding-top:4px;">Recent High-Risk Signals ({selected_model_short})</div>',
                unsafe_allow_html=True,
            )
        with tbl_hdr2:
            search_sig = st.text_input("Search", placeholder="🔍 Cari ticker (mis. DEWI)...", label_visibility="collapsed").strip().upper()
        with tbl_hdr3:
            only_uma_sig = st.selectbox("Filter", ["Semua Sinyal", "Actual UMA Only"], label_visibility="collapsed")

        sig_df = sub_h.sort_values(selected_model_col, ascending=False).copy()
        if search_sig:
            sig_df = sig_df[sig_df["ticker"].str.contains(search_sig)]
        if only_uma_sig == "Actual UMA Only":
            sig_df = sig_df[sig_df["actual_uma"] == 1]

        top_view = sig_df.head(8)[["ticker", "date", "r_t", "VR_t", selected_model_col, "actual_uma"]].copy()
        top_view["date"] = top_view["date"].dt.strftime("%d %b, %Y")
        top_view["r_t"] = top_view["r_t"].map(lambda x: f"{x*100:+.2f}%")
        top_view["VR_t"] = top_view["VR_t"].map(lambda x: f"{x:.2f}×")
        top_view[selected_model_col] = top_view[selected_model_col].map(lambda x: f"{x:.4f}")
        top_view["actual_uma"] = top_view["actual_uma"].map(lambda x: "🚨 UMA Confirmed" if x == 1 else "🟡 Flagged")
        top_view.columns = ["Emiten", "Tanggal", "Return 1D", "Vol Ratio", f"Skor {selected_model_short}", "Status"]
        st.dataframe(top_view, use_container_width=True, hide_index=True, height=305)
        st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# HALAMAN 2: LIVE UMA DETECTOR (UPLOAD CSV PENGGUNA)
# ==============================================================================
elif selected_page == "Live Detector":
    st.markdown('<div class="bento-card">', unsafe_allow_html=True)
    st.subheader(f"🚀 Live UMA Early-Warning Scanner ({selected_horizon})")
    st.markdown(
        "Unggah data OHLCV harian saham BEI (CSV) untuk memindai skor risiko pra-UMA menggunakan "
        "model terlatih di `outputs/saved_models/`."
    )

    col_up, col_tpl = st.columns([2.3, 1])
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
        st.warning("Folder `outputs/saved_models/` belum berisi file model terlatih.")
    elif uploaded_file is not None:
        try:
            user_df = pd.read_csv(uploaded_file)
            with st.spinner("Mengekstrak 10 fitur teknikal & menjalankan inferensi model..."):
                X_seq_u, X_flat_u, meta_u = extract_features_for_inference(user_df)
                res_u = run_live_prediction(X_seq_u, X_flat_u, meta_u, trained_models, horizon_k=horizon_k_int)

            # Fallback otomatis jika model yang dipilih di dropdown tidak ada di saved_models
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
    st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# HALAMAN 3: TICKER INSPECTOR (CASE STUDY PER SAHAM)
# ==============================================================================
elif selected_page == "Ticker Inspector":
    st.markdown('<div class="bento-card">', unsafe_allow_html=True)
    uma_tickers_in_test = sorted(sub_h.loc[sub_h["actual_uma"] == 1, "ticker"].unique())
    all_test_tickers = sorted(sub_h["ticker"].unique())

    c_f1, c_f2 = st.columns([1.5, 2])
    with c_f1:
        filter_only_uma = st.checkbox(
            f"Hanya emiten dengan pengumuman UMA pada {selected_horizon} ({len(uma_tickers_in_test)} emiten)",
            value=bool(uma_tickers_in_test),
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
        height=580, margin=dict(l=10, r=10, t=35, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
        hovermode="x unified", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_stock, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# HALAMAN 4: LEAD-TIME & ABRUPT VS GRADUAL PATTERNS (TABLE 1, 3, 4)
# ==============================================================================
elif selected_page == "Lead-Time & Patterns":
    col_lt1, col_lt2 = st.columns(2)
    with col_lt1:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
        st.subheader("Kurva Sensitivitas Lift (k = 1, 3, 5)")
        fig_lift = px.line(
            parsed_t1, x="Horizon", y="Lift_Mean", color="Model", markers=True,
            color_discrete_map={"SAMBA": "#F95A2C", "TabPFN v2": "#18181B", "Random Forest": "#10B981", "Threshold Rule": "#A1A1AA"},
        )
        fig_lift.add_hline(y=1.0, line_dash="dot", line_color="gray")
        fig_lift.update_traces(line=dict(width=3), marker=dict(size=9))
        fig_lift.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_lift, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_lt2:
        st.markdown('<div class="bento-card">', unsafe_allow_html=True)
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
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="bento-card">', unsafe_allow_html=True)
    st.markdown("**Table 1: Main Benchmark Results (95% Stock-Level Block Bootstrap CI)**")
    st.dataframe(t1_df, use_container_width=True, hide_index=True)
    st.markdown("**Table 4: Paired Bootstrap Lift Decay**")
    st.dataframe(t4_df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# HALAMAN 5: SMOTE LEAKAGE AUDIT & UMA LOG (TABLE 2)
# ==============================================================================
elif selected_page == "SMOTE & UMA Log":
    st.markdown('<div class="bento-card">', unsafe_allow_html=True)
    st.subheader("🧪 Audit Bias Evaluasi: Random-Split + SMOTE vs. Chronological Split")
    row_smote = t2_df.iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy (Random + SMOTE)", f"{row_smote['Acc_Random_SMOTE']:.2%}")
    m2.metric("Accuracy (Chronological)", f"{row_smote['Acc_Chrono']:.2%}")
    m3.metric("AP (Random + SMOTE)", f"{row_smote['AP_Random_SMOTE']:.4f}")
    m4.metric("AP (Chronological)", f"{row_smote['AP_Chrono']:.4f}", f"-{row_smote['Delta_AP']:.4f} (Anjlok >12×)", delta_color="inverse")
    st.dataframe(t2_df, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="bento-card">', unsafe_allow_html=True)
    st.subheader(f"📋 Arsip Pengumuman UMA BEI ({len(uma_df)} Event)")
    search_tk = st.text_input("Cari Kode Saham (contoh: ACST, DEWI, FILM):").strip().upper()
    uma_view = uma_df.copy()
    uma_view["uma_date"] = uma_view["uma_date"].dt.strftime("%Y-%m-%d")
    if search_tk:
        uma_view = uma_view[uma_view["ticker"].str.contains(search_tk)]
    st.dataframe(uma_view, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)
