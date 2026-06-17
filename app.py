# ============================================================
# Airline Passenger Satisfaction – Main App Entry (Home Page)
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Airline Passenger Satisfaction",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Light Theme CSS ───────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Page background — clean off-white */
.stApp {
    background-color: #F7F9FC;
}

/* Main content area */
[data-testid="stAppViewContainer"] > .main {
    background-color: #F7F9FC;
}

/* Sidebar — white with left border accent */
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}
[data-testid="stSidebar"] * {
    color: #2D3748 !important;
}
[data-testid="stSidebar"] a {
    color: #3B82F6 !important;
}

/* Hero section */
.hero-container {
    background: linear-gradient(135deg, #2563EB, #3B82F6, #60A5FA);
    border-radius: 20px;
    padding: 3rem 2.5rem;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 8px 32px rgba(59,130,246,0.25);
}
.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -1px;
    margin-bottom: 0.5rem;
}
.hero-subtitle {
    font-size: 1.05rem;
    color: rgba(255,255,255,0.88);
    font-style: italic;
    max-width: 680px;
    margin: 0 auto;
}

/* KPI Metric cards */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.4rem 1rem;
    text-align: center;
    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 6px 20px rgba(59,130,246,0.15);
}
.metric-label {
    font-size: 0.72rem;
    color: #718096;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 0.4rem;
}
.metric-value {
    font-size: 1.9rem;
    font-weight: 700;
    color: #2563EB;
}

/* Section headers */
.section-header {
    font-size: 1.2rem;
    font-weight: 700;
    color: #1E3A5F;
    border-left: 4px solid #3B82F6;
    padding-left: 12px;
    margin: 1.8rem 0 0.9rem;
}

/* Info/result boxes */
.conclusion-box {
    background: #F0FDF4;
    border-left: 5px solid #22C55E;
    padding: 1rem 1.2rem;
    border-radius: 8px;
    color: #166534;
    margin: 1rem 0;
}
.hypothesis-box {
    background: #EFF6FF;
    border-left: 5px solid #3B82F6;
    padding: 1rem 1.2rem;
    border-radius: 8px;
    color: #1E40AF;
    margin: 1rem 0;
}
.warning-box {
    background: #FFFBEB;
    border-left: 5px solid #F59E0B;
    padding: 1rem 1.2rem;
    border-radius: 8px;
    color: #92400E;
    margin: 1rem 0;
}

/* Nav cards */
.nav-card {
    background: #FFFFFF;
    border: 1.5px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    transition: all 0.25s;
    box-shadow: 0 2px 10px rgba(0,0,0,0.05);
}
.nav-card:hover {
    border-color: #3B82F6;
    box-shadow: 0 6px 20px rgba(59,130,246,0.18);
    transform: translateY(-3px);
}
.nav-card-icon  { font-size: 2.5rem; }
.nav-card-title { font-size: 1.05rem; font-weight: 700; color: #1E3A5F; margin-top: 0.5rem; }
.nav-card-desc  { font-size: 0.83rem; color: #718096; margin-top: 0.3rem; }

/* Sidebar label */
.sidebar-nav-label {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: #A0AEC0 !important;
    padding: 0.5rem 0 0.2rem;
}

/* DataFrames */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Data loaders ──────────────────────────────────────────────
@st.cache_data
def load_data():
    train = pd.read_csv("train.csv")
    test  = pd.read_csv("test.csv")
    df    = pd.concat([train, test], ignore_index=True).dropna()
    df['satisfaction_binary'] = (df['satisfaction'] == 'satisfied').astype(int)
    df['loyalty_binary']      = (df['Customer Type'] == 'Loyal Customer').astype(int)
    service_vars = [
        'Inflight wifi service', 'Ease of Online booking',
        'Online boarding', 'On-board service',
        'Inflight service', 'Baggage handling',
        'Checkin service', 'Cleanliness'
    ]
    df['composite_service'] = df[service_vars].mean(axis=1)
    return df, service_vars


@st.cache_data
def train_models(_df, service_vars):
    le = LabelEncoder()
    df = _df.copy()
    df['Class_enc']  = le.fit_transform(df['Class'])
    df['Travel_enc'] = le.fit_transform(df['Type of Travel'])
    df['Gender_enc'] = le.fit_transform(df['Gender'])

    feature_cols = service_vars + ['Age', 'Flight Distance',
                                   'Class_enc', 'Travel_enc', 'Gender_enc']
    X = df[feature_cols]
    y = df['satisfaction_binary']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    log_model  = LogisticRegression(max_iter=1000, random_state=42)
    tree_model = DecisionTreeClassifier(max_depth=10, random_state=42)
    log_model.fit(X_train, y_train)
    tree_model.fit(X_train, y_train)

    log_pred       = log_model.predict(X_test)
    log_pred_proba = log_model.predict_proba(X_test)[:, 1]
    tree_pred      = tree_model.predict(X_test)

    return {
        'log_model':      log_model,
        'tree_model':     tree_model,
        'log_pred':       log_pred,
        'log_pred_proba': log_pred_proba,
        'tree_pred':      tree_pred,
        'y_test':         y_test,
        'X_test':         X_test,
        'feature_cols':   feature_cols,
        'log_acc':        accuracy_score(y_test, log_pred),
        'tree_acc':       accuracy_score(y_test, tree_pred),
        'log_auc':        roc_auc_score(y_test, log_pred_proba),
    }


# ── Load data ─────────────────────────────────────────────────
try:
    df, service_vars = load_data()
except FileNotFoundError:
    st.error("❌ `train.csv` and `test.csv` not found! Upload them alongside this app.")
    st.stop()

results = train_models(df, service_vars)
st.session_state['df']           = df
st.session_state['service_vars'] = service_vars
st.session_state['results']      = results

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div style="font-size:1.3rem;font-weight:800;color:#2563EB;">✈️ APS Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:0.76rem;color:#718096;margin-bottom:1.2rem;">Airline Passenger Satisfaction</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-nav-label">Navigation</div>', unsafe_allow_html=True)
    st.page_link("app.py",                        label="🏠  Home / Overview")
    st.page_link("pages/1_Descriptive.py",         label="📊  Descriptive Analysis")
    st.page_link("pages/2_Inferential.py",         label="🔬  Inferential Analysis")
    st.page_link("pages/3_Predictive.py",          label="🎯  Predictive Analysis")
    st.markdown("---")
    st.markdown('<div style="font-size:0.73rem;color:#A0AEC0;">IT3011 — Statistical Modelling<br>Group Assignment</div>', unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────
st.markdown("""
<div class="hero-container">
    <div class="hero-title">✈️ Airline Passenger Satisfaction</div>
    <div class="hero-subtitle">"Customers who feel listened to report stronger relationships with service providers."</div>
</div>
""", unsafe_allow_html=True)

# ── KPI Row ───────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
kpis = [
    ("✈️ Total Passengers",  f"{len(df):,}"),
    ("😊 Satisfied",         f"{df['satisfaction_binary'].mean()*100:.1f}%"),
    ("💎 Loyal Customers",   f"{df['loyalty_binary'].mean()*100:.1f}%"),
    ("🏆 Best Model Acc.",   f"{results['tree_acc']*100:.2f}%"),
    ("📈 AUC Score",         f"{results['log_auc']:.4f}"),
]
for col, (label, value) in zip([c1,c2,c3,c4,c5], kpis):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── About ─────────────────────────────────────────────────────
st.markdown('<div class="section-header">📋 Project Overview</div>', unsafe_allow_html=True)
col_a, col_b = st.columns([1.1, 0.9])

with col_a:
    st.markdown("""
    <div style="color:#4A5568;line-height:1.9;font-size:0.95rem;">
    <b style="color:#1E3A5F;">Dataset:</b> Airline Passenger Satisfaction (Kaggle) — <b>129,880+ observations</b><br><br>
    <b style="color:#1E3A5F;">Analytical Statement:</b><br>
    <i>"Customers who feel listened to report stronger relationships with service providers."</i><br><br>
    <b style="color:#1E3A5F;">Operationalization:</b>
    <ul>
        <li><i>Feeling listened to</i> → 8 service interaction ratings (Likert scale 1–5)</li>
        <li><i>Relationship strength</i> → Binary satisfaction &amp; loyalty status</li>
    </ul>
    <b style="color:#1E3A5F;">Analytics Pipeline:</b>
    <ul>
        <li>✅ <b>Descriptive Analytics</b> — distributions, means, boxplots, summary stats</li>
        <li>✅ <b>Inferential Analytics</b> — T-test, ANOVA, Pearson, Chi-Square</li>
        <li>✅ <b>Predictive Analytics</b> — Logistic Regression, Decision Tree</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

with col_b:
    st.markdown('<div class="section-header">📊 Key Results Summary</div>', unsafe_allow_html=True)
    summary = pd.DataFrame({
        'Metric': [
            'Pearson r (composite vs satisfaction)',
            'ANOVA p-value',
            'All T-test p-values',
            'Logistic Regression Accuracy',
            'Decision Tree Accuracy',
            'AUC Score (Logistic)',
            'Sensitivity (Decision Tree)',
            'Specificity (Decision Tree)',
            "Cohen's Kappa",
        ],
        'Value': [
            '0.7821', '< 2.2e-16', '< 0.001',
            f"{results['log_acc']*100:.2f}%",
            f"{results['tree_acc']*100:.2f}%",
            f"{results['log_auc']:.4f}",
            f"{confusion_matrix(results['y_test'], results['tree_pred'])[1,1] / results['y_test'].sum() * 100:.2f}%",
            f"{confusion_matrix(results['y_test'], results['tree_pred'])[0,0] / (results['y_test'] == 0).sum() * 100:.2f}%",
            '0.7679',
        ]
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)

# ── Nav Cards ─────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-header">🔗 Navigate to Analysis Pages</div>', unsafe_allow_html=True)

nc1, nc2, nc3 = st.columns(3)
with nc1:
    st.markdown("""
    <div class="nav-card">
        <div class="nav-card-icon">📊</div>
        <div class="nav-card-title">Descriptive Analysis</div>
        <div class="nav-card-desc">Distributions, mean ratings,<br>boxplots &amp; summary statistics</div>
    </div>
    """, unsafe_allow_html=True)
with nc2:
    st.markdown("""
    <div class="nav-card">
        <div class="nav-card-icon">🔬</div>
        <div class="nav-card-title">Inferential Analysis</div>
        <div class="nav-card-desc">Pearson, T-tests, ANOVA,<br>Chi-Square &amp; correlation heatmap</div>
    </div>
    """, unsafe_allow_html=True)
with nc3:
    st.markdown("""
    <div class="nav-card">
        <div class="nav-card-icon">🎯</div>
        <div class="nav-card-title">Predictive Analysis</div>
        <div class="nav-card-desc">Logistic Regression, Decision Tree,<br>ROC curve &amp; feature importance</div>
    </div>
    """, unsafe_allow_html=True)

# ── Conclusion ────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("""
<div class="conclusion-box">
<b>✅ Overall Conclusion:</b> Strong statistical evidence supports the analytical statement.
Higher service interaction ratings significantly predict passenger satisfaction (<i>r = 0.78, p &lt; 0.001</i>).
The Decision Tree model predicts satisfaction with <b>88%+ accuracy</b>, confirming the relationship between
perceived service quality and passenger satisfaction/loyalty.
</div>
""", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center style='color:#A0AEC0;font-size:0.78rem;'>"
    "IT3011 — Theory and Practices in Statistical Modelling | Group Assignment"
    "</center>",
    unsafe_allow_html=True
)
