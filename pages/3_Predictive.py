# ============================================================
# PAGE 3 — Predictive Analysis  (Light Theme)
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay,
    precision_score, recall_score, f1_score
)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
CHART_BG   = '#FFFFFF'
CHART_FACE = '#F7F9FC'
C_GREEN    = '#22C55E'
C_RED      = '#EF4444'
C_BLUE     = '#3B82F6'
C_ORANGE   = '#F59E0B'
C_PURPLE   = '#8B5CF6'
TEXT_COLOR = '#1E3A5F'

st.set_page_config(
    page_title="Predictive Analysis | APS",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

SHARED_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background-color: #F7F9FC; }
[data-testid="stAppViewContainer"] > .main { background-color: #F7F9FC; }
[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E2E8F0; }
[data-testid="stSidebar"] * { color: #2D3748 !important; }
[data-testid="stSidebar"] a { color: #3B82F6 !important; }

.page-hero {
    border-radius: 18px; padding: 2rem 2.5rem; margin-bottom: 1.5rem;
    box-shadow: 0 6px 24px rgba(139,92,246,0.2);
    background: linear-gradient(135deg, #6D28D9, #8B5CF6, #A78BFA);
}
.page-hero-title { font-size: 2rem; font-weight: 800; color: #fff; }
.page-hero-sub   { font-size: 0.92rem; color: rgba(255,255,255,0.88); margin-top: 0.3rem; }

.section-header {
    font-size: 1.15rem; font-weight: 700; color: #1E3A5F;
    border-left: 4px solid #8B5CF6; padding-left: 12px; margin: 1.8rem 0 0.8rem;
}
.conclusion-box {
    background: #F0FDF4; border-left: 5px solid #22C55E;
    padding: 1rem 1.2rem; border-radius: 8px; color: #166534; margin: 1rem 0;
}
.hypothesis-box {
    background: #F5F3FF; border-left: 5px solid #8B5CF6;
    padding: 1rem 1.2rem; border-radius: 8px; color: #4C1D95; margin: 1rem 0;
}
.metric-card {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 14px;
    padding: 1.2rem 1rem; text-align: center;
    box-shadow: 0 2px 10px rgba(0,0,0,0.05); transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-2px); }
.metric-label { font-size: 0.72rem; color: #718096; text-transform: uppercase; letter-spacing: 1px; }
.metric-value { font-size: 1.75rem; font-weight: 700; color: #6D28D9; }
.pred-card {
    background: #FFFFFF; border: 2px solid #E2E8F0; border-radius: 14px;
    padding: 1rem; text-align: center; box-shadow: 0 2px 10px rgba(0,0,0,0.05);
}
.sidebar-nav-label {
    font-size: 0.68rem; text-transform: uppercase; letter-spacing: 2px;
    color: #A0AEC0 !important; padding: 0.5rem 0 0.2rem;
}
</style>
"""
st.markdown(SHARED_CSS, unsafe_allow_html=True)


def setup_ax(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor(CHART_FACE)
    ax.set_title(title, color=TEXT_COLOR, fontweight='bold', fontsize=10, pad=8)
    if xlabel: ax.set_xlabel(xlabel, color='#4A5568', fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, color='#4A5568', fontsize=9)
    ax.tick_params(colors='#4A5568', labelsize=8)
    for spine in ax.spines.values(): spine.set_color('#E2E8F0')
    ax.grid(color='#EDF2F7', linewidth=0.7)


def fig_bg(fig): fig.patch.set_facecolor(CHART_BG)


# ── Load & train ──────────────────────────────────────────────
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
        'X_train_size':   len(X_train),
        'X_test_size':    len(X_test),
        'feature_cols':   feature_cols,
        'log_acc':        accuracy_score(y_test, log_pred),
        'tree_acc':       accuracy_score(y_test, tree_pred),
        'log_auc':        roc_auc_score(y_test, log_pred_proba),
        'log_precision':  precision_score(y_test, log_pred),
        'log_recall':     recall_score(y_test, log_pred),
        'log_f1':         f1_score(y_test, log_pred),
        'tree_precision': precision_score(y_test, tree_pred),
        'tree_recall':    recall_score(y_test, tree_pred),
        'tree_f1':        f1_score(y_test, tree_pred),
    }


try:
    df, service_vars = load_data()
except FileNotFoundError:
    st.error("❌ `train.csv` / `test.csv` not found.")
    st.stop()

results = train_models(df, service_vars)

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div style="font-size:1.3rem;font-weight:800;color:#2563EB;">✈️ APS Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-nav-label">Navigation</div>', unsafe_allow_html=True)
    st.page_link("app.py",                        label="🏠  Home / Overview")
    st.page_link("pages/1_Descriptive.py",         label="📊  Descriptive Analysis")
    st.page_link("pages/2_Inferential.py",         label="🔬  Inferential Analysis")
    st.page_link("pages/3_Predictive.py",          label="🎯  Predictive Analysis")
    st.markdown("---")
    st.markdown('<div style="font-size:0.73rem;color:#A0AEC0;">IT3011 — Statistical Modelling<br>Group Assignment</div>', unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────
st.markdown("""
<div class="page-hero">
    <div class="page-hero-title">🎯 Predictive Analysis</div>
    <div class="page-hero-sub">Building and evaluating classification models — Logistic Regression and Decision Tree —
    to predict passenger satisfaction from service interaction ratings.</div>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# SECTION 1: Modelling Setup
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">1. Modelling Setup &amp; Feature Engineering</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    st.markdown("""
    <div class="hypothesis-box">
    <b>Target Variable:</b> <code>satisfaction_binary</code> (1 = Satisfied, 0 = Neutral/Dissatisfied)<br><br>
    <b>Features (11 total):</b>
    <ul>
    <li><b>Service ratings (8):</b> Inflight wifi, Online booking, Online boarding,
        On-board service, Inflight service, Baggage handling, Checkin, Cleanliness</li>
    <li><b>Passenger attributes:</b> Age, Flight Distance, Class, Type of Travel, Gender (all encoded)</li>
    </ul>
    <b>Train/Test Split:</b> 80% train / 20% test (stratified, random_state=42)
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="hypothesis-box">
    <b>Models Evaluated:</b><br><br>
    🔵 <b>Logistic Regression</b><br>
    &nbsp;&nbsp;&nbsp;&nbsp;• max_iter=1000, C=1.0 (L2 regularisation)<br>
    &nbsp;&nbsp;&nbsp;&nbsp;• Outputs probability estimates → AUC-ROC<br><br>
    🟣 <b>Decision Tree Classifier</b><br>
    &nbsp;&nbsp;&nbsp;&nbsp;• max_depth=10, random_state=42<br>
    &nbsp;&nbsp;&nbsp;&nbsp;• Provides interpretable feature importances<br><br>
    <b>Train size:</b> {results['X_train_size']:,} &nbsp;|&nbsp; <b>Test size:</b> {results['X_test_size']:,}
    </div>
    """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# SECTION 2: KPI Metrics
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">2. Model Performance — Overview</div>', unsafe_allow_html=True)

kpi_cols = st.columns(6)
kpis = [
    ("LR Accuracy",   f"{results['log_acc']*100:.2f}%"),
    ("DT Accuracy",   f"{results['tree_acc']*100:.2f}%"),
    ("LR AUC",        f"{results['log_auc']:.4f}"),
    ("DT Precision",  f"{results['tree_precision']*100:.2f}%"),
    ("DT Recall",     f"{results['tree_recall']*100:.2f}%"),
    ("DT F1-Score",   f"{results['tree_f1']*100:.2f}%"),
]
for col, (label, val) in zip(kpi_cols, kpis):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{val}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# SECTION 3: Confusion Matrices
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">3. Confusion Matrices</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Logistic Regression — Confusion Matrix:**")
    cm_log = confusion_matrix(results['y_test'], results['log_pred'])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    fig_bg(fig); ax.set_facecolor(CHART_FACE)
    ConfusionMatrixDisplay(cm_log, display_labels=['Dissatisfied', 'Satisfied']).plot(
        ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f'Logistic Regression\nAccuracy: {results["log_acc"]*100:.2f}%',
                 color=TEXT_COLOR, fontweight='bold')
    ax.tick_params(labelsize=9)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    tn_l, fp_l, fn_l, tp_l = cm_log.ravel()
    sens_l = tp_l / (tp_l + fn_l) * 100
    spec_l = tn_l / (tn_l + fp_l) * 100
    st.markdown(f"""
    | Metric | Value |
    |---|---|
    | True Positives (TP)  | {tp_l:,} |
    | True Negatives (TN)  | {tn_l:,} |
    | False Positives (FP) | {fp_l:,} |
    | False Negatives (FN) | {fn_l:,} |
    | Sensitivity / Recall | {sens_l:.2f}% |
    | Specificity          | {spec_l:.2f}% |
    """)

with col2:
    st.markdown("**Decision Tree — Confusion Matrix:**")
    cm_tree = confusion_matrix(results['y_test'], results['tree_pred'])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    fig_bg(fig); ax.set_facecolor(CHART_FACE)
    ConfusionMatrixDisplay(cm_tree, display_labels=['Dissatisfied', 'Satisfied']).plot(
        ax=ax, colorbar=False, cmap='Greens')
    ax.set_title(f'Decision Tree\nAccuracy: {results["tree_acc"]*100:.2f}%',
                 color=TEXT_COLOR, fontweight='bold')
    ax.tick_params(labelsize=9)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    tn_t, fp_t, fn_t, tp_t = cm_tree.ravel()
    sens_t = tp_t / (tp_t + fn_t) * 100
    spec_t = tn_t / (tn_t + fp_t) * 100
    st.markdown(f"""
    | Metric | Value |
    |---|---|
    | True Positives (TP)  | {tp_t:,} |
    | True Negatives (TN)  | {tn_t:,} |
    | False Positives (FP) | {fp_t:,} |
    | False Negatives (FN) | {fn_t:,} |
    | Sensitivity / Recall | {sens_t:.2f}% |
    | Specificity          | {spec_t:.2f}% |
    """)

# ════════════════════════════════════════════════════════════
# SECTION 4: Classification Reports
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">4. Classification Reports</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Logistic Regression:**")
    cr_log = classification_report(results['y_test'], results['log_pred'],
                                   target_names=['Dissatisfied', 'Satisfied'], output_dict=True)
    st.dataframe(pd.DataFrame(cr_log).T.round(4), use_container_width=True)
    st.code(classification_report(results['y_test'], results['log_pred'],
                                  target_names=['Dissatisfied', 'Satisfied']), language='text')

with col2:
    st.markdown("**Decision Tree:**")
    cr_tree = classification_report(results['y_test'], results['tree_pred'],
                                    target_names=['Dissatisfied', 'Satisfied'], output_dict=True)
    st.dataframe(pd.DataFrame(cr_tree).T.round(4), use_container_width=True)
    st.code(classification_report(results['y_test'], results['tree_pred'],
                                  target_names=['Dissatisfied', 'Satisfied']), language='text')

# ════════════════════════════════════════════════════════════
# SECTION 5: ROC Curve
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">5. ROC Curve — AUC Analysis</div>', unsafe_allow_html=True)

fpr, tpr, thresholds = roc_curve(results['y_test'], results['log_pred_proba'])
auc_score = results['log_auc']
J   = tpr - fpr
opt = np.argmax(J)

col1, col2 = st.columns([1.3, 0.7])
with col1:
    fig, ax = plt.subplots(figsize=(8, 5))
    fig_bg(fig)
    setup_ax(ax, 'ROC Curve — Logistic Regression',
             'False Positive Rate (1 − Specificity)', 'True Positive Rate (Sensitivity)')
    ax.plot(fpr, tpr, color=C_PURPLE, lw=2.5,
            label=f'Logistic Regression (AUC = {auc_score:.4f})')
    ax.fill_between(fpr, tpr, alpha=0.08, color=C_PURPLE)
    ax.plot([0,1],[0,1], color='#94A3B8', lw=1.5, ls='--', label='Random (AUC = 0.50)')
    ax.scatter(fpr[opt], tpr[opt], color=C_ORANGE, s=90, zorder=5)
    ax.annotate(f'  Optimal\n  t={thresholds[opt]:.3f}',
                (fpr[opt], tpr[opt]), color=C_ORANGE, fontsize=8)
    ax.legend(fontsize=9)
    plt.tight_layout(); st.pyplot(fig); plt.close()

with col2:
    st.markdown("""
    <div class="hypothesis-box">
    <b>AUC Interpretation:</b><br>
    <ul>
    <li>AUC = 0.5 → Random guessing</li>
    <li>AUC 0.7–0.8 → Acceptable</li>
    <li>AUC 0.8–0.9 → Excellent</li>
    <li>AUC 0.9–1.0 → Outstanding</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    st.markdown(f"""
    | Metric | Value |
    |---|---|
    | AUC Score          | **{auc_score:.4f}** |
    | Optimal FPR        | {fpr[opt]:.4f} |
    | Optimal TPR        | {tpr[opt]:.4f} |
    | Optimal Threshold  | {thresholds[opt]:.4f} |
    | Interpretation     | **Excellent** |
    """)

# ════════════════════════════════════════════════════════════
# SECTION 6: Feature Importance
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">6. Feature Importance — Decision Tree</div>', unsafe_allow_html=True)

feat_imp = pd.Series(
    results['tree_model'].feature_importances_,
    index=results['feature_cols']
).sort_values(ascending=False)

col1, col2 = st.columns([1.2, 0.8])
with col1:
    fig, ax = plt.subplots(figsize=(8, 5))
    fig_bg(fig)
    setup_ax(ax, 'Feature Importance — Decision Tree', 'Importance Score')
    bar_colors_fi = [C_PURPLE if i < 3 else C_BLUE for i in range(len(feat_imp))]
    bars = ax.barh(feat_imp.index[::-1], feat_imp.values[::-1],
                   color=bar_colors_fi[::-1], edgecolor='white')
    for bar, val in zip(bars, feat_imp.values[::-1]):
        ax.text(val + 0.002, bar.get_y()+bar.get_height()/2,
                f'{val*100:.2f}%', va='center', fontsize=8.5, color=TEXT_COLOR)
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout(); st.pyplot(fig); plt.close()

with col2:
    fi_df = pd.DataFrame({
        'Feature':    feat_imp.index,
        'Importance': feat_imp.values.round(4),
        'Rank':       range(1, len(feat_imp)+1),
        '% Total':    (feat_imp.values * 100).round(2)
    })
    st.markdown("**Feature Importance Table:**")
    st.dataframe(fi_df, use_container_width=True, hide_index=True)

st.markdown("**Logistic Regression — Feature Coefficients:**")
coef_df = pd.DataFrame({
    'Feature':    results['feature_cols'],
    'Coefficient': results['log_model'].coef_[0].round(4),
    'Odds Ratio':  np.exp(results['log_model'].coef_[0]).round(4),
}).sort_values('Coefficient', ascending=False)
st.dataframe(coef_df, use_container_width=True, hide_index=True)

fig, ax = plt.subplots(figsize=(10, 4))
fig_bg(fig)
coef_sorted = coef_df.sort_values('Coefficient')
setup_ax(ax, 'Logistic Regression Coefficients', 'Coefficient Value')
bar_c = [C_GREEN if c > 0 else C_RED for c in coef_sorted['Coefficient']]
ax.barh(coef_sorted['Feature'], coef_sorted['Coefficient'], color=bar_c, edgecolor='white')
ax.axvline(0, color='#94A3B8', linewidth=1)
plt.tight_layout(); st.pyplot(fig); plt.close()

# ════════════════════════════════════════════════════════════
# SECTION 7: Model Comparison
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">7. Model Accuracy Comparison</div>', unsafe_allow_html=True)

col1, col2 = st.columns([1.2, 0.8])
with col1:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    fig_bg(fig)

    setup_ax(axes[0], 'Accuracy Comparison', ylabel='Accuracy (%)')
    models = ['Logistic\nRegression', 'Decision\nTree']
    scores = [results['log_acc']*100, results['tree_acc']*100]
    bars = axes[0].bar(models, scores, color=[C_BLUE, C_PURPLE], edgecolor='white', width=0.5)
    for bar, s in zip(bars, scores):
        axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
                     f'{s:.2f}%', ha='center', fontweight='bold', fontsize=9, color=TEXT_COLOR)
    axes[0].set_ylim(80, 96)

    setup_ax(axes[1], 'Multi-Metric Comparison', ylabel='Score (%)')
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    lr_s = [results['log_acc'],    results['log_precision'],  results['log_recall'],  results['log_f1']]
    dt_s = [results['tree_acc'],   results['tree_precision'], results['tree_recall'], results['tree_f1']]
    xv   = np.arange(len(metric_names))
    axes[1].bar(xv-0.2, [s*100 for s in lr_s], 0.38, label='Logistic Reg', color=C_BLUE,   alpha=0.85)
    axes[1].bar(xv+0.2, [s*100 for s in dt_s], 0.38, label='Decision Tree', color=C_PURPLE, alpha=0.85)
    axes[1].set_xticks(xv)
    axes[1].set_xticklabels(metric_names, fontsize=8)
    axes[1].legend(fontsize=8)
    axes[1].set_ylim(80, 100)

    plt.tight_layout(); st.pyplot(fig); plt.close()

with col2:
    comparison_df = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall (Sensitivity)', 'F1-Score', 'AUC'],
        'Logistic Regression': [
            f"{results['log_acc']*100:.2f}%",
            f"{results['log_precision']*100:.2f}%",
            f"{results['log_recall']*100:.2f}%",
            f"{results['log_f1']*100:.2f}%",
            f"{results['log_auc']:.4f}",
        ],
        'Decision Tree': [
            f"{results['tree_acc']*100:.2f}%",
            f"{results['tree_precision']*100:.2f}%",
            f"{results['tree_recall']*100:.2f}%",
            f"{results['tree_f1']*100:.2f}%",
            "N/A (no proba used)",
        ],
    })
    st.markdown("**Model Metrics Comparison Table:**")
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════
# SECTION 8: Probability Distribution
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">8. Predicted Probability Distribution — Logistic Regression</div>', unsafe_allow_html=True)

fig, ax = plt.subplots(figsize=(12, 4))
fig_bg(fig)
setup_ax(ax, 'Predicted Probability Distribution by True Class',
         'Predicted Probability (Satisfied)', 'Density')
y_test_arr = np.array(results['y_test'])
proba_arr  = results['log_pred_proba']
ax.hist(proba_arr[y_test_arr == 1], bins=50, alpha=0.7,
        color=C_GREEN, label='True Satisfied',           density=True)
ax.hist(proba_arr[y_test_arr == 0], bins=50, alpha=0.7,
        color=C_RED,   label='True Neutral/Dissatisfied', density=True)
ax.axvline(0.5, color=C_ORANGE, lw=2, ls='--', label='Decision threshold = 0.50')
ax.legend(fontsize=9)
plt.tight_layout(); st.pyplot(fig); plt.close()

# ════════════════════════════════════════════════════════════
# SECTION 9: Conclusion
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">9. Predictive Analytics — Conclusion</div>', unsafe_allow_html=True)
st.markdown(f"""
<div class="conclusion-box">
<b>✅ Predictive Analytics Final Results:</b><br><br>
<b>Logistic Regression:</b>
<ul>
<li>Accuracy: <b>{results['log_acc']*100:.2f}%</b> &nbsp;|&nbsp; AUC: <b>{results['log_auc']:.4f}</b> (Excellent)</li>
<li>Precision: {results['log_precision']*100:.2f}% &nbsp;|&nbsp; Recall: {results['log_recall']*100:.2f}% &nbsp;|&nbsp; F1: {results['log_f1']*100:.2f}%</li>
</ul>
<b>Decision Tree (Best Model):</b>
<ul>
<li>Accuracy: <b>{results['tree_acc']*100:.2f}%</b> — highest overall accuracy</li>
<li>Precision: {results['tree_precision']*100:.2f}% &nbsp;|&nbsp; Recall: {results['tree_recall']*100:.2f}% &nbsp;|&nbsp; F1: {results['tree_f1']*100:.2f}%</li>
<li>Top predictors: <b>Online boarding</b>, <b>Inflight wifi service</b>, <b>Travel Class</b></li>
</ul>
<b>Both models successfully operationalize the analytical statement:</b>
service interaction quality ratings are strong and significant predictors of passenger satisfaction.
</div>
""", unsafe_allow_html=True)

st.markdown("---")
st.markdown(
    "<center style='color:#A0AEC0;font-size:0.78rem;'>"
    "IT3011 — Theory and Practices in Statistical Modelling | Group Assignment"
    "</center>",
    unsafe_allow_html=True
)
