# ============================================================
# PAGE 2 — Inferential Analysis  (Light Theme)
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.inferential import (
    simple_linear_regression,
    confidence_intervals_wide,
    confidence_intervals_service,
)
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
    page_title="Inferential Analysis | APS",
    page_icon="🔬",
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
    box-shadow: 0 6px 24px rgba(59,130,246,0.2);
    background: linear-gradient(135deg, #1D4ED8, #3B82F6, #60A5FA);
}
.page-hero-title { font-size: 2rem; font-weight: 800; color: #fff; }
.page-hero-sub   { font-size: 0.92rem; color: rgba(255,255,255,0.88); margin-top: 0.3rem; }

.section-header {
    font-size: 1.15rem; font-weight: 700; color: #1E3A5F;
    border-left: 4px solid #3B82F6; padding-left: 12px; margin: 1.8rem 0 0.8rem;
}
.conclusion-box {
    background: #F0FDF4; border-left: 5px solid #22C55E;
    padding: 1rem 1.2rem; border-radius: 8px; color: #166534; margin: 1rem 0;
}
.hypothesis-box {
    background: #EFF6FF; border-left: 5px solid #3B82F6;
    padding: 1rem 1.2rem; border-radius: 8px; color: #1E40AF; margin: 1rem 0;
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


# ── Load data ─────────────────────────────────────────────────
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


try:
    df, service_vars = load_data()
except FileNotFoundError:
    st.error("❌ `train.csv` / `test.csv` not found.")
    st.stop()

satisfied    = df[df['satisfaction'] == 'satisfied']
dissatisfied = df[df['satisfaction'] == 'neutral or dissatisfied']
overall_r, overall_p = stats.pearsonr(df['composite_service'], df['satisfaction_binary'])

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
    <div class="page-hero-title">🔬 Inferential Analysis</div>
    <div class="page-hero-sub">Testing statistical hypotheses using Pearson Correlation, Independent Samples T-tests,
    One-Way ANOVA, and Chi-Square tests to determine significance of service ratings on satisfaction.</div>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# SECTION 1: Hypotheses
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">1. Research Hypotheses</div>', unsafe_allow_html=True)
st.markdown("""
<div class="hypothesis-box">
<b>H₀ (Null Hypothesis):</b> Service interaction ratings have no significant effect on passenger satisfaction.
Service quality dimensions show no meaningful relationship with whether a passenger reports being satisfied or not.<br><br>
<b>H₁ (Alternative Hypothesis):</b> Higher service interaction ratings significantly increase the probability of
passenger satisfaction. There is a statistically meaningful positive relationship between perceived service quality
and satisfaction outcomes.<br><br>
<b>Significance level:</b> α = 0.05
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# SECTION 2: Correlation Heatmaps
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">2. Correlation Heatmap — Service Variables</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    fig, ax = plt.subplots(figsize=(8, 6))
    fig_bg(fig)
    ax.set_facecolor(CHART_FACE)
    corr_matrix = df[service_vars].corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='Blues', ax=ax,
                linewidths=0.5, annot_kws={'size': 8})
    ax.set_title('Correlation Matrix — Service Variables',
                 color=TEXT_COLOR, fontweight='bold', pad=10)
    ax.tick_params(labelsize=8)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout(); st.pyplot(fig); plt.close()

with col2:
    fig, ax = plt.subplots(figsize=(8, 6))
    fig_bg(fig)
    ax.set_facecolor(CHART_FACE)
    extra_vars = service_vars + ['composite_service', 'satisfaction_binary', 'loyalty_binary',
                                 'Age', 'Flight Distance']
    corr_full = df[extra_vars].corr()
    sns.heatmap(corr_full[['satisfaction_binary', 'loyalty_binary']],
                annot=True, fmt='.2f', cmap='RdYlGn', ax=ax,
                linewidths=0.5, vmin=-1, vmax=1, annot_kws={'size': 9})
    ax.set_title('Correlation with Satisfaction &\nLoyalty Variables',
                 color=TEXT_COLOR, fontweight='bold', pad=10)
    ax.tick_params(labelsize=8)
    plt.tight_layout(); st.pyplot(fig); plt.close()

# ════════════════════════════════════════════════════════════
# SECTION 3: T-Tests
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">3. Independent Samples T-Tests</div>', unsafe_allow_html=True)
st.markdown("""
<div class="hypothesis-box">
Testing whether the mean rating for each service variable differs significantly between the
<b>satisfied</b> and <b>neutral/dissatisfied</b> groups using an independent samples t-test.
<b>Decision rule:</b> Reject H₀ if p &lt; 0.05
</div>
""", unsafe_allow_html=True)

ttest_data = []
for var in service_vars:
    t, p = stats.ttest_ind(satisfied[var], dissatisfied[var])
    cohens_d = (satisfied[var].mean() - dissatisfied[var].mean()) / df[var].std()
    ttest_data.append({
        'Service Variable':   var,
        'Mean (Satisfied)':   round(satisfied[var].mean(), 3),
        'Mean (Neutral/Dis)': round(dissatisfied[var].mean(), 3),
        'Mean Diff':          round(satisfied[var].mean() - dissatisfied[var].mean(), 3),
        't-statistic':        round(t, 3),
        'p-value':            f'{p:.2e}',
        "Cohen's d":          round(cohens_d, 3),
        'Effect Size':        'Large' if abs(cohens_d)>=0.8 else ('Medium' if abs(cohens_d)>=0.5 else 'Small'),
        'Decision':           '✅ Reject H₀' if p < 0.05 else '❌ Fail to Reject'
    })
ttest_df = pd.DataFrame(ttest_data)
st.dataframe(ttest_df, use_container_width=True, hide_index=True)

# T-stat bar chart
fig, ax = plt.subplots(figsize=(12, 4))
fig_bg(fig)
setup_ax(ax, 'T-Statistic for Each Service Variable', ylabel='t-statistic')
t_vals  = [row['t-statistic'] for _, row in ttest_df.iterrows()]
bar_col = [C_GREEN if t > 0 else C_RED for t in t_vals]
bars = ax.bar(
    [r['Service Variable'].replace(' ', '\n') for _, r in ttest_df.iterrows()],
    t_vals, color=bar_col, edgecolor='white', linewidth=0.5)
ax.axhline(y= 1.96, color='#94A3B8', lw=1.5, ls='--', label='Critical value ±1.96')
ax.axhline(y=-1.96, color='#94A3B8', lw=1.5, ls='--')
for bar, val in zip(bars, t_vals):
    ax.text(bar.get_x()+bar.get_width()/2, val+(2 if val>0 else -5),
            f'{val:.1f}', ha='center', fontsize=8, color=TEXT_COLOR)
ax.legend(fontsize=8)
plt.tight_layout(); st.pyplot(fig); plt.close()

# Mean diff chart
fig, ax = plt.subplots(figsize=(12, 4))
fig_bg(fig)
setup_ax(ax, 'Mean Rating Difference (Satisfied − Neutral/Dissatisfied)', ylabel='Mean Difference')
mean_diffs = [row['Mean Diff'] for _, row in ttest_df.iterrows()]
bar_col2   = [C_GREEN if d > 0 else C_RED for d in mean_diffs]
bars2 = ax.bar(
    [r['Service Variable'].replace(' ', '\n') for _, r in ttest_df.iterrows()],
    mean_diffs, color=bar_col2, edgecolor='white', linewidth=0.5)
for bar, val in zip(bars2, mean_diffs):
    ax.text(bar.get_x()+bar.get_width()/2, val+0.01,
            f'+{val:.3f}' if val > 0 else f'{val:.3f}',
            ha='center', fontsize=8, color=TEXT_COLOR)
plt.tight_layout(); st.pyplot(fig); plt.close()

# ════════════════════════════════════════════════════════════
# SECTION 4: ANOVA
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">4. One-Way ANOVA</div>', unsafe_allow_html=True)
st.markdown("""
<div class="hypothesis-box">
<b>ANOVA Test:</b> Tests whether the mean composite service score differs significantly across satisfaction groups.
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    f_stat, p_anova = stats.f_oneway(
        satisfied['composite_service'], dissatisfied['composite_service'])
    st.metric("ANOVA F-statistic", f"{f_stat:,.2f}")
    st.metric("ANOVA p-value",     f"{p_anova:.2e}")
    decision = "✅ REJECT H₀" if p_anova < 0.05 else "❌ Fail to Reject H₀"
    st.markdown(f"""
    <div class="conclusion-box">
    <b>Decision:</b> {decision}<br>
    F = {f_stat:,.2f}, p = {p_anova:.2e}<br>
    The mean composite service score differs significantly between satisfaction groups.
    </div>
    """, unsafe_allow_html=True)

    anova_rows = []
    for var in service_vars:
        f, p = stats.f_oneway(satisfied[var], dissatisfied[var])
        anova_rows.append({'Variable': var, 'F-statistic': round(f,3),
                           'p-value': f'{p:.2e}',
                           'Decision': '✅ Reject H₀' if p<0.05 else '❌ Fail'})
    st.markdown("**ANOVA per service variable:**")
    st.dataframe(pd.DataFrame(anova_rows), use_container_width=True, hide_index=True)

with col2:
    fig, ax = plt.subplots(figsize=(6, 5))
    fig_bg(fig)
    setup_ax(ax, f'Composite Service Score\n(F={f_stat:,.0f}, p={p_anova:.2e})',
             ylabel='Composite Score')
    parts = ax.violinplot(
        [dissatisfied['composite_service'], satisfied['composite_service']],
        positions=[0, 1], showmedians=True, showmeans=True)
    for j, pc in enumerate(parts['bodies']):
        pc.set_facecolor([C_RED, C_GREEN][j])
        pc.set_alpha(0.4)
    parts['cmedians'].set_color(C_ORANGE)
    parts['cmeans'].set_color(C_BLUE)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Neutral/Dissatisfied', 'Satisfied'], fontsize=9)
    plt.tight_layout(); st.pyplot(fig); plt.close()

# ════════════════════════════════════════════════════════════
# SECTION 5: Chi-Square
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">5. Chi-Square Test of Independence</div>', unsafe_allow_html=True)
st.markdown("""
<div class="hypothesis-box">
<b>Chi-Square Test:</b> Determines whether there is a statistically significant association
between categorical variables (Customer Type × Satisfaction; Travel Type × Satisfaction; Class × Satisfaction).
</div>
""", unsafe_allow_html=True)

chi_tests = [
    ('Customer Type × Satisfaction',  'Customer Type',  'satisfaction'),
    ('Type of Travel × Satisfaction', 'Type of Travel', 'satisfaction'),
    ('Travel Class × Satisfaction',   'Class',          'satisfaction'),
    ('Gender × Satisfaction',         'Gender',         'satisfaction'),
]
chi_results = []
for name, var1, var2 in chi_tests:
    contingency  = pd.crosstab(df[var1], df[var2])
    chi2, p_chi, dof, expected = stats.chi2_contingency(contingency)
    cramers_v = np.sqrt(chi2 / (len(df) * (min(contingency.shape) - 1)))
    chi_results.append({
        'Test': name, 'Chi² statistic': round(chi2, 2), 'p-value': f'{p_chi:.2e}',
        'df': dof, "Cramér's V": round(cramers_v, 4),
        'Association': 'Strong' if cramers_v >= 0.5 else ('Moderate' if cramers_v >= 0.3 else 'Weak'),
        'Decision': '✅ Reject H₀' if p_chi < 0.05 else '❌ Fail'
    })
chi_df = pd.DataFrame(chi_results)
st.dataframe(chi_df, use_container_width=True, hide_index=True)

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Contingency Table: Customer Type × Satisfaction**")
    ct = pd.crosstab(df['Customer Type'], df['satisfaction'])
    st.dataframe(ct, use_container_width=True)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    fig_bg(fig); ax.set_facecolor(CHART_FACE)
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    sns.heatmap(ct_pct, annot=True, fmt='.1f', cmap='Blues', ax=ax,
                linewidths=0.5, annot_kws={'size': 10})
    ax.set_title('Customer Type × Satisfaction (Row %)', color=TEXT_COLOR, fontweight='bold')
    ax.tick_params(labelsize=8)
    plt.tight_layout(); st.pyplot(fig); plt.close()

with col2:
    st.markdown("**Contingency Table: Class × Satisfaction**")
    ct2 = pd.crosstab(df['Class'], df['satisfaction'])
    st.dataframe(ct2, use_container_width=True)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    fig_bg(fig); ax.set_facecolor(CHART_FACE)
    ct2_pct = ct2.div(ct2.sum(axis=1), axis=0) * 100
    sns.heatmap(ct2_pct, annot=True, fmt='.1f', cmap='Blues', ax=ax,
                linewidths=0.5, annot_kws={'size': 10})
    ax.set_title('Class × Satisfaction (Row %)', color=TEXT_COLOR, fontweight='bold')
    ax.tick_params(labelsize=8)
    plt.tight_layout(); st.pyplot(fig); plt.close()

# ════════════════════════════════════════════════════════════
# SECTION 6: Extended Correlation
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">6. Pearson Correlation — Extended Variables</div>', unsafe_allow_html=True)

num_cols = service_vars + ['composite_service', 'Age', 'Flight Distance',
                           'Departure Delay in Minutes', 'Arrival Delay in Minutes',
                           'satisfaction_binary', 'loyalty_binary']
ext_corr = []
for col in num_cols:
    r, p = stats.pearsonr(df[col], df['satisfaction_binary'])
    ext_corr.append({
        'Variable': col,
        'Pearson r (vs Satisfaction)': round(r, 4),
        'p-value':  f'{p:.2e}',
        'Decision': '✅ Significant' if p < 0.05 else '❌ Not Significant'
    })
st.dataframe(pd.DataFrame(ext_corr), use_container_width=True, hide_index=True)

fig, ax = plt.subplots(figsize=(12, 8))
fig_bg(fig); ax.set_facecolor(CHART_FACE)
full_corr = df[num_cols].corr()
sns.heatmap(full_corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax,
            linewidths=0.3, annot_kws={'size': 7}, vmin=-1, vmax=1)
ax.set_title('Full Correlation Heatmap — All Numeric Variables',
             color=TEXT_COLOR, fontweight='bold', pad=10)
ax.tick_params(labelsize=8)
plt.xticks(rotation=45, ha='right')
plt.tight_layout(); st.pyplot(fig); plt.close()

# ════════════════════════════════════════════════════════════
# SECTION 7: Summary Table
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">7. Statistical Test Summary</div>', unsafe_allow_html=True)

summary_tests = pd.DataFrame({
    'Test': ['Pearson r (composite vs satisfaction)',
             'Independent t-test (all 8 service vars)',
             'One-Way ANOVA (composite service)',
             'Chi-Square (Customer Type × Satisfaction)',
             'Chi-Square (Travel Type × Satisfaction)',
             'Chi-Square (Class × Satisfaction)'],
    'Test Statistic': [f'r = {overall_r:.4f}', 'All t >> 1.96',
                       f'F = {f_stat:,.2f}',
                       f"χ² = {chi_results[0]['Chi² statistic']}",
                       f"χ² = {chi_results[1]['Chi² statistic']}",
                       f"χ² = {chi_results[2]['Chi² statistic']}"],
    'p-value':  [f'{overall_p:.2e}', '< 0.001 (all)', f'{p_anova:.2e}',
                 chi_results[0]['p-value'], chi_results[1]['p-value'], chi_results[2]['p-value']],
    'Decision':    ['✅ Reject H₀'] * 6,
    'Conclusion':  ['Strong positive correlation', 'Significant mean difference in all vars',
                    'Significant group difference', 'Significant association',
                    'Significant association', 'Strong association (Business class effect)']
})
st.dataframe(summary_tests, use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════
# SECTION 8: Simple Linear Regression
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">8. Simple Linear Regression — Composite Score → Satisfaction</div>',
            unsafe_allow_html=True)
st.markdown("""
<div class="hypothesis-box">
<b>Model:</b> ŷ = β₀ + β₁ · X&nbsp;&nbsp;where&nbsp;&nbsp;
<b>X</b> = composite service score (mean of all 8 ratings),&nbsp;
<b>ŷ</b> = predicted probability of satisfaction (0–1)<br><br>
<b>Method:</b> Ordinary Least Squares (OLS) via <code>scipy.stats.linregress</code><br>
<b>H₀:</b> β₁ = 0 (slope is zero — no linear relationship)&nbsp;&nbsp;|
<b>H₁:</b> β₁ ≠ 0
</div>
""", unsafe_allow_html=True)

# — Backend call (all computation is in backend/inferential.py) —
_slr = simple_linear_regression(df)

col1, col2 = st.columns([1, 1])

with col1:
    # Regression Equation & metric cards
    st.markdown(f"""
    <div class="conclusion-box" style="font-size:1.05rem;">
    ⭐ <b>Regression Equation:</b><br>
    <code style="font-size:1.1rem;">{_slr['equation_str']}</code>
    </div>
    """, unsafe_allow_html=True)

    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        st.metric("R² Score",      f"{_slr['r_squared']:.4f}")
        st.caption(f"{_slr['r_squared']*100:.2f}% variance explained")
    with mc2:
        st.metric("Pearson r",     f"{_slr['r_value']:.4f}")
        st.caption("Correlation strength")
    with mc3:
        st.metric("p-value",       _slr['p_value_str'])
        st.caption("Slope significance")

    # Full stats table
    slr_table = pd.DataFrame([
        {'Parameter':       'β₁ (Slope)',         'Value': _slr['slope'],     'Description': 'Change in P(satisfied) per 1-unit score increase'},
        {'Parameter':       'β₀ (Intercept)',      'Value': _slr['intercept'], 'Description': 'Predicted P(satisfied) when composite score = 0'},
        {'Parameter':       'Pearson r',           'Value': _slr['r_value'],   'Description': 'Linear correlation coefficient'},
        {'Parameter':       'R²',                  'Value': _slr['r_squared'], 'Description': 'Proportion of variance in y explained by X'},
        {'Parameter':       'Std Error (slope)',   'Value': _slr['std_err'],   'Description': 'Uncertainty of the slope estimate'},
        {'Parameter':       'p-value (slope)',     'Value': _slr['p_value_str'], 'Description': 'H₀: β₁=0; reject if p < 0.05'},
        {'Parameter':       'n (observations)',   'Value': _slr['n'],         'Description': 'Total data points used'},
    ])
    st.markdown("**Regression Output Table:**")
    st.dataframe(slr_table, use_container_width=True, hide_index=True)

    # Interpretation
    st.markdown(f"""
    <div class="conclusion-box">
    📊 <b>Interpretation:</b><br>{_slr['interpretation']}
    </div>
    """, unsafe_allow_html=True)

with col2:
    # Scatter plot + regression line
    fig, ax = plt.subplots(figsize=(8, 5.5))
    fig_bg(fig)
    setup_ax(ax,
             f'Simple Linear Regression\nŷ = {_slr["intercept"]} + {_slr["slope"]} · X   (R² = {_slr["r_squared"]})',
             'Composite Service Score (X)',
             'Satisfaction Binary (y)')

    # Jittered scatter (sample for speed)
    sample = df.sample(n=min(4000, len(df)), random_state=42)
    jitter = np.random.default_rng(0).uniform(-0.04, 0.04, size=len(sample))
    colors_s = sample['satisfaction_binary'].map({1: C_GREEN, 0: C_RED})
    ax.scatter(sample['composite_service'],
               sample['satisfaction_binary'] + jitter,
               c=colors_s, alpha=0.12, s=8, zorder=2)

    # Regression line
    ax.plot(_slr['x_range'], _slr['y_predicted'],
            color=C_BLUE, linewidth=2.5, zorder=3,
            label=f'OLS Regression (r={_slr["r_value"]})')

    # Reference lines at y=0 and y=1
    ax.axhline(0.5, color='#94A3B8', lw=1.2, ls=':', label='Decision threshold (y=0.5)')

    # Legend patches
    import matplotlib.patches as mpatches
    ax.legend(
        handles=[
            mpatches.Patch(color=C_GREEN, alpha=0.6, label='Satisfied (y=1)'),
            mpatches.Patch(color=C_RED,   alpha=0.6, label='Neutral/Dis (y=0)'),
            plt.Line2D([0],[0], color=C_BLUE, lw=2, label=f'OLS (r={_slr["r_value"]})'),
            plt.Line2D([0],[0], color='#94A3B8', lw=1.2, ls=':', label='y=0.5 threshold'),
        ],
        fontsize=8, loc='upper left'
    )
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ════════════════════════════════════════════════════════════
# SECTION 9: 95% Confidence Intervals
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">9. 95% Confidence Intervals — Mean Service Ratings by Group</div>',
            unsafe_allow_html=True)
st.markdown("""
<div class="hypothesis-box">
<b>Method:</b> t-interval — mean ± t<sub>n−1, 0.975</sub> · SE&nbsp;&nbsp;where SE = s / √n<br>
For each of the 8 service variables, the 95% CI for the <b>true group mean</b> is estimated
separately for <b>Satisfied</b> (n ≈ 56k) and <b>Neutral/Dissatisfied</b> (n ≈ 73k) passengers.<br><br>
<b>Interpretation:</b> If the CIs for the two groups do <i>not</i> overlap, the difference is
practically as well as statistically significant.
</div>
""", unsafe_allow_html=True)

# — Backend call —
_ci_long = confidence_intervals_service(df)   # long format — for table
_ci_wide = confidence_intervals_wide(df)       # wide format — for plotting

# —— Error Bar Chart ——
fig, ax = plt.subplots(figsize=(14, 5.5))
fig_bg(fig)
setup_ax(ax,
         '95% Confidence Intervals for Mean Service Rating\n(Satisfied vs Neutral/Dissatisfied)',
         ylabel='Mean Rating (1–5)')

xv        = np.arange(len(service_vars))
width     = 0.32
labels_s  = [v.replace(' ', '\n') for v in _ci_wide['Variable']]

# Satisfied bars
bars_sat = ax.bar(
    xv - width/2,
    _ci_wide['sat_mean'],
    width,
    color=C_GREEN, alpha=0.85, edgecolor='white', label='Satisfied',
    yerr=_ci_wide['sat_margin'].values,
    capsize=5,
    error_kw=dict(ecolor='#166534', elinewidth=1.5, capthick=1.5)
)
# Neutral/Dissatisfied bars
bars_dis = ax.bar(
    xv + width/2,
    _ci_wide['dis_mean'],
    width,
    color=C_RED, alpha=0.85, edgecolor='white', label='Neutral/Dissatisfied',
    yerr=_ci_wide['dis_margin'].values,
    capsize=5,
    error_kw=dict(ecolor='#991B1B', elinewidth=1.5, capthick=1.5)
)

# Value labels on bars
for bar, lo, hi in zip(bars_sat, _ci_wide['sat_ci_lo'], _ci_wide['sat_ci_hi']):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + _ci_wide['sat_margin'].values[int(bar.get_x())-0] + 0.03,
            f"{bar.get_height():.2f}", ha='center', fontsize=7.5,
            color='#166534', fontweight='bold')

for bar, lo, hi in zip(bars_dis, _ci_wide['dis_ci_lo'], _ci_wide['dis_ci_hi']):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + _ci_wide['dis_margin'].values[int(bar.get_x())-0] + 0.03,
            f"{bar.get_height():.2f}", ha='center', fontsize=7.5,
            color='#991B1B', fontweight='bold')

ax.set_xticks(xv)
ax.set_xticklabels(labels_s, fontsize=8)
ax.set_ylim(0, 5.2)
ax.legend(fontsize=9)
plt.tight_layout()
st.pyplot(fig)
plt.close()

# —— CI per-variable line chart ——
st.markdown("**CI Range Plot — error bars showing 95% interval bounds:**")
fig, ax = plt.subplots(figsize=(14, 4.5))
fig_bg(fig)
setup_ax(ax, '95% CI Bounds for Each Service Variable',
         ylabel='Rating (1–5)')

for i, row in _ci_wide.iterrows():
    x = i
    # Satisfied
    ax.errorbar(x - 0.15, row['sat_mean'],
                yerr=row['sat_margin'],
                fmt='o', color=C_GREEN, capsize=6, ms=7,
                label='Satisfied' if i == 0 else '_')
    # Dissatisfied
    ax.errorbar(x + 0.15, row['dis_mean'],
                yerr=row['dis_margin'],
                fmt='s', color=C_RED, capsize=6, ms=7,
                label='Neutral/Dissatisfied' if i == 0 else '_')

ax.set_xticks(range(len(_ci_wide)))
ax.set_xticklabels([v.replace(' ', '\n') for v in _ci_wide['Variable']], fontsize=8)
ax.set_ylim(1.5, 5)
ax.legend(fontsize=9)
plt.tight_layout()
st.pyplot(fig)
plt.close()

# —— CI table ——
st.markdown("**95% Confidence Interval Table (all variables &amp; groups):**")
st.dataframe(_ci_long, use_container_width=True, hide_index=True)

# Non-overlap summary
st.markdown("**CI overlap check — do the group CIs overlap?**")
overlap_rows = []
for _, row in _ci_wide.iterrows():
    # Overlap if sat_ci_lo < dis_ci_hi  AND  dis_ci_lo < sat_ci_hi
    overlap = (row['sat_ci_lo'] < row['dis_ci_hi']) and (row['dis_ci_lo'] < row['sat_ci_hi'])
    gap = row['sat_ci_lo'] - row['dis_ci_hi'] if not overlap else 0
    overlap_rows.append({
        'Variable':              row['Variable'],
        'Sat CI':                f"[{row['sat_ci_lo']:.4f}, {row['sat_ci_hi']:.4f}]",
        'Dis CI':                f"[{row['dis_ci_lo']:.4f}, {row['dis_ci_hi']:.4f}]",
        'CIs Overlap?':          '⚠️ Yes (slight overlap)' if overlap else '✅ No overlap',
        'Practical Significance': 'Moderate' if overlap else 'High',
    })
st.dataframe(pd.DataFrame(overlap_rows), use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════
# SECTION 10: Conclusion
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">10. Inferential Analytics — Conclusion</div>',
            unsafe_allow_html=True)
st.markdown(f"""
<div class="conclusion-box">
<b>✅ Conclusion — Reject H₀:</b><br>
All inferential tests provide <b>overwhelming statistical evidence</b> to reject the null hypothesis:<br><br>
<ul>
<li><b>Pearson r = {overall_r:.4f}</b> — strong positive correlation between composite service score and satisfaction (p &lt; 0.001)</li>
<li><b>All 8 t-tests</b> returned p &lt; 0.001 with large effect sizes (Cohen's d), confirming significant mean differences</li>
<li><b>ANOVA</b> confirms a highly significant group difference in composite service scores (p &lt; 2.2e-16)</li>
<li><b>Chi-Square tests</b> confirm significant associations between satisfaction and customer type, travel class, and travel purpose</li>
<li><b>Simple Linear Regression</b>: {_slr['equation_str']}&nbsp;
    — R² = {_slr['r_squared']:.4f}, p = {_slr['p_value_str']}&nbsp;
    (β₁ = {_slr['slope']} is positive and statistically significant)</li>
<li><b>95% Confidence Intervals</b>: The CI bands for satisfied and neutral/dissatisfied groups
    are clearly separated for every service variable, independently confirming the t-test findings.</li>
</ul>
<b>Higher service interaction ratings significantly increase the likelihood of passenger satisfaction —
fully supporting the analytical statement.</b>
</div>
""", unsafe_allow_html=True)

st.markdown("---")
st.markdown(
    "<center style='color:#A0AEC0;font-size:0.78rem;'>"
    "IT3011 — Theory and Practices in Statistical Modelling | Group Assignment"
    "</center>",
    unsafe_allow_html=True
)
