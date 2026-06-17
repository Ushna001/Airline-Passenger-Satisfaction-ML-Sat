# ============================================================
# PAGE 1 — Descriptive Analysis  (Light Theme)
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Matplotlib light style ────────────────────────────────────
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
    page_title="Descriptive Analysis | APS",
    page_icon="📊",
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
    box-shadow: 0 6px 24px rgba(34,197,94,0.18);
    background: linear-gradient(135deg, #059669, #22C55E, #4ADE80);
}
.page-hero-title { font-size: 2rem; font-weight: 800; color: #fff; }
.page-hero-sub   { font-size: 0.92rem; color: rgba(255,255,255,0.88); margin-top: 0.3rem; }

.section-header {
    font-size: 1.15rem; font-weight: 700; color: #1E3A5F;
    border-left: 4px solid #22C55E; padding-left: 12px; margin: 1.8rem 0 0.8rem;
}
.conclusion-box {
    background: #F0FDF4; border-left: 5px solid #22C55E;
    padding: 1rem 1.2rem; border-radius: 8px; color: #166534; margin: 1rem 0;
}
.hypothesis-box {
    background: #EFF6FF; border-left: 5px solid #3B82F6;
    padding: 1rem 1.2rem; border-radius: 8px; color: #1E40AF; margin: 1rem 0;
}
.stat-card {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
    padding: 1rem; box-shadow: 0 2px 8px rgba(0,0,0,0.05); text-align: center;
}
.sidebar-nav-label {
    font-size: 0.68rem; text-transform: uppercase; letter-spacing: 2px;
    color: #A0AEC0 !important; padding: 0.5rem 0 0.2rem;
}
</style>
"""
st.markdown(SHARED_CSS, unsafe_allow_html=True)


def setup_ax(ax, title='', xlabel='', ylabel=''):
    """Apply consistent light-theme styling to a matplotlib axes."""
    ax.set_facecolor(CHART_FACE)
    ax.set_title(title, color=TEXT_COLOR, fontweight='bold', fontsize=10, pad=8)
    if xlabel: ax.set_xlabel(xlabel, color='#4A5568', fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, color='#4A5568', fontsize=9)
    ax.tick_params(colors='#4A5568', labelsize=8)
    for spine in ax.spines.values():
        spine.set_color('#E2E8F0')
    ax.grid(color='#EDF2F7', linewidth=0.7)


def fig_bg(fig):
    fig.patch.set_facecolor(CHART_BG)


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
    <div class="page-hero-title">📊 Descriptive Analysis</div>
    <div class="page-hero-sub">Exploring distributions, central tendency, spread, and service rating patterns
    across the airline passenger satisfaction dataset.</div>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# SECTION 1: Dataset Snapshot
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">1. Dataset Snapshot</div>', unsafe_allow_html=True)

col1, col2 = st.columns([1.3, 0.7])
with col1:
    st.markdown("**First 5 rows of the combined dataset:**")
    st.dataframe(df.head(), use_container_width=True)
with col2:
    st.markdown(f"""
    <div class="stat-card" style="text-align:left;line-height:2.1;color:#4A5568;font-size:0.9rem;">
    📦 <b style="color:#1E3A5F;">Total rows:</b> {len(df):,}<br>
    📋 <b style="color:#1E3A5F;">Total columns:</b> {df.shape[1]}<br>
    ✅ <b style="color:#1E3A5F;">Satisfied:</b> {len(satisfied):,} ({len(satisfied)/len(df)*100:.1f}%)<br>
    😐 <b style="color:#1E3A5F;">Neutral/Dissatisfied:</b> {len(dissatisfied):,} ({len(dissatisfied)/len(df)*100:.1f}%)<br>
    💎 <b style="color:#1E3A5F;">Loyal customers:</b> {df['loyalty_binary'].sum():,} ({df['loyalty_binary'].mean()*100:.1f}%)<br>
    🧳 <b style="color:#1E3A5F;">Disloyal customers:</b> {(df['loyalty_binary']==0).sum():,}
    </div>
    """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# SECTION 2: Satisfaction & Loyalty Distributions
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">2. Satisfaction &amp; Loyalty Distribution</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    fig_bg(fig)
    sat_counts = df['satisfaction'].value_counts()
    colors_sat = [C_GREEN if x == 'satisfied' else C_RED for x in sat_counts.index]

    setup_ax(axes[0], 'Satisfaction Distribution', ylabel='Count')
    bars = axes[0].bar(sat_counts.index, sat_counts.values, color=colors_sat,
                       edgecolor='white', width=0.5)
    for bar, v in zip(bars, sat_counts.values):
        axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+400,
                     f'{v/len(df)*100:.1f}%', ha='center', fontweight='bold',
                     fontsize=9, color=TEXT_COLOR)

    axes[1].set_facecolor(CHART_FACE)
    axes[1].pie(sat_counts.values, labels=sat_counts.index,
                colors=colors_sat, autopct='%1.1f%%', startangle=140,
                textprops={'fontsize': 9, 'color': TEXT_COLOR},
                wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})
    axes[1].set_title('Satisfaction Share', color=TEXT_COLOR, fontweight='bold', fontsize=10)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

with col2:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    fig_bg(fig)
    loyalty_counts = df['Customer Type'].value_counts()
    colors_loy = [C_BLUE if x == 'Loyal Customer' else C_ORANGE for x in loyalty_counts.index]

    setup_ax(axes[0], 'Customer Loyalty Distribution', ylabel='Count')
    bars2 = axes[0].bar(loyalty_counts.index, loyalty_counts.values, color=colors_loy,
                        edgecolor='white', width=0.5)
    for bar, v in zip(bars2, loyalty_counts.values):
        axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+400,
                     f'{v/len(df)*100:.1f}%', ha='center', fontweight='bold',
                     fontsize=9, color=TEXT_COLOR)

    axes[1].set_facecolor(CHART_FACE)
    axes[1].pie(loyalty_counts.values, labels=loyalty_counts.index,
                colors=colors_loy, autopct='%1.1f%%', startangle=140,
                textprops={'fontsize': 9, 'color': TEXT_COLOR},
                wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})
    axes[1].set_title('Loyalty Share', color=TEXT_COLOR, fontweight='bold', fontsize=10)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ════════════════════════════════════════════════════════════
# SECTION 3: Age & Flight Distance
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">3. Age &amp; Flight Distance Distribution</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    fig, ax = plt.subplots(figsize=(7, 4))
    fig_bg(fig)
    setup_ax(ax, 'Age Distribution', 'Age', 'Frequency')
    ax.hist(df['Age'], bins=30, color=C_BLUE, edgecolor='white', alpha=0.85)
    ax.axvline(df['Age'].mean(),   color=C_ORANGE, lw=2, ls='--', label=f"Mean = {df['Age'].mean():.1f}")
    ax.axvline(df['Age'].median(), color=C_RED,    lw=2, ls=':',  label=f"Median = {df['Age'].median():.1f}")
    ax.legend(fontsize=8)
    plt.tight_layout(); st.pyplot(fig); plt.close()

with col2:
    fig, ax = plt.subplots(figsize=(7, 4))
    fig_bg(fig)
    setup_ax(ax, 'Flight Distance Distribution', 'Distance (km)', 'Frequency')
    ax.hist(df['Flight Distance'], bins=40, color=C_PURPLE, edgecolor='white', alpha=0.85)
    ax.axvline(df['Flight Distance'].mean(),   color=C_ORANGE, lw=2, ls='--',
               label=f"Mean = {df['Flight Distance'].mean():.0f}")
    ax.axvline(df['Flight Distance'].median(), color=C_RED,    lw=2, ls=':',
               label=f"Median = {df['Flight Distance'].median():.0f}")
    ax.legend(fontsize=8)
    plt.tight_layout(); st.pyplot(fig); plt.close()

col1, col2 = st.columns(2)
with col1:
    fig, ax = plt.subplots(figsize=(7, 4))
    fig_bg(fig)
    setup_ax(ax, 'Age Distribution by Satisfaction', 'Age', 'Frequency')
    ax.hist(satisfied['Age'],    bins=30, alpha=0.7, color=C_GREEN, label='Satisfied')
    ax.hist(dissatisfied['Age'], bins=30, alpha=0.7, color=C_RED,   label='Neutral/Dissatisfied')
    ax.legend(fontsize=8)
    plt.tight_layout(); st.pyplot(fig); plt.close()

with col2:
    fig, ax = plt.subplots(figsize=(7, 4))
    fig_bg(fig)
    setup_ax(ax, 'Satisfaction by Travel Class', 'Class', 'Count')
    class_counts = df.groupby(['Class', 'satisfaction']).size().unstack()
    class_counts.plot(kind='bar', ax=ax, color=[C_RED, C_GREEN], edgecolor='white', width=0.6)
    ax.legend(['Neutral/Dissatisfied', 'Satisfied'], fontsize=8)
    ax.tick_params(rotation=0)
    plt.tight_layout(); st.pyplot(fig); plt.close()

# ════════════════════════════════════════════════════════════
# SECTION 4: Travel Type & Gender
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">4. Travel Type &amp; Gender Distribution</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    fig, ax = plt.subplots(figsize=(7, 4))
    fig_bg(fig)
    setup_ax(ax, 'Satisfaction by Travel Type', 'Type of Travel', 'Count')
    travel_counts = df.groupby(['Type of Travel', 'satisfaction']).size().unstack()
    travel_counts.plot(kind='bar', ax=ax, color=[C_RED, C_GREEN], edgecolor='white', width=0.6)
    ax.legend(['Neutral/Dissatisfied', 'Satisfied'], fontsize=8)
    ax.tick_params(rotation=0)
    plt.tight_layout(); st.pyplot(fig); plt.close()

with col2:
    fig, ax = plt.subplots(figsize=(7, 4))
    fig_bg(fig)
    setup_ax(ax, 'Satisfaction by Gender', 'Gender', 'Count')
    gender_counts = df.groupby(['Gender', 'satisfaction']).size().unstack()
    gender_counts.plot(kind='bar', ax=ax, color=[C_RED, C_GREEN], edgecolor='white', width=0.6)
    ax.legend(['Neutral/Dissatisfied', 'Satisfied'], fontsize=8)
    ax.tick_params(rotation=0)
    plt.tight_layout(); st.pyplot(fig); plt.close()

# ════════════════════════════════════════════════════════════
# SECTION 5: Mean Service Ratings
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">5. Mean Service Ratings by Satisfaction Group</div>', unsafe_allow_html=True)

service_means = df.groupby('satisfaction')[service_vars].mean()

fig, ax = plt.subplots(figsize=(13, 5))
fig_bg(fig)
setup_ax(ax, 'Mean Service Ratings by Satisfaction Group', ylabel='Mean Rating (1–5)')
x     = np.arange(len(service_vars))
width = 0.35
b1 = ax.bar(x - width/2, service_means.loc['satisfied'],
            width, label='Satisfied', color=C_GREEN, edgecolor='white', linewidth=0.5)
b2 = ax.bar(x + width/2, service_means.loc['neutral or dissatisfied'],
            width, label='Neutral/Dissatisfied', color=C_RED, edgecolor='white', linewidth=0.5)
for bar in b1:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.04,
            f'{bar.get_height():.2f}', ha='center', fontsize=7, color=TEXT_COLOR)
for bar in b2:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.04,
            f'{bar.get_height():.2f}', ha='center', fontsize=7, color=TEXT_COLOR)
ax.set_xticks(x)
ax.set_xticklabels([v.replace(' ', '\n') for v in service_vars], fontsize=8, color='#4A5568')
ax.set_ylim(0, 5.5)
ax.legend(fontsize=9)
plt.tight_layout(); st.pyplot(fig); plt.close()

st.markdown("**Mean ratings table (satisfied vs neutral/dissatisfied):**")
st.dataframe(service_means.T.rename(columns={
    'satisfied': 'Satisfied (Mean)',
    'neutral or dissatisfied': 'Neutral/Dissatisfied (Mean)'
}).round(3), use_container_width=True)

# ════════════════════════════════════════════════════════════
# SECTION 6: Rating Frequency Distribution (all 8 vars)
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">6. Service Rating Frequency Distribution (All Variables)</div>', unsafe_allow_html=True)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig_bg(fig)
axes = axes.flatten()
for i, var in enumerate(service_vars):
    ax = axes[i]
    setup_ax(ax, var)
    rating_vals = sorted(df[var].unique())
    sat_c = satisfied[var].value_counts().reindex(rating_vals, fill_value=0)
    dis_c = dissatisfied[var].value_counts().reindex(rating_vals, fill_value=0)
    xv = np.arange(len(rating_vals))
    ax.bar(xv - 0.2, sat_c.values, 0.38, label='Satisfied',   color=C_GREEN, alpha=0.88)
    ax.bar(xv + 0.2, dis_c.values, 0.38, label='Neutral/Dis', color=C_RED,   alpha=0.88)
    ax.set_xticks(xv)
    ax.set_xticklabels(rating_vals, fontsize=8)
    if i == 0:
        ax.legend(fontsize=7)
fig.suptitle('Rating Distribution by Satisfaction Group — All Service Variables',
             color=TEXT_COLOR, fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout(); st.pyplot(fig); plt.close()

# ════════════════════════════════════════════════════════════
# SECTION 7: Composite Service Score
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">7. Composite Service Score Distribution</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    fig, ax = plt.subplots(figsize=(7, 4))
    fig_bg(fig)
    setup_ax(ax, 'Composite Service Score Distribution',
             'Composite Score (mean of 8 ratings)', 'Frequency')
    ax.hist(satisfied['composite_service'],    bins=40, alpha=0.7,
            color=C_GREEN, label='Satisfied')
    ax.hist(dissatisfied['composite_service'], bins=40, alpha=0.7,
            color=C_RED, label='Neutral/Dissatisfied')
    ax.legend(fontsize=8)
    plt.tight_layout(); st.pyplot(fig); plt.close()

with col2:
    comp_stats = pd.DataFrame({
        'Group': ['Satisfied', 'Neutral/Dissatisfied', 'Overall'],
        'Mean':   [satisfied['composite_service'].mean(),
                   dissatisfied['composite_service'].mean(),
                   df['composite_service'].mean()],
        'Median': [satisfied['composite_service'].median(),
                   dissatisfied['composite_service'].median(),
                   df['composite_service'].median()],
        'Std Dev': [satisfied['composite_service'].std(),
                    dissatisfied['composite_service'].std(),
                    df['composite_service'].std()],
        'Min':    [satisfied['composite_service'].min(),
                   dissatisfied['composite_service'].min(),
                   df['composite_service'].min()],
        'Max':    [satisfied['composite_service'].max(),
                   dissatisfied['composite_service'].max(),
                   df['composite_service'].max()],
    }).round(3)
    st.markdown("**Composite Service Score Statistics:**")
    st.dataframe(comp_stats, use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════
# SECTION 8: Boxplot Explorer
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">8. Boxplot Explorer — By Service Variable</div>', unsafe_allow_html=True)

selected_var = st.selectbox("Select a service variable to compare across satisfaction groups:", service_vars)

col1, col2 = st.columns([1.2, 0.8])
with col1:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig_bg(fig)
    setup_ax(ax, f'{selected_var}\nby Satisfaction Group', ylabel='Rating (1–5)')
    bp = ax.boxplot(
        [dissatisfied[selected_var], satisfied[selected_var]],
        labels=['Neutral/Dissatisfied', 'Satisfied'],
        patch_artist=True,
        medianprops=dict(color=C_ORANGE, linewidth=2.5),
        whiskerprops=dict(color='#4A5568'),
        capprops=dict(color='#4A5568'),
        flierprops=dict(markerfacecolor=C_RED, marker='o', markersize=3, alpha=0.4)
    )
    for patch, color in zip(bp['boxes'], [C_RED, C_GREEN]):
        patch.set_facecolor(color)
        patch.set_alpha(0.3)
    plt.tight_layout(); st.pyplot(fig); plt.close()

with col2:
    st.markdown(f"**{selected_var} — Group Statistics:**")
    grp = df.groupby('satisfaction')[selected_var].describe().round(3)
    st.dataframe(grp, use_container_width=True)

# Violin plots
st.markdown("**Violin plots — all 8 service variables:**")
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig_bg(fig)
axes = axes.flatten()
for i, var in enumerate(service_vars):
    ax = axes[i]
    setup_ax(ax, var)
    parts = ax.violinplot(
        [dissatisfied[var], satisfied[var]],
        positions=[0, 1], showmedians=True)
    for j, pc in enumerate(parts['bodies']):
        pc.set_facecolor([C_RED, C_GREEN][j])
        pc.set_alpha(0.45)
    parts['cmedians'].set_color(C_ORANGE)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Dis.', 'Sat.'], fontsize=8)
fig.suptitle('Violin Plots — Service Ratings by Satisfaction Group',
             color=TEXT_COLOR, fontsize=13, fontweight='bold')
plt.tight_layout(); st.pyplot(fig); plt.close()

# ════════════════════════════════════════════════════════════
# SECTION 9: Summary Statistics
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">9. Summary Statistics — All Service Variables</div>', unsafe_allow_html=True)
st.dataframe(df[service_vars].describe().round(3), use_container_width=True)

st.markdown("**Satisfied group:**")
st.dataframe(satisfied[service_vars].describe().round(3), use_container_width=True)

st.markdown("**Neutral/Dissatisfied group:**")
st.dataframe(dissatisfied[service_vars].describe().round(3), use_container_width=True)

# ════════════════════════════════════════════════════════════
# SECTION 10: Delay Analysis
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">10. Departure &amp; Arrival Delay Analysis</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    fig, ax = plt.subplots(figsize=(7, 4))
    fig_bg(fig)
    setup_ax(ax, 'Departure Delay Distribution (0–200 min)', 'Minutes', 'Frequency')
    delay = df['Departure Delay in Minutes'].clip(0, 200)
    ax.hist(delay[df['satisfaction']=='satisfied'],               bins=40, alpha=0.7,
            color=C_GREEN, label='Satisfied')
    ax.hist(delay[df['satisfaction']=='neutral or dissatisfied'], bins=40, alpha=0.7,
            color=C_RED, label='Neutral/Dissatisfied')
    ax.legend(fontsize=8)
    plt.tight_layout(); st.pyplot(fig); plt.close()

with col2:
    delay_summary = pd.DataFrame({
        'Metric': [
            'Mean Departure Delay (Satisfied)', 'Mean Departure Delay (Neutral/Dis)',
            'Mean Arrival Delay (Satisfied)',   'Mean Arrival Delay (Neutral/Dis)'
        ],
        'Value (min)': [
            satisfied['Departure Delay in Minutes'].mean(),
            dissatisfied['Departure Delay in Minutes'].mean(),
            satisfied['Arrival Delay in Minutes'].mean(),
            dissatisfied['Arrival Delay in Minutes'].mean(),
        ]
    }).round(2)
    st.markdown("**Delay Statistics by Satisfaction Group:**")
    st.dataframe(delay_summary, use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════
# SECTION 11: Conclusion
# ════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">11. Descriptive Analytics — Conclusion</div>', unsafe_allow_html=True)
st.markdown("""
<div class="conclusion-box">
<b>✅ Key Descriptive Findings:</b>
<ul>
<li>The dataset contains <b>129,880+ observations</b> (~56% neutral/dissatisfied, ~44% satisfied).</li>
<li><b>Loyal customers</b> make up ~82% of the dataset and tend to report higher satisfaction.</li>
<li>Satisfied passengers consistently rate <b>all 8 service dimensions higher</b> — the gap is especially pronounced
for <i>Online boarding</i>, <i>Inflight wifi service</i>, and <i>On-board service</i>.</li>
<li><b>Business class</b> passengers are overwhelmingly more likely to be satisfied than Economy travelers.</li>
<li><b>Business travel</b> is associated with much higher satisfaction rates compared to personal travel.</li>
<li>The <b>composite service score</b> distribution clearly separates into two clusters by satisfaction group.</li>
</ul>
</div>
""", unsafe_allow_html=True)

st.markdown("---")
st.markdown(
    "<center style='color:#A0AEC0;font-size:0.78rem;'>"
    "IT3011 — Theory and Practices in Statistical Modelling | Group Assignment"
    "</center>",
    unsafe_allow_html=True
)
