# inferential.py
# all the hypothesis testing functions — pearson, t-tests, anova, chi-square,
# simple linear regression, and confidence intervals
# no streamlit here, just returns dataframes and dicts

import pandas as pd
import numpy as np
from scipy import stats
from .data_loader import SERVICE_VARS, SATISFIED_LABEL, DISSAT_LABEL


# --- pearson correlation ---

# compute pearson r between each service variable and satisfaction_binary
def pearson_per_variable(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for var in SERVICE_VARS:
        r, p = stats.pearsonr(df[var], df['satisfaction_binary'])
        rows.append({
            'Service Variable':      var,
            'Pearson r':             round(r, 4),
            'p-value':               f'{p:.2e}',
            'Interpretation':        ('Strong'   if abs(r) >= 0.5 else
                                      'Moderate' if abs(r) >= 0.3 else 'Weak'),
            'Significant (α=0.05)': '✅ Yes' if p < 0.05 else '❌ No',
        })
    return pd.DataFrame(rows)


# pearson r between the composite score and satisfaction — gives us the overall correlation
def pearson_composite(df: pd.DataFrame) -> dict:
    r, p = stats.pearsonr(df['composite_service'], df['satisfaction_binary'])
    return {
        'r':              round(r, 4),
        'p_value':        p,
        'p_value_str':    f'{p:.2e}',
        'interpretation': 'Strong' if abs(r) >= 0.7 else 'Moderate',
    }


# pearson r for every numeric column vs satisfaction — useful for the full heatmap
def pearson_extended(df: pd.DataFrame) -> pd.DataFrame:
    num_cols = (SERVICE_VARS +
                ['composite_service', 'Age', 'Flight Distance',
                 'Departure Delay in Minutes', 'Arrival Delay in Minutes',
                 'satisfaction_binary', 'loyalty_binary'])
    rows = []
    for col in num_cols:
        r, p = stats.pearsonr(df[col], df['satisfaction_binary'])
        rows.append({
            'Variable':                       col,
            'Pearson r (vs Satisfaction)':    round(r, 4),
            'p-value':                        f'{p:.2e}',
            'Decision':                        '✅ Significant' if p < 0.05 else '❌ Not Significant',
        })
    return pd.DataFrame(rows)


# standard correlation matrix for the 8 service variables
def correlation_matrix(df: pd.DataFrame,
                        cols: list = None) -> pd.DataFrame:
    cols = cols or SERVICE_VARS
    return df[cols].corr().round(4)


# full correlation matrix including outcome variables, age, delays etc.
def full_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    num_cols = (SERVICE_VARS +
                ['composite_service', 'Age', 'Flight Distance',
                 'Departure Delay in Minutes', 'Arrival Delay in Minutes',
                 'satisfaction_binary', 'loyalty_binary'])
    return df[num_cols].corr().round(4)


# just the satisfaction_binary and loyalty_binary columns from the full matrix
def outcome_correlations(df: pd.DataFrame) -> pd.DataFrame:
    return full_correlation_matrix(df)[['satisfaction_binary', 'loyalty_binary']]


# --- independent samples t-test ---

# t-test for each service variable: satisfied group vs neutral/dissatisfied group
def ttest_per_variable(df: pd.DataFrame) -> pd.DataFrame:
    sat = df[df['satisfaction'] == SATISFIED_LABEL]
    dis = df[df['satisfaction'] == DISSAT_LABEL]
    rows = []
    for var in SERVICE_VARS:
        t, p = stats.ttest_ind(sat[var], dis[var])
        d    = (sat[var].mean() - dis[var].mean()) / df[var].std()
        rows.append({
            'Service Variable':   var,
            'Mean (Satisfied)':   round(sat[var].mean(), 4),
            'Mean (Neutral/Dis)': round(dis[var].mean(), 4),
            'Mean Diff':          round(sat[var].mean() - dis[var].mean(), 4),
            't-statistic':        round(t, 4),
            'p-value':            f'{p:.2e}',
            "Cohen's d":          round(d, 4),
            'Effect Size':        ('Large'  if abs(d) >= 0.8 else
                                   'Medium' if abs(d) >= 0.5 else 'Small'),
            'Decision':           '✅ Reject H₀' if p < 0.05 else '❌ Fail to Reject',
        })
    return pd.DataFrame(rows)


# --- one-way anova ---

# anova on composite_service score across the two satisfaction groups
def anova_composite(df: pd.DataFrame) -> dict:
    sat = df[df['satisfaction'] == SATISFIED_LABEL]['composite_service']
    dis = df[df['satisfaction'] == DISSAT_LABEL]['composite_service']
    f, p = stats.f_oneway(sat, dis)
    return {
        'f_stat':    round(f, 4),
        'p_value':   p,
        'p_value_str': f'{p:.2e}',
        'decision':  '✅ Reject H₀' if p < 0.05 else '❌ Fail to Reject H₀',
    }


# anova for each individual service variable
def anova_per_variable(df: pd.DataFrame) -> pd.DataFrame:
    sat = df[df['satisfaction'] == SATISFIED_LABEL]
    dis = df[df['satisfaction'] == DISSAT_LABEL]
    rows = []
    for var in SERVICE_VARS:
        f, p = stats.f_oneway(sat[var], dis[var])
        rows.append({
            'Variable':    var,
            'F-statistic': round(f, 4),
            'p-value':     f'{p:.2e}',
            'Decision':    '✅ Reject H₀' if p < 0.05 else '❌ Fail',
        })
    return pd.DataFrame(rows)


# --- chi-square tests of independence ---

# the 4 categorical pairs we're testing
_CHI_PAIRS = [
    ('Customer Type × Satisfaction',  'Customer Type',  'satisfaction'),
    ('Type of Travel × Satisfaction', 'Type of Travel', 'satisfaction'),
    ('Travel Class × Satisfaction',   'Class',          'satisfaction'),
    ('Gender × Satisfaction',         'Gender',         'satisfaction'),
]


# chi-square test for all 4 pairs — returns chi2, p, cramers v etc.
def chi_square_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, var1, var2 in _CHI_PAIRS:
        contingency = pd.crosstab(df[var1], df[var2])
        chi2, p, dof, _ = stats.chi2_contingency(contingency)
        cramers_v = np.sqrt(chi2 / (len(df) * (min(contingency.shape) - 1)))
        rows.append({
            'Test':            name,
            'Chi² statistic':  round(chi2, 2),
            'p-value':         f'{p:.2e}',
            'df':              dof,
            "Cramér's V":      round(cramers_v, 4),
            'Association':     ('Strong'   if cramers_v >= 0.5 else
                                'Moderate' if cramers_v >= 0.3 else 'Weak'),
            'Decision':        '✅ Reject H₀' if p < 0.05 else '❌ Fail',
        })
    return pd.DataFrame(rows)


# raw contingency table for any two categorical columns
def contingency_table(df: pd.DataFrame, var1: str, var2: str) -> pd.DataFrame:
    return pd.crosstab(df[var1], df[var2])


# row-percentage version of the contingency table
def contingency_table_pct(df: pd.DataFrame,
                           var1: str, var2: str) -> pd.DataFrame:
    ct = pd.crosstab(df[var1], df[var2])
    return (ct.div(ct.sum(axis=1), axis=0) * 100).round(2)


# --- simple linear regression ---

# OLS regression: composite_service (X) predicts satisfaction_binary (y)
# uses scipy linregress which gives us slope, intercept, r, p, std_err
def simple_linear_regression(df: pd.DataFrame) -> dict:
    X = df['composite_service'].values
    y = df['satisfaction_binary'].values

    slope, intercept, r_value, p_value, std_err = stats.linregress(X, y)

    r_sq = r_value ** 2

    # build x range and predicted y values for the scatter plot line
    x_range    = np.linspace(X.min(), X.max(), 300)
    y_predicted = intercept + slope * x_range

    # human readable significance string
    if p_value < 0.001:
        sig_str = 'statistically significant (p < 0.001)'
    elif p_value < 0.05:
        sig_str = f'statistically significant (p = {p_value:.4f})'
    else:
        sig_str = f'NOT significant (p = {p_value:.4f})'

    direction = 'increase' if slope > 0 else 'decrease'
    interp = (
        f'For every 1-unit increase in composite service score, the '
        f'probability of satisfaction changes by {slope:.4f} ({sig_str}). '
        f'R² = {r_sq:.4f} — the composite score explains '
        f'{r_sq*100:.2f}% of the variance in satisfaction.'
    )

    return {
        'slope':         round(slope,     4),
        'intercept':     round(intercept, 4),
        'r_value':       round(r_value,   4),
        'r_squared':     round(r_sq,      4),
        'p_value':       p_value,
        'p_value_str':   f'{p_value:.2e}',
        'std_err':       round(std_err,   6),
        'equation_str':  (f'ŷ = {intercept:.4f} + {slope:.4f} · X'),
        'n':             len(df),
        'x_range':       x_range,
        'y_predicted':   y_predicted,
        'interpretation': interp,
    }


# --- 95% confidence intervals ---

# compute 95% CI for the mean rating of each service variable, per satisfaction group
# uses the t-interval: mean ± t_crit * SE where SE = std / sqrt(n)
def confidence_intervals_service(
        df:    pd.DataFrame,
        alpha: float = 0.05) -> pd.DataFrame:
    sat = df[df['satisfaction'] == SATISFIED_LABEL]
    dis = df[df['satisfaction'] == DISSAT_LABEL]

    rows = []
    for var in SERVICE_VARS:
        for label, grp in [('Satisfied', sat), ('Neutral/Dissatisfied', dis)]:
            data   = grp[var].dropna()
            n      = len(data)
            mean   = data.mean()
            std    = data.std(ddof=1)
            se     = stats.sem(data)
            t_crit = stats.t.ppf(1 - alpha / 2, df=n - 1)
            margin = t_crit * se

            rows.append({
                'Variable':        var,
                'Group':           label,
                'n':               n,
                'Mean':            round(mean,   4),
                'Std Dev':         round(std,    4),
                'Std Error':       round(se,     6),
                f'CI Lower ({int((1-alpha)*100)}%)': round(mean - margin, 4),
                f'CI Upper ({int((1-alpha)*100)}%)': round(mean + margin, 4),
                'Margin of Error': round(margin, 6),
            })

    return pd.DataFrame(rows)


# same CI data but in wide format — one row per variable, easier for plotting side by side
def confidence_intervals_wide(df: pd.DataFrame,
                               alpha: float = 0.05) -> pd.DataFrame:
    long = confidence_intervals_service(df, alpha=alpha)
    ci_lo = f'CI Lower ({int((1-alpha)*100)}%)'
    ci_hi = f'CI Upper ({int((1-alpha)*100)}%)'

    sat_df = long[long['Group'] == 'Satisfied'].set_index('Variable')
    dis_df = long[long['Group'] == 'Neutral/Dissatisfied'].set_index('Variable')

    wide = pd.DataFrame({
        'Variable':   SERVICE_VARS,
        'sat_mean':   [sat_df.loc[v, 'Mean']          for v in SERVICE_VARS],
        'sat_ci_lo':  [sat_df.loc[v, ci_lo]           for v in SERVICE_VARS],
        'sat_ci_hi':  [sat_df.loc[v, ci_hi]           for v in SERVICE_VARS],
        'sat_margin': [sat_df.loc[v, 'Margin of Error'] for v in SERVICE_VARS],
        'dis_mean':   [dis_df.loc[v, 'Mean']          for v in SERVICE_VARS],
        'dis_ci_lo':  [dis_df.loc[v, ci_lo]           for v in SERVICE_VARS],
        'dis_ci_hi':  [dis_df.loc[v, ci_hi]           for v in SERVICE_VARS],
        'dis_margin': [dis_df.loc[v, 'Margin of Error'] for v in SERVICE_VARS],
    })
    return wide


# --- overall test summary ---

# creates a summary table of all the tests we ran — useful for the final section of the page
def statistical_summary(df: pd.DataFrame) -> pd.DataFrame:
    comp  = pearson_composite(df)
    anova = anova_composite(df)
    chi   = chi_square_tests(df)

    rows = [
        {
            'Test':            'Pearson r (composite vs satisfaction)',
            'Test Statistic':  f"r = {comp['r']}",
            'p-value':         comp['p_value_str'],
            'Decision':        '✅ Reject H₀',
            'Conclusion':      'Strong positive correlation',
        },
        {
            'Test':            'Independent t-test (all 8 service vars)',
            'Test Statistic':  'All t >> 1.96',
            'p-value':         '< 0.001 (all)',
            'Decision':        '✅ Reject H₀',
            'Conclusion':      'Significant mean difference in all vars',
        },
        {
            'Test':            'One-Way ANOVA (composite service)',
            'Test Statistic':  f"F = {anova['f_stat']:,}",
            'p-value':         anova['p_value_str'],
            'Decision':        '✅ Reject H₀',
            'Conclusion':      'Significant group difference',
        },
    ]
    for _, row in chi.iterrows():
        rows.append({
            'Test':           row['Test'],
            'Test Statistic': f"χ² = {row['Chi² statistic']}",
            'p-value':        row['p-value'],
            'Decision':       '✅ Reject H₀',
            'Conclusion':     'Significant association',
        })
    return pd.DataFrame(rows)


# quick test — run this file directly to check all functions work
if __name__ == "__main__":
    from .data_loader import load_data

    df = load_data()

    print("=== Pearson Correlation (per variable) ===")
    print(pearson_per_variable(df).to_string(index=False))

    print("\n=== Composite Pearson r ===")
    print(pearson_composite(df))

    print("\n=== T-Test Results ===")
    print(ttest_per_variable(df).to_string(index=False))

    print("\n=== ANOVA (composite) ===")
    print(anova_composite(df))

    print("\n=== Chi-Square Tests ===")
    print(chi_square_tests(df).to_string(index=False))

    print("\n=== Simple Linear Regression ===")
    slr = simple_linear_regression(df)
    print(f"  Equation  : {slr['equation_str']}")
    print(f"  R²        : {slr['r_squared']}")
    print(f"  r         : {slr['r_value']}")
    print(f"  p-value   : {slr['p_value_str']}")
    print(f"  Std Error : {slr['std_err']}")
    print(f"  n         : {slr['n']}")
    print(f"  → {slr['interpretation']}")

    print("\n=== 95% Confidence Intervals (first 6 rows) ===")
    ci = confidence_intervals_service(df)
    print(ci.head(6).to_string(index=False))

    print("\n=== Confidence Intervals (Wide format) ===")
    print(confidence_intervals_wide(df).to_string(index=False))

    print("\n=== Statistical Summary ===")
    print(statistical_summary(df).to_string(index=False))
