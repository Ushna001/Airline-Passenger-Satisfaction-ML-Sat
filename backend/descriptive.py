# descriptive.py
# all the basic descriptive stats — counts, means, summary tables, delays etc.
# no streamlit here, just returns dataframes and dicts for the page to use

import pandas as pd
import numpy as np
from .data_loader import SERVICE_VARS, SATISFIED_LABEL, DISSAT_LABEL


# --- counts and distributions ---

# value counts for the satisfaction column
def satisfaction_counts(df: pd.DataFrame) -> pd.Series:
    return df['satisfaction'].value_counts()


# value counts for customer type (loyal vs disloyal)
def loyalty_counts(df: pd.DataFrame) -> pd.Series:
    return df['Customer Type'].value_counts()


# crosstab of travel class vs satisfaction
def class_satisfaction_counts(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(['Class', 'satisfaction']).size().unstack(fill_value=0)


# crosstab of travel type vs satisfaction
def travel_type_satisfaction_counts(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(['Type of Travel', 'satisfaction']).size().unstack(fill_value=0)


# crosstab of gender vs satisfaction
def gender_satisfaction_counts(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(['Gender', 'satisfaction']).size().unstack(fill_value=0)


# --- high-level dataset info ---

# returns a dict with total rows, satisfied count/%, disloyal count etc.
def dataset_snapshot(df: pd.DataFrame) -> dict:
    n    = len(df)
    n_sat = (df['satisfaction'] == SATISFIED_LABEL).sum()
    n_dis = (df['satisfaction'] == DISSAT_LABEL).sum()
    n_loy = df['loyalty_binary'].sum()
    return {
        'total_rows':       n,
        'total_cols':       df.shape[1],
        'n_satisfied':      int(n_sat),
        'pct_satisfied':    round(n_sat / n * 100, 1),
        'n_dissatisfied':   int(n_dis),
        'pct_dissatisfied': round(n_dis / n * 100, 1),
        'n_loyal':          int(n_loy),
        'pct_loyal':        round(n_loy / n * 100, 1),
        'n_disloyal':       int(n - n_loy),
    }


# --- summary statistics ---

# standard describe() for the service rating columns
def summary_statistics(df: pd.DataFrame,
                        cols: list = None) -> pd.DataFrame:
    cols = cols or SERVICE_VARS
    return df[cols].describe().round(4)


# describe() split by satisfaction group — returns dict with 'satisfied' and 'dissatisfied' keys
def summary_by_group(df: pd.DataFrame,
                     cols: list = None) -> dict:
    cols = cols or SERVICE_VARS
    sat  = df[df['satisfaction'] == SATISFIED_LABEL]
    dis  = df[df['satisfaction'] == DISSAT_LABEL]
    return {
        'satisfied':    sat[cols].describe().round(4),
        'dissatisfied': dis[cols].describe().round(4),
    }


# mean rating for each service variable, grouped by satisfied vs not
def mean_service_ratings_by_group(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby('satisfaction')[SERVICE_VARS].mean().round(4)


# mean, median, std, min, max of composite_service for each group + overall
def composite_service_stats(df: pd.DataFrame) -> pd.DataFrame:
    sat = df[df['satisfaction'] == SATISFIED_LABEL]['composite_service']
    dis = df[df['satisfaction'] == DISSAT_LABEL]['composite_service']
    ov  = df['composite_service']

    rows = []
    for label, series in [('Satisfied', sat), ('Neutral/Dissatisfied', dis), ('Overall', ov)]:
        rows.append({
            'Group':   label,
            'Mean':    round(series.mean(),   4),
            'Median':  round(series.median(), 4),
            'Std Dev': round(series.std(),    4),
            'Min':     round(series.min(),    4),
            'Max':     round(series.max(),    4),
        })
    return pd.DataFrame(rows)


# --- age and flight distance ---

# basic stats for age column
def age_stats(df: pd.DataFrame) -> dict:
    return {
        'mean':   round(df['Age'].mean(),   2),
        'median': round(df['Age'].median(), 2),
        'std':    round(df['Age'].std(),    2),
        'min':    int(df['Age'].min()),
        'max':    int(df['Age'].max()),
    }


# basic stats for flight distance column
def distance_stats(df: pd.DataFrame) -> dict:
    return {
        'mean':   round(df['Flight Distance'].mean(),   2),
        'median': round(df['Flight Distance'].median(), 2),
        'std':    round(df['Flight Distance'].std(),    2),
        'min':    int(df['Flight Distance'].min()),
        'max':    int(df['Flight Distance'].max()),
    }


# --- delay analysis ---

# mean departure and arrival delays per satisfaction group
def delay_stats(df: pd.DataFrame) -> pd.DataFrame:
    sat = df[df['satisfaction'] == SATISFIED_LABEL]
    dis = df[df['satisfaction'] == DISSAT_LABEL]
    rows = [
        ('Mean Departure Delay (Satisfied)',      round(sat['Departure Delay in Minutes'].mean(), 2)),
        ('Mean Departure Delay (Neutral/Dis)',    round(dis['Departure Delay in Minutes'].mean(), 2)),
        ('Mean Arrival Delay (Satisfied)',        round(sat['Arrival Delay in Minutes'].mean(),   2)),
        ('Mean Arrival Delay (Neutral/Dis)',      round(dis['Arrival Delay in Minutes'].mean(),   2)),
    ]
    return pd.DataFrame(rows, columns=['Metric', 'Value (min)'])


# --- rating frequency ---

# for a single service variable, how many satisfied vs dissatisfied gave each rating (1-5)
def rating_frequency_by_group(df: pd.DataFrame,
                               var: str) -> pd.DataFrame:
    sat = df[df['satisfaction'] == SATISFIED_LABEL]
    dis = df[df['satisfaction'] == DISSAT_LABEL]
    ratings = sorted(df[var].unique())
    sat_c   = sat[var].value_counts().reindex(ratings, fill_value=0)
    dis_c   = dis[var].value_counts().reindex(ratings, fill_value=0)
    return pd.DataFrame({
        'Rating':       ratings,
        'Satisfied':    sat_c.values,
        'Dissatisfied': dis_c.values,
    })


# quick test — run directly to check everything works
if __name__ == "__main__":
    from .data_loader import load_data
    df = load_data()

    print("=== Dataset Snapshot ===")
    for k, v in dataset_snapshot(df).items():
        print(f"  {k}: {v}")

    print("\n=== Mean Service Ratings by Group ===")
    print(mean_service_ratings_by_group(df))

    print("\n=== Composite Service Stats ===")
    print(composite_service_stats(df))

    print("\n=== Delay Stats ===")
    print(delay_stats(df))
