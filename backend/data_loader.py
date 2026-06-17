# data_loader.py
# loads train.csv and test.csv, merges them, cleans up, and adds a few new columns we need

import pandas as pd
import numpy as np

# the 8 service rating columns we use throughout the project
SERVICE_VARS = [
    'Inflight wifi service',
    'Ease of Online booking',
    'Online boarding',
    'On-board service',
    'Inflight service',
    'Baggage handling',
    'Checkin service',
    'Cleanliness',
]

# just some label constants so we don't mistype them
SATISFACTION_COL  = 'satisfaction'
SATISFIED_LABEL   = 'satisfied'
DISSAT_LABEL      = 'neutral or dissatisfied'
CUSTOMER_TYPE_COL = 'Customer Type'
LOYAL_LABEL       = 'Loyal Customer'


# reads both csvs and combines them into one dataframe, drops rows with missing values
def load_raw(train_path: str = "train.csv",
             test_path:  str = "test.csv") -> pd.DataFrame:
    train = pd.read_csv(train_path)
    test  = pd.read_csv(test_path)
    df    = pd.concat([train, test], ignore_index=True).dropna()
    return df


# adds the extra columns we need — binary satisfaction, binary loyalty, and composite score
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['satisfaction_binary'] = (df[SATISFACTION_COL] == SATISFIED_LABEL).astype(int)
    df['loyalty_binary']      = (df[CUSTOMER_TYPE_COL] == LOYAL_LABEL).astype(int)
    df['composite_service']   = df[SERVICE_VARS].mean(axis=1)
    return df


# main function — just call this to get the ready-to-use dataframe
def load_data(train_path: str = "train.csv",
              test_path:  str = "test.csv") -> pd.DataFrame:
    df = load_raw(train_path, test_path)
    df = engineer_features(df)
    return df


# quick sanity check — run this file directly to make sure data loads fine
if __name__ == "__main__":
    df = load_data()
    print("Shape         :", df.shape)
    print("Columns       :", list(df.columns))
    print("Satisfied %   :", round(df['satisfaction_binary'].mean() * 100, 2))
    print("Loyal %       :", round(df['loyalty_binary'].mean() * 100, 2))
    print("Composite mean:", round(df['composite_service'].mean(), 4))
    print("\nFirst 3 rows:\n", df.head(3))
