"""
Preprocessing utilities for the Telco Customer Churn dataset.

This module provides functions to load the raw dataset, clean it,
encode categorical features into a numeric format suitable for
machine learning models, and split it into train/test sets.
"""

import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(filepath):
    """
    Load and clean the raw Telco Customer Churn dataset.

    Performs the following cleaning steps:
        - Reads the CSV file into a pandas DataFrame.
        - Converts the 'TotalCharges' column to numeric, coercing
          blank/invalid strings to NaN.
        - Drops rows where 'TotalCharges' is NaN (~11 rows in the
          original dataset).
        - Converts the 'Churn' column from 'Yes'/'No' strings to
          integer values 1/0.

    Parameters
    ----------
    filepath : str
        Path to the raw CSV file (e.g.
        'data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv').

    Returns
    -------
    pandas.DataFrame
        A cleaned DataFrame with numeric 'TotalCharges' and
        'Churn' columns, and no missing values in 'TotalCharges'.
    """
    df = pd.read_csv(filepath)

    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna(subset=['TotalCharges'])

    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0}).astype(int)

    return df


def encode_features(df):
    """
    Encode categorical features into a numeric format.

    Performs the following transformations:
        - Drops the 'customerID' column (not predictive).
        - Encodes binary Yes/No columns ('Partner', 'Dependents',
          'PhoneService', 'PaperlessBilling', 'Churn') as 1/0.
        - Encodes 'gender' as Male=1, Female=0.
        - One-hot encodes multi-class categorical columns
          ('MultipleLines', 'InternetService', 'OnlineSecurity',
          'OnlineBackup', 'DeviceProtection', 'TechSupport',
          'StreamingTV', 'StreamingMovies', 'Contract',
          'PaymentMethod') using pandas.get_dummies with
          drop_first=True to avoid multicollinearity.

    Parameters
    ----------
    df : pandas.DataFrame
        Cleaned DataFrame as returned by `load_data`.

    Returns
    -------
    pandas.DataFrame
        DataFrame with all categorical columns encoded as
        numeric values, ready for model training.
    """
    df = df.drop(columns=['customerID'])

    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    for col in binary_cols:
        if df[col].dtype == object:
            df[col] = df[col].map({'Yes': 1, 'No': 0})
        df[col] = df[col].astype(int)

    df['gender'] = df['gender'].map({'Male': 1, 'Female': 0}).astype(int)

    multi_class_cols = [
        'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
        'Contract', 'PaymentMethod'
    ]
    df = pd.get_dummies(df, columns=multi_class_cols, drop_first=True)

    return df


def split_data(df, target_col='Churn', test_size=0.2, random_state=42):
    """
    Split an encoded DataFrame into train and test sets.

    Parameters
    ----------
    df : pandas.DataFrame
        Encoded DataFrame as returned by `encode_features`.
    target_col : str, default='Churn'
        Name of the column to use as the prediction target.
    test_size : float, default=0.2
        Proportion of the dataset to include in the test split.
    random_state : int, default=42
        Seed used by the random number generator for reproducibility.

    Returns
    -------
    X_train : pandas.DataFrame
        Training feature set.
    X_test : pandas.DataFrame
        Test feature set.
    y_train : pandas.Series
        Training target values.
    y_test : pandas.Series
        Test target values.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test
