"""
Feature engineering utilities for the Telco Customer Churn dataset.

This module takes the encoded DataFrame produced by
`preprocessing.encode_features` and derives additional features
intended to improve model performance.
"""


def add_derived_features(df):
    """
    Add derived features to the encoded DataFrame.

    Creates the following columns:
        - 'charges_per_tenure': TotalCharges / (tenure + 1).
          Average monthly spend normalized by customer age.
        - 'is_new_customer': 1 if tenure <= 12 months, else 0.
          New customers tend to churn more.
        - 'has_multiple_services': count of subscribed add-on
          services, summed across 'MultipleLines_Yes',
          'OnlineSecurity_Yes', 'OnlineBackup_Yes',
          'DeviceProtection_Yes', 'TechSupport_Yes',
          'StreamingTV_Yes', 'StreamingMovies_Yes' (only columns
          that exist in `df` are included). Customers with more
          services are less likely to churn.
        - 'monthly_to_total_ratio': MonthlyCharges / (TotalCharges + 1).
          A high ratio indicates the customer hasn't been around long.

    Parameters
    ----------
    df : pandas.DataFrame
        Encoded DataFrame as returned by
        `preprocessing.encode_features`. Must contain 'tenure',
        'TotalCharges', and 'MonthlyCharges' columns.

    Returns
    -------
    pandas.DataFrame
        The input DataFrame with the new derived columns added.
    """
    df['charges_per_tenure'] = df['TotalCharges'] / (df['tenure'] + 1)

    df['is_new_customer'] = (df['tenure'] <= 12).astype(int)

    service_cols = [
        'MultipleLines_Yes', 'OnlineSecurity_Yes', 'OnlineBackup_Yes',
        'DeviceProtection_Yes', 'TechSupport_Yes',
        'StreamingTV_Yes', 'StreamingMovies_Yes'
    ]
    existing_service_cols = [col for col in service_cols if col in df.columns]
    df['has_multiple_services'] = df[existing_service_cols].sum(axis=1)

    df['monthly_to_total_ratio'] = df['MonthlyCharges'] / (df['TotalCharges'] + 1)

    return df


def get_feature_names(df, target_col='Churn'):
    """
    Get the list of feature column names, excluding the target.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing both features and the target column.
    target_col : str, default='Churn'
        Name of the target column to exclude from the returned list.

    Returns
    -------
    list of str
        Column names of `df` excluding `target_col`.
    """
    return [col for col in df.columns if col != target_col]
