import pandas as pd
from sklearn.preprocessing import StandardScaler

def clean_data(df):
    """
    Remove missing values or NaN
    """
    if df.empty:
        return df
    
    # Drop rows with NaN in critical columns
    essential_cols = ['temperature', 'vibration', 'voltage']
    # ensure columns exist before dropping
    existing_cols = [col for col in essential_cols if col in df.columns]
    
    clean_df = df.dropna(subset=existing_cols)
    return clean_df

def normalize_features(df):
    """
    Normalize features for better AI model performance
    """
    if df.empty:
        return df, None
        
    scaler = StandardScaler()
    
    features = ['temperature', 'vibration', 'voltage']
    valid_features = [f for f in features if f in df.columns]
    
    if not valid_features:
        return df, None
        
    df_normalized = df.copy()
    df_normalized[valid_features] = scaler.fit_transform(df[valid_features])
    
    return df_normalized, scaler
    
def add_trend_features(df, window=5):
    """
    Add rolling rate-of-change (slope) features for each sensor.
    These help the model detect gradual degradation, not just
    threshold breaches.
    """
    if df.empty:
        return df

    df = df.copy()
    sensors = ['temperature', 'vibration', 'voltage']

    for col in sensors:
        if col in df.columns:
            # Rolling slope: difference between current and 'window' readings ago
            df[f'{col}_slope'] = df[col].diff(periods=window).fillna(0)

    return df


def select_model_features(df):
    """Select feature columns for the ML model, including trend slopes if present."""
    base = ['temperature', 'vibration', 'voltage']
    slope = ['temperature_slope', 'vibration_slope', 'voltage_slope']
    features = base + slope
    valid_features = [f for f in features if f in df.columns]
    return df[valid_features]
