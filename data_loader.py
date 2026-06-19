import pandas as pd
import numpy as np
from datetime import datetime
import re

def load_and_clean_data(file_paths):
    """
    Load and clean attendance data from multiple CSV files.
    
    Args:
        file_paths: List of CSV file paths
        
    Returns:
        Combined and cleaned DataFrame
    """
    all_data = []
    
    for file_path in file_paths:
        try:
            df = pd.read_csv(file_path)
            all_data.append(df)
            print(f"Loaded {file_path}: {len(df)} rows")
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
    
    if not all_data:
        raise ValueError("No data loaded from any file")
    
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"Combined data: {len(combined_df)} rows")
    
    cleaned_df = clean_data(combined_df)
    
    return cleaned_df

def clean_data(df):
    """
    Clean the attendance data.
    
    Args:
        df: Raw DataFrame
        
    Returns:
        Cleaned DataFrame
    """
    # Remove completely empty rows
    df = df.dropna(how='all')
    
    # Remove rows where Name is missing
    df = df.dropna(subset=['Name (original name)'])
    
    # Clean names - remove extra spaces, special characters
    df['Name (original name)'] = df['Name (original name)'].str.strip()
    
    # Remove host entries (optional - based on requirement)
    # df = df[~df['Name (original name)'].str.contains('(Host)', case=False, na=False)]
    
    # Clean email column
    if 'Email' in df.columns:
        df['Email'] = df['Email'].str.strip().str.lower()
    
    # Convert duration to numeric
    if 'Duration (minutes)' in df.columns:
        df['Duration (minutes)'] = pd.to_numeric(df['Duration (minutes)'], errors='coerce')
        df['Duration (minutes)'] = df['Duration (minutes)'].fillna(0)
    
    # Convert join/leave times to datetime
    if 'Join time' in df.columns:
        df['Join time'] = pd.to_datetime(df['Join time'], errors='coerce')
    if 'Leave time' in df.columns:
        df['Leave time'] = pd.to_datetime(df['Leave time'], errors='coerce')
    
    print(f"After cleaning: {len(df)} rows")
    
    return df

def merge_duplicates_by_name(df):
    """
    Merge duplicate entries based on student name and aggregate their durations.
    
    Args:
        df: Cleaned DataFrame
        
    Returns:
        DataFrame with merged duplicates
    """
    # Group by name and aggregate
    grouped = df.groupby('Name (original name)').agg({
        'Email': 'first',
        'Duration (minutes)': 'sum',
        'Join time': 'min',
        'Leave time': 'max',
        'Guest': 'first',
        'Topic': lambda x: ', '.join(x.unique()),
        'Start time': 'first',
        'End time': 'first'
    }).reset_index()
    
    # Rename columns for clarity
    grouped = grouped.rename(columns={
        'Duration (minutes)': 'Total Duration (minutes)',
        'Name (original name)': 'Name'
    })
    
    # Add count of sessions
    session_counts = df.groupby('Name (original name)').size().reset_index(name='Session Count')
    grouped = grouped.merge(session_counts, left_on='Name', right_on='Name (original name)', how='left')
    grouped = grouped.drop('Name (original name)', axis=1)
    
    print(f"After merging duplicates: {len(grouped)} unique students")
    
    return grouped

def create_eligibility_label(df, min_minutes=60):
    """
    Create eligibility label for certificate based on total attendance duration.
    
    Args:
        df: DataFrame with merged duplicates
        min_minutes: Minimum minutes required for eligibility (default: 60)
        
    Returns:
        DataFrame with eligibility label
    """
    df['Eligible'] = (df['Total Duration (minutes)'] >= min_minutes).astype(int)
    
    eligible_count = df['Eligible'].sum()
    total_count = len(df)
    print(f"Eligible students: {eligible_count}/{total_count} ({eligible_count/total_count*100:.1f}%)")
    
    return df

def extract_features(df):
    """
    Extract features for ML model.
    
    Args:
        df: DataFrame with merged duplicates
        
    Returns:
        DataFrame with features
    """
    features = pd.DataFrame()
    
    # Basic features
    features['Total Duration (minutes)'] = df['Total Duration (minutes)']
    features['Session Count'] = df['Session Count']
    
    # Average duration per session
    features['Avg Duration per Session'] = df['Total Duration (minutes)'] / df['Session Count']
    
    # Guest status (encoded)
    features['Is Guest'] = (df['Guest'] == 'Yes').astype(int)
    
    # Time-based features
    if 'Join time' in df.columns:
        features['Join Hour'] = df['Join time'].dt.hour.fillna(0)
        features['Join Day'] = df['Join time'].dt.dayofweek.fillna(0)
    
    # Email domain feature (if email exists)
    if 'Email' in df.columns:
        features['Has Email'] = df['Email'].notna().astype(int)
    
    return features

def prepare_data_for_training(df):
    """
    Prepare final dataset for ML training.
    
    Args:
        df: DataFrame with merged duplicates and eligibility label
        
    Returns:
        X (features), y (labels), and feature names
    """
    features_df = extract_features(df)
    
    # Handle any remaining NaN values
    features_df = features_df.fillna(0)
    
    X = features_df.values
    y = df['Eligible'].values if 'Eligible' in df.columns else None
    
    feature_names = features_df.columns.tolist()
    
    return X, y, feature_names

if __name__ == "__main__":
    # Test the module
    file_paths = [
        'meetinglistdetails_2026_05_29_2026_05_29.csv',
        'meetinglistdetails_2026_05_30_2026_05_30.csv'
    ]
    
    cleaned_df = load_and_clean_data(file_paths)
    merged_df = merge_duplicates_by_name(cleaned_df)
    labeled_df = create_eligibility_label(merged_df, min_minutes=60)
    
    print("\nSample of prepared data:")
    print(labeled_df[['Name', 'Total Duration (minutes)', 'Session Count', 'Eligible']].head(10))
