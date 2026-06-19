import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os
from data_loader import load_and_clean_data, merge_duplicates_by_name, create_eligibility_label, prepare_data_for_training

def train_model(X, y, model_type='random_forest'):
    """
    Train a classification model.
    
    Args:
        X: Feature matrix
        y: Target labels
        model_type: Type of model ('random_forest' or 'logistic_regression')
        
    Returns:
        Trained model and scaler
    """
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Select model
    if model_type == 'random_forest':
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
    elif model_type == 'logistic_regression':
        model = LogisticRegression(
            random_state=42,
            max_iter=1000,
            class_weight='balanced'
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Train model
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nModel: {model_type}")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return model, scaler, X_train_scaled, X_test_scaled, y_train, y_test

def save_model(model, scaler, feature_names, model_dir='models'):
    """
    Save trained model and scaler.
    
    Args:
        model: Trained model
        scaler: Fitted scaler
        feature_names: List of feature names
        model_dir: Directory to save models
    """
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    joblib.dump(model, os.path.join(model_dir, 'model.pkl'))
    joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))
    joblib.dump(feature_names, os.path.join(model_dir, 'feature_names.pkl'))
    
    print(f"\nModel saved to {model_dir}/")

def load_model(model_dir='models'):
    """
    Load trained model and scaler.
    
    Args:
        model_dir: Directory containing saved models
        
    Returns:
        model, scaler, feature_names
    """
    model = joblib.load(os.path.join(model_dir, 'model.pkl'))
    scaler = joblib.load(os.path.join(model_dir, 'scaler.pkl'))
    feature_names = joblib.load(os.path.join(model_dir, 'feature_names.pkl'))
    
    return model, scaler, feature_names

def get_feature_importance(model, feature_names):
    """
    Get feature importance from the model.
    
    Args:
        model: Trained model
        feature_names: List of feature names
        
    Returns:
        DataFrame with feature importance
    """
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importance = np.abs(model.coef_[0])
    else:
        print("Model does not have feature importance attribute")
        return None
    
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    }).sort_values('Importance', ascending=False)
    
    return feature_importance

if __name__ == "__main__":
    # Load and prepare data
    file_paths = [
        'meetinglistdetails_2026_05_29_2026_05_29.csv',
        'meetinglistdetails_2026_05_30_2026_05_30.csv'
    ]
    
    print("Loading and cleaning data...")
    cleaned_df = load_and_clean_data(file_paths)
    merged_df = merge_duplicates_by_name(cleaned_df)
    labeled_df = create_eligibility_label(merged_df, min_minutes=60)
    
    print("\nPreparing features...")
    X, y, feature_names = prepare_data_for_training(labeled_df)
    
    print(f"\nFeature shape: {X.shape}")
    print(f"Features: {feature_names}")
    
    # Train model
    print("\nTraining Random Forest model...")
    model, scaler, X_train, X_test, y_train, y_test = train_model(X, y, model_type='random_forest')
    
    # Feature importance
    feature_importance = get_feature_importance(model, feature_names)
    if feature_importance is not None:
        print("\nFeature Importance:")
        print(feature_importance)
    
    # Save model
    save_model(model, scaler, feature_names)
