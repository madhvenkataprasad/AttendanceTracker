"""
Main script to orchestrate the certificate eligibility prediction pipeline.
This script combines attendance data, trains an ML model, and provides prediction capabilities.
"""

import argparse
import sys
from data_loader import load_and_clean_data, merge_duplicates_by_name, create_eligibility_label, prepare_data_for_training
from train_model import train_model, save_model, get_feature_importance
from test_model import interactive_prediction, batch_prediction

def main():
    parser = argparse.ArgumentParser(description='Certificate Eligibility Prediction System')
    parser.add_argument('--mode', choices=['train', 'predict', 'batch'], default='train',
                        help='Mode: train (train model), predict (interactive), batch (batch prediction)')
    parser.add_argument('--files', nargs='+', 
                        default=['meetinglistdetails_2026_05_29_2026_05_29.csv', 
                                'meetinglistdetails_2026_05_30_2026_05_30.csv'],
                        help='CSV files to process')
    parser.add_argument('--min-minutes', type=int, default=60,
                        help='Minimum minutes required for certificate eligibility (default: 60)')
    parser.add_argument('--model-type', choices=['random_forest', 'logistic_regression'], 
                        default='random_forest',
                        help='Type of ML model to train')
    parser.add_argument('--batch-csv', type=str,
                        help='CSV file for batch prediction')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        print("=" * 60)
        print("TRAINING MODE")
        print("=" * 60)
        
        # Load and clean data
        print("\nStep 1: Loading and cleaning data...")
        cleaned_df = load_and_clean_data(args.files)
        
        # Merge duplicates
        print("\nStep 2: Merging duplicate entries by name...")
        merged_df = merge_duplicates_by_name(cleaned_df)
        
        # Create eligibility labels
        print(f"\nStep 3: Creating eligibility labels (min {args.min_minutes} minutes)...")
        labeled_df = create_eligibility_label(merged_df, min_minutes=args.min_minutes)
        
        # Prepare features
        print("\nStep 4: Preparing features for ML model...")
        X, y, feature_names = prepare_data_for_training(labeled_df)
        
        print(f"\nDataset shape: {X.shape}")
        print(f"Features: {feature_names}")
        print(f"Eligible students: {y.sum()}/{len(y)}")
        
        # Train model
        print(f"\nStep 5: Training {args.model_type} model...")
        model, scaler, X_train, X_test, y_train, y_test = train_model(
            X, y, model_type=args.model_type
        )
        
        # Feature importance
        feature_importance = get_feature_importance(model, feature_names)
        if feature_importance is not None:
            print("\nFeature Importance:")
            print(feature_importance.to_string(index=False))
        
        # Save model
        print("\nStep 6: Saving trained model...")
        save_model(model, scaler, feature_names)
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETED SUCCESSFULLY")
        print("=" * 60)
        
    elif args.mode == 'predict':
        print("=" * 60)
        print("INTERACTIVE PREDICTION MODE")
        print("=" * 60)
        interactive_prediction()
        
    elif args.mode == 'batch':
        print("=" * 60)
        print("BATCH PREDICTION MODE")
        print("=" * 60)
        
        if not args.batch_csv:
            print("Error: --batch-csv argument is required for batch mode")
            sys.exit(1)
        
        batch_prediction(args.batch_csv)

if __name__ == "__main__":
    main()
