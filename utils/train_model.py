"""
Model Training Script

Standalone script for training and evaluating ML models on collected activity data.
"""

import sys
import os
import argparse
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from smart_break_reminder.activity_monitor import ActivityData
from smart_break_reminder.feature_engineer import FeatureEngineer
from smart_break_reminder.ml_model import BreakPredictor
import json

def load_data(file_path: str) -> list:
    """Load activity data from JSON file"""
    if not os.path.exists(file_path):
        print(f"Data file not found: {file_path}")
        return []
    
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
        return [ActivityData(**item) for item in data]
    except Exception as e:
        print(f"Error loading data: {e}")
        return []

def train_model(model_type: str, data_file: str, output_dir: str, 
                hyperparameter_tuning: bool = False) -> None:
    """Train a model on the collected data"""
    
    print(f"Training {model_type} model...")
    print("-" * 40)
    
    # Load data
    data = load_data(data_file)
    if not data:
        print("No data available for training")
        return
    
    print(f"Loaded {len(data)} data points")
    
    # Prepare features
    feature_engineer = FeatureEngineer()
    X_train, X_test, y_train, y_test = feature_engineer.prepare_training_data(data)
    
    if X_train.empty:
        print("Could not prepare training data")
        return
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    print(f"Positive samples: {y_train.sum()} train, {y_test.sum()} test")
    
    # Initialize and train model
    predictor = BreakPredictor(model_type=model_type, model_path=output_dir)
    
    metrics = predictor.train(
        X_train, y_train, X_test, y_test,
        hyperparameter_tuning=hyperparameter_tuning
    )
    
    # Print results
    print("\nTraining Results:")
    print("-" * 20)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.3f}")
    
    # Feature importance
    if predictor.is_trained:
        importance = predictor.get_feature_importance()
        print("\nTop 5 Most Important Features:")
        print("-" * 30)
        for i, (feature, score) in enumerate(list(importance.items())[:5], 1):
            print(f"{i}. {feature}: {score:.3f}")
    
    print(f"\nModel saved to: {output_dir}")

def compare_models(data_file: str, output_dir: str) -> None:
    """Compare different model types"""
    
    print("Comparing model performance...")
    print("=" * 40)
    
    # Load data
    data = load_data(data_file)
    if not data:
        print("No data available for comparison")
        return
    
    # Prepare features once
    feature_engineer = FeatureEngineer()
    X_train, X_test, y_train, y_test = feature_engineer.prepare_training_data(data)
    
    if X_train.empty:
        print("Could not prepare training data")
        return
    
    models = ['random_forest', 'logistic', 'neural_net']
    results = {}
    
    for model_type in models:
        print(f"\nTraining {model_type}...")
        
        predictor = BreakPredictor(model_type=model_type, model_path=output_dir)
        metrics = predictor.train(X_train, y_train, X_test, y_test)
        
        results[model_type] = metrics
        
        # Save model with unique name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_file = f"comparison_{model_type}_{timestamp}.joblib"
        predictor.save_model(model_file)
    
    # Print comparison
    print("\n" + "=" * 60)
    print("MODEL COMPARISON RESULTS")
    print("=" * 60)
    
    print(f"{'Model':<15} {'Train Acc':<10} {'Test Acc':<10} {'CV Acc':<10} {'Test AUC':<10}")
    print("-" * 60)
    
    for model_type, metrics in results.items():
        train_acc = metrics.get('train_accuracy', 0)
        test_acc = metrics.get('test_accuracy', 0)
        cv_acc = metrics.get('cv_accuracy', 0)
        test_auc = metrics.get('test_auc', 0)
        
        print(f"{model_type:<15} {train_acc:<10.3f} {test_acc:<10.3f} {cv_acc:<10.3f} {test_auc:<10.3f}")
    
    # Find best model
    best_model = max(results.items(), key=lambda x: x[1].get('test_accuracy', 0))
    print(f"\nBest performing model: {best_model[0]} (Test Accuracy: {best_model[1].get('test_accuracy', 0):.3f})")

def evaluate_model(model_file: str, data_file: str) -> None:
    """Evaluate a trained model"""
    
    print(f"Evaluating model: {model_file}")
    print("-" * 40)
    
    # Load model
    predictor = BreakPredictor()
    if not predictor.load_model(model_file):
        print("Failed to load model")
        return
    
    # Load test data
    data = load_data(data_file)
    if not data:
        print("No test data available")
        return
    
    # Prepare features
    feature_engineer = FeatureEngineer()
    features_df = feature_engineer.create_features(data)
    labels = feature_engineer.create_labels(features_df)
    
    if features_df.empty:
        print("Could not create features from test data")
        return
    
    # Make predictions
    predictions = predictor.predict(features_df)
    probabilities = predictor.predict_proba(features_df)
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, zero_division=0)
    recall = recall_score(labels, predictions, zero_division=0)
    f1 = f1_score(labels, predictions, zero_division=0)
    
    if len(set(labels)) > 1:
        auc = roc_auc_score(labels, probabilities[:, 1])
    else:
        auc = 0
    
    print("Evaluation Results:")
    print("-" * 20)
    print(f"Accuracy:  {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1 Score:  {f1:.3f}")
    print(f"AUC:       {auc:.3f}")
    
    # Model info
    model_info = predictor.get_model_info()
    print(f"\nModel Info:")
    print(f"Type: {model_info['model_type']}")
    print(f"Features: {model_info['feature_count']}")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Train ML models for Smart Break Reminder")
    
    parser.add_argument(
        'command',
        choices=['train', 'compare', 'evaluate'],
        help='Command to execute'
    )
    
    parser.add_argument(
        '--model-type',
        choices=['random_forest', 'logistic', 'neural_net'],
        default='random_forest',
        help='Type of model to train'
    )
    
    parser.add_argument(
        '--data-file',
        default='data/activity_data.json',
        help='Path to activity data file'
    )
    
    parser.add_argument(
        '--output-dir',
        default='models',
        help='Directory to save trained models'
    )
    
    parser.add_argument(
        '--model-file',
        help='Path to model file for evaluation'
    )
    
    parser.add_argument(
        '--tune',
        action='store_true',
        help='Perform hyperparameter tuning'
    )
    
    args = parser.parse_args()
    
    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.command == 'train':
        train_model(
            args.model_type,
            args.data_file,
            args.output_dir,
            args.tune
        )
    
    elif args.command == 'compare':
        compare_models(args.data_file, args.output_dir)
    
    elif args.command == 'evaluate':
        if not args.model_file:
            print("Error: --model-file required for evaluation")
            sys.exit(1)
        evaluate_model(args.model_file, args.data_file)

if __name__ == "__main__":
    main()
