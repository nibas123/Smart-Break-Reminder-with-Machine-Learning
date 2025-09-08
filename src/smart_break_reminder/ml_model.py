"""
Machine Learning Model Module

Implements and trains models to predict when users need break reminders.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import joblib
import os
import logging
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import warnings

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

class BreakPredictor:
    """
    Machine learning model for predicting when users need break reminders.
    """
    
    def __init__(self, model_type: str = 'random_forest', model_path: str = 'models'):
        """
        Initialize the break predictor
        
        Args:
            model_type: Type of model ('random_forest', 'logistic', 'neural_net')
            model_path: Directory to save/load models
        """
        self.model_type = model_type
        self.model_path = model_path
        self.model: Optional[Pipeline] = None
        self.feature_names: List[str] = []
        self.is_trained = False
        self.training_metrics: Dict[str, float] = {}
        
        # Ensure model directory exists
        os.makedirs(self.model_path, exist_ok=True)
        
        # Initialize model based on type
        self._initialize_model()
    
    def _initialize_model(self) -> None:
        """Initialize the ML model based on specified type"""
        if self.model_type == 'random_forest':
            classifier = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                class_weight='balanced'
            )
        elif self.model_type == 'logistic':
            classifier = LogisticRegression(
                random_state=42,
                class_weight='balanced',
                max_iter=1000
            )
        elif self.model_type == 'neural_net':
            classifier = MLPClassifier(
                hidden_layer_sizes=(100, 50),
                max_iter=500,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.1
            )
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        # Create pipeline with scaling
        self.model = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', classifier)
        ])
        
        logger.info(f"Initialized {self.model_type} model")
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, 
              X_test: Optional[pd.DataFrame] = None, 
              y_test: Optional[pd.Series] = None,
              hyperparameter_tuning: bool = False) -> Dict[str, float]:
        """
        Train the model on provided data
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features (optional)
            y_test: Test labels (optional)
            hyperparameter_tuning: Whether to perform hyperparameter tuning
            
        Returns:
            Dictionary containing training metrics
        """
        if X_train.empty or len(y_train) == 0:
            logger.error("Cannot train on empty dataset")
            return {}
        
        logger.info(f"Training {self.model_type} model on {len(X_train)} samples")
        
        # Store feature names
        self.feature_names = list(X_train.columns)
        
        # Perform hyperparameter tuning if requested
        if hyperparameter_tuning:
            self._tune_hyperparameters(X_train, y_train)
        
        # Train the model
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate model
        metrics = self._evaluate_model(X_train, y_train, X_test, y_test)
        self.training_metrics = metrics
        
        # Save model
        self.save_model()
        
        logger.info("Model training completed")
        return metrics
    
    def _tune_hyperparameters(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Perform hyperparameter tuning using GridSearchCV"""
        logger.info("Performing hyperparameter tuning...")
        
        if self.model_type == 'random_forest':
            param_grid = {
                'classifier__n_estimators': [50, 100, 200],
                'classifier__max_depth': [5, 10, 15, None],
                'classifier__min_samples_split': [2, 5, 10]
            }
        elif self.model_type == 'logistic':
            param_grid = {
                'classifier__C': [0.1, 1.0, 10.0],
                'classifier__penalty': ['l1', 'l2'],
                'classifier__solver': ['liblinear', 'saga']
            }
        elif self.model_type == 'neural_net':
            param_grid = {
                'classifier__hidden_layer_sizes': [(50,), (100,), (100, 50)],
                'classifier__alpha': [0.0001, 0.001, 0.01],
                'classifier__learning_rate': ['constant', 'adaptive']
            }
        
        grid_search = GridSearchCV(
            self.model,
            param_grid,
            cv=3,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        self.model = grid_search.best_estimator_
        
        logger.info(f"Best parameters: {grid_search.best_params_}")
        logger.info(f"Best cross-validation score: {grid_search.best_score_:.3f}")
    
    def _evaluate_model(self, X_train: pd.DataFrame, y_train: pd.Series,
                       X_test: Optional[pd.DataFrame] = None,
                       y_test: Optional[pd.Series] = None) -> Dict[str, float]:
        """Evaluate model performance"""
        metrics = {}
        
        # Training metrics
        train_pred = self.model.predict(X_train)
        train_proba = self.model.predict_proba(X_train)[:, 1]
        
        metrics['train_accuracy'] = (train_pred == y_train).mean()
        if len(np.unique(y_train)) > 1:
            metrics['train_auc'] = roc_auc_score(y_train, train_proba)
        
        # Cross-validation score
        if len(X_train) >= 5:  # Minimum samples for CV
            cv_scores = cross_val_score(self.model, X_train, y_train, cv=3, scoring='accuracy')
            metrics['cv_accuracy'] = cv_scores.mean()
            metrics['cv_std'] = cv_scores.std()
        
        # Test metrics if test data provided
        if X_test is not None and y_test is not None and not X_test.empty:
            test_pred = self.model.predict(X_test)
            test_proba = self.model.predict_proba(X_test)[:, 1]
            
            metrics['test_accuracy'] = (test_pred == y_test).mean()
            if len(np.unique(y_test)) > 1:
                metrics['test_auc'] = roc_auc_score(y_test, test_proba)
            
            # Detailed classification report
            logger.info("Classification Report:")
            logger.info(f"\n{classification_report(y_test, test_pred)}")
        
        logger.info(f"Model metrics: {metrics}")
        return metrics
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions on new data
        
        Args:
            X: Features to predict on
            
        Returns:
            Array of predictions (0: normal, 1: needs break)
        """
        if not self.is_trained:
            logger.error("Model is not trained yet")
            return np.array([])
        
        if X.empty:
            return np.array([])
        
        # Ensure feature order matches training
        if set(X.columns) != set(self.feature_names):
            logger.warning("Feature columns don't match training data")
            # Reorder columns to match training
            X = X.reindex(columns=self.feature_names, fill_value=0)
        
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get prediction probabilities
        
        Args:
            X: Features to predict on
            
        Returns:
            Array of probabilities for each class
        """
        if not self.is_trained:
            logger.error("Model is not trained yet")
            return np.array([])
        
        if X.empty:
            return np.array([])
        
        # Ensure feature order matches training
        if set(X.columns) != set(self.feature_names):
            X = X.reindex(columns=self.feature_names, fill_value=0)
        
        return self.model.predict_proba(X)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance scores
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        if not self.is_trained:
            logger.error("Model is not trained yet")
            return {}
        
        # Get feature importance based on model type
        if hasattr(self.model.named_steps['classifier'], 'feature_importances_'):
            # Tree-based models
            importances = self.model.named_steps['classifier'].feature_importances_
        elif hasattr(self.model.named_steps['classifier'], 'coef_'):
            # Linear models
            importances = np.abs(self.model.named_steps['classifier'].coef_[0])
        else:
            logger.warning("Feature importance not available for this model type")
            return {}
        
        feature_importance = dict(zip(self.feature_names, importances))
        
        # Sort by importance
        feature_importance = dict(
            sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        )
        
        return feature_importance
    
    def save_model(self, filename: Optional[str] = None) -> str:
        """
        Save the trained model to disk
        
        Args:
            filename: Custom filename (optional)
            
        Returns:
            Path to saved model file
        """
        if not self.is_trained:
            logger.error("Cannot save untrained model")
            return ""
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"break_predictor_{self.model_type}_{timestamp}.joblib"
        
        filepath = os.path.join(self.model_path, filename)
        
        # Save model and metadata
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'model_type': self.model_type,
            'training_metrics': self.training_metrics,
            'timestamp': datetime.now().isoformat()
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
        
        return filepath
    
    def load_model(self, filepath: str) -> bool:
        """
        Load a trained model from disk
        
        Args:
            filepath: Path to model file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            model_data = joblib.load(filepath)
            
            self.model = model_data['model']
            self.feature_names = model_data['feature_names']
            self.model_type = model_data.get('model_type', 'unknown')
            self.training_metrics = model_data.get('training_metrics', {})
            self.is_trained = True
            
            logger.info(f"Model loaded from {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current model
        
        Returns:
            Dictionary containing model information
        """
        return {
            'model_type': self.model_type,
            'is_trained': self.is_trained,
            'feature_count': len(self.feature_names),
            'feature_names': self.feature_names,
            'training_metrics': self.training_metrics
        }
