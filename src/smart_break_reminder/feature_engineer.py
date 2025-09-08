"""
Feature Engineering Module

Processes raw activity data and creates features for machine learning models.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from datetime import datetime, timedelta
import logging
from .activity_monitor import ActivityData

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """
    Transforms raw activity data into features suitable for machine learning.
    """
    
    def __init__(self):
        """Initialize the feature engineer"""
        self.feature_columns = [
            'avg_keystrokes_per_minute',
            'avg_mouse_clicks_per_minute', 
            'avg_mouse_movements_per_minute',
            'total_activity_rate',
            'idle_time_ratio',
            'session_duration_hours',
            'activity_intensity',
            'activity_variance',
            'recent_activity_trend',
            'time_since_last_break',
            'cumulative_activity_score',
            'fatigue_indicator',
            'hour_of_day',
            'is_weekend'
        ]
    
    def create_features(self, activity_data: List[ActivityData], 
                       window_size: int = 10) -> pd.DataFrame:
        """
        Create feature matrix from activity data
        
        Args:
            activity_data: List of ActivityData objects
            window_size: Number of recent data points to consider for trends
            
        Returns:
            DataFrame with engineered features
        """
        if not activity_data:
            return pd.DataFrame(columns=self.feature_columns)
        
        # Convert to DataFrame for easier manipulation
        df = pd.DataFrame([
            {
                'timestamp': data.timestamp,
                'keystroke_count': data.keystroke_count,
                'mouse_clicks': data.mouse_clicks,
                'mouse_movements': data.mouse_movements,
                'idle_time': data.idle_time,
                'session_duration': data.session_duration
            }
            for data in activity_data
        ])
        
        # Sort by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Create features
        features_df = pd.DataFrame()
        
        # Basic activity rates (per minute)
        features_df['avg_keystrokes_per_minute'] = df['keystroke_count']
        features_df['avg_mouse_clicks_per_minute'] = df['mouse_clicks']
        features_df['avg_mouse_movements_per_minute'] = df['mouse_movements']
        
        # Total activity rate
        features_df['total_activity_rate'] = (
            df['keystroke_count'] + df['mouse_clicks'] + df['mouse_movements']
        )
        
        # Idle time ratio (idle time / total time in interval)
        features_df['idle_time_ratio'] = df['idle_time'] / 60.0  # Assuming 60-second intervals
        
        # Session duration in hours
        features_df['session_duration_hours'] = df['session_duration'] / 3600.0
        
        # Activity intensity (activity per unit time)
        features_df['activity_intensity'] = features_df['total_activity_rate'] / 60.0
        
        # Rolling statistics for trends
        if len(df) >= window_size:
            # Activity variance over window
            features_df['activity_variance'] = (
                features_df['total_activity_rate']
                .rolling(window=window_size, min_periods=1)
                .var()
                .fillna(0)
            )
            
            # Recent activity trend (slope of activity over time)
            features_df['recent_activity_trend'] = self._calculate_trend(
                features_df['total_activity_rate'], window_size
            )
        else:
            features_df['activity_variance'] = 0
            features_df['recent_activity_trend'] = 0
        
        # Time since last significant break (idle time > 5 minutes)
        features_df['time_since_last_break'] = self._calculate_time_since_break(df)
        
        # Cumulative activity score (weighted sum of recent activity)
        features_df['cumulative_activity_score'] = self._calculate_cumulative_score(
            features_df['total_activity_rate']
        )
        
        # Fatigue indicator (combination of session duration and activity intensity)
        features_df['fatigue_indicator'] = (
            features_df['session_duration_hours'] * 
            features_df['activity_intensity'] * 
            (1 + features_df['time_since_last_break'] / 3600.0)  # Convert to hours
        )
        
        # Time-based features
        timestamps = pd.to_datetime(df['timestamp'], unit='s')
        features_df['hour_of_day'] = timestamps.dt.hour
        features_df['is_weekend'] = timestamps.dt.weekday.isin([5, 6]).astype(int)
        
        # Handle any NaN values
        features_df = features_df.fillna(0)
        
        return features_df
    
    def _calculate_trend(self, series: pd.Series, window_size: int) -> pd.Series:
        """Calculate trend (slope) over rolling window"""
        def slope(y):
            if len(y) < 2:
                return 0
            x = np.arange(len(y))
            return np.polyfit(x, y, 1)[0]
        
        return series.rolling(window=window_size, min_periods=2).apply(slope, raw=False)
    
    def _calculate_time_since_break(self, df: pd.DataFrame) -> pd.Series:
        """Calculate time since last significant break"""
        break_threshold = 300  # 5 minutes in seconds
        time_since_break = []
        last_break_time = df['timestamp'].iloc[0] if not df.empty else 0
        
        for _, row in df.iterrows():
            if row['idle_time'] > break_threshold:
                last_break_time = row['timestamp']
            
            time_since_break.append(row['timestamp'] - last_break_time)
        
        return pd.Series(time_since_break)
    
    def _calculate_cumulative_score(self, activity_series: pd.Series, 
                                   decay_factor: float = 0.95) -> pd.Series:
        """Calculate cumulative activity score with exponential decay"""
        cumulative_scores = []
        current_score = 0
        
        for activity in activity_series:
            current_score = current_score * decay_factor + activity
            cumulative_scores.append(current_score)
        
        return pd.Series(cumulative_scores)
    
    def create_labels(self, features_df: pd.DataFrame, 
                     fatigue_threshold: float = None) -> pd.Series:
        """
        Create target labels for training data
        
        Args:
            features_df: DataFrame with engineered features
            fatigue_threshold: Threshold for determining overuse (auto-calculated if None)
            
        Returns:
            Series with binary labels (0: normal, 1: needs break)
        """
        if features_df.empty:
            return pd.Series(dtype=int)
        
        # Auto-calculate threshold if not provided
        if fatigue_threshold is None:
            fatigue_threshold = (
                features_df['fatigue_indicator'].quantile(0.75)
            )
        
        # Combine multiple indicators for labeling
        overuse_indicators = (
            (features_df['fatigue_indicator'] > fatigue_threshold) |
            (features_df['session_duration_hours'] > 2.0) |  # More than 2 hours
            (features_df['time_since_last_break'] > 3600) |  # No break for 1 hour
            (features_df['cumulative_activity_score'] > 
             features_df['cumulative_activity_score'].quantile(0.8))
        )
        
        return overuse_indicators.astype(int)
    
    def prepare_training_data(self, activity_data: List[ActivityData], 
                            test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame, 
                                                           pd.Series, pd.Series]:
        """
        Prepare complete training dataset with features and labels
        
        Args:
            activity_data: List of ActivityData objects
            test_size: Fraction of data to use for testing
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        # Create features
        features_df = self.create_features(activity_data)
        
        if features_df.empty:
            return pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=int), pd.Series(dtype=int)
        
        # Create labels
        labels = self.create_labels(features_df)
        
        # Split data
        split_idx = int(len(features_df) * (1 - test_size))
        
        X_train = features_df.iloc[:split_idx]
        X_test = features_df.iloc[split_idx:]
        y_train = labels.iloc[:split_idx]
        y_test = labels.iloc[split_idx:]
        
        logger.info(f"Prepared training data: {len(X_train)} train, {len(X_test)} test samples")
        logger.info(f"Positive samples: {y_train.sum()} train, {y_test.sum()} test")
        
        return X_train, X_test, y_train, y_test
    
    def get_feature_importance_names(self) -> List[str]:
        """Get list of feature names for model interpretation"""
        return self.feature_columns.copy()
    
    def validate_features(self, features_df: pd.DataFrame) -> bool:
        """
        Validate that features DataFrame has required columns and valid data
        
        Args:
            features_df: DataFrame to validate
            
        Returns:
            True if valid, False otherwise
        """
        # Check required columns
        missing_columns = set(self.feature_columns) - set(features_df.columns)
        if missing_columns:
            logger.error(f"Missing required columns: {missing_columns}")
            return False
        
        # Check for infinite or NaN values
        if features_df.isnull().any().any():
            logger.warning("Found NaN values in features")
            return False
        
        if np.isinf(features_df.select_dtypes(include=[np.number]).values).any():
            logger.warning("Found infinite values in features")
            return False
        
        return True
