"""
Real-Time Monitor Module

Orchestrates real-time activity monitoring and ML-based break predictions.
"""

import time
import threading
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable
import pandas as pd
import numpy as np
from .activity_monitor import ActivityMonitor
from .feature_engineer import FeatureEngineer
from .ml_model import BreakPredictor
from .notification_system import NotificationSystem
from .frontend_communicator import FrontendCommunicator

logger = logging.getLogger(__name__)

class RealTimeMonitor:
    """
    Real-time monitoring system that combines activity tracking with ML predictions.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the real-time monitor
        
        Args:
            config: Configuration dictionary
        """
        # Default configuration
        default_config = {
            'monitoring_interval': 60,          # seconds
            'prediction_interval': 300,         # 5 minutes
            'min_data_points': 10,              # minimum data for prediction
            'break_cooldown': 1800,             # 30 minutes between break reminders
            'auto_train_threshold': 100,        # retrain model after N data points
            'activity_data_file': 'data/activity_data.json',
            'model_type': 'random_forest',
            'model_path': 'models',
            'fatigue_threshold': None,          # auto-calculated
            'enable_notifications': True,
            'enable_auto_training': True,
            'enable_frontend_communication': True,
            'frontend_config': {
                'method': 'http',  # 'http', 'websocket', 'tcp', 'file'
                'endpoint': 'http://localhost:3000/api/break-reminder',
                'timeout': 5
            }
        }
        
        self.config = {**default_config, **(config or {})}
        
        # Initialize components
        self.activity_monitor = ActivityMonitor(
            data_file=self.config['activity_data_file'],
            interval=self.config['monitoring_interval']
        )
        
        self.feature_engineer = FeatureEngineer()
        
        self.break_predictor = BreakPredictor(
            model_type=self.config['model_type'],
            model_path=self.config['model_path']
        )
        
        if self.config['enable_notifications']:
            self.notification_system = NotificationSystem()
        else:
            self.notification_system = None
        
        # Initialize frontend communicator
        if self.config['enable_frontend_communication']:
            self.frontend_communicator = FrontendCommunicator(
                self.config.get('frontend_config', {})
            )
        else:
            self.frontend_communicator = None
        
        # State variables
        self.is_monitoring = False
        self.last_prediction_time = 0
        self.last_break_reminder_time = 0
        self.prediction_thread: Optional[threading.Thread] = None
        self.training_thread: Optional[threading.Thread] = None
        
        # Statistics
        self.session_stats = {
            'session_start': None,
            'total_predictions': 0,
            'break_reminders_sent': 0,
            'false_positives': 0,
            'user_feedback': []
        }
        
        # Callbacks
        self.prediction_callback: Optional[Callable] = None
        self.break_reminder_callback: Optional[Callable] = None
        
        logger.info("Real-time monitor initialized")
    
    def start_monitoring(self, load_existing_model: bool = True) -> bool:
        """
        Start real-time monitoring
        
        Args:
            load_existing_model: Whether to load existing model if available
            
        Returns:
            True if monitoring started successfully
        """
        if self.is_monitoring:
            logger.warning("Monitoring is already active")
            return False
        
        try:
            # Try to load existing model
            if load_existing_model:
                self._load_latest_model()
            
            # Connect to frontend if enabled
            if self.frontend_communicator:
                frontend_connected = self.frontend_communicator.connect()
                if frontend_connected:
                    logger.info("Connected to frontend successfully")
                    # Send initial connection test
                    self.frontend_communicator.test_connection()
                else:
                    logger.warning("Failed to connect to frontend")
            
            # Start activity monitoring
            self.activity_monitor.start_monitoring()
            
            # Initialize session stats
            self.session_stats['session_start'] = datetime.now()
            self.session_stats['total_predictions'] = 0
            self.session_stats['break_reminders_sent'] = 0
            
            # Start prediction thread
            self.is_monitoring = True
            self.prediction_thread = threading.Thread(
                target=self._prediction_loop,
                daemon=True
            )
            self.prediction_thread.start()
            
            # Start auto-training thread if enabled
            if self.config['enable_auto_training']:
                self.training_thread = threading.Thread(
                    target=self._auto_training_loop,
                    daemon=True
                )
                self.training_thread.start()
            
            logger.info("Real-time monitoring started")
            return True
            
        except Exception as e:
            logger.error(f"Error starting monitoring: {e}")
            self.stop_monitoring()
            return False
    
    def stop_monitoring(self) -> None:
        """Stop real-time monitoring"""
        if not self.is_monitoring:
            logger.warning("Monitoring is not active")
            return
        
        self.is_monitoring = False
        
        # Stop activity monitoring
        self.activity_monitor.stop_monitoring()
        
        # Disconnect from frontend
        if self.frontend_communicator:
            self.frontend_communicator.disconnect()
        
        # Send session summary if notifications enabled
        if self.notification_system:
            self._send_session_summary()
        
        logger.info("Real-time monitoring stopped")
    
    def _prediction_loop(self) -> None:
        """Main prediction loop running in background thread"""
        while self.is_monitoring:
            try:
                current_time = time.time()
                
                # Check if it's time for prediction
                if (current_time - self.last_prediction_time >= 
                    self.config['prediction_interval']):
                    
                    self._make_prediction()
                    self.last_prediction_time = current_time
                
                # Sleep for a short interval
                time.sleep(10)  # Check every 10 seconds
                
            except Exception as e:
                logger.error(f"Error in prediction loop: {e}")
                time.sleep(30)  # Wait longer on error
    
    def _auto_training_loop(self) -> None:
        """Auto-training loop for model updates"""
        while self.is_monitoring:
            try:
                # Check if we have enough new data to retrain
                data_count = len(self.activity_monitor.activity_data)
                
                if (data_count >= self.config['auto_train_threshold'] and
                    data_count % self.config['auto_train_threshold'] == 0):
                    
                    logger.info("Auto-training triggered")
                    self._train_model()
                
                # Check every hour
                time.sleep(3600)
                
            except Exception as e:
                logger.error(f"Error in auto-training loop: {e}")
                time.sleep(1800)  # Wait 30 minutes on error
    
    def _make_prediction(self) -> None:
        """Make prediction on current activity data"""
        try:
            # Get recent activity data
            recent_data = self.activity_monitor.get_historical_data(hours=2)
            
            if len(recent_data) < self.config['min_data_points']:
                logger.debug("Insufficient data for prediction")
                return
            
            # Create features
            features_df = self.feature_engineer.create_features(recent_data)
            
            if features_df.empty:
                logger.warning("Could not create features from activity data")
                return
            
            # Validate features
            if not self.feature_engineer.validate_features(features_df):
                logger.warning("Invalid features detected")
                return
            
            # Make prediction if model is trained
            if self.break_predictor.is_trained:
                # Use latest data point for prediction
                latest_features = features_df.iloc[[-1]]
                
                prediction = self.break_predictor.predict(latest_features)[0]
                probability = self.break_predictor.predict_proba(latest_features)[0]
                
                # Update statistics
                self.session_stats['total_predictions'] += 1
                
                # Log prediction
                logger.info(f"Prediction: {prediction}, Probability: {probability[1]:.3f}")
                
                # Call prediction callback if set
                if self.prediction_callback:
                    self.prediction_callback(prediction, probability)
                
                # Send activity update to frontend
                if self.frontend_communicator:
                    current_activity = self.activity_monitor.get_current_activity_level()
                    self.frontend_communicator.send_activity_update(current_activity)
                
                # Check if break reminder should be sent
                if prediction == 1:  # Needs break
                    self._handle_break_prediction(probability[1])
            else:
                logger.debug("Model not trained yet, skipping prediction")
                
                # Try to train model if we have enough data
                if len(recent_data) >= 20:  # Minimum for initial training
                    logger.info("Attempting initial model training")
                    self._train_model()
        
        except Exception as e:
            logger.error(f"Error making prediction: {e}")
    
    def _handle_break_prediction(self, confidence: float) -> None:
        """Handle prediction that user needs a break"""
        current_time = time.time()
        
        # Check cooldown period
        if (current_time - self.last_break_reminder_time < 
            self.config['break_cooldown']):
            logger.debug("Break reminder in cooldown period")
            return
        
        # Determine urgency based on confidence
        if confidence >= 0.9:
            urgency = 'high'
        elif confidence >= 0.7:
            urgency = 'normal'
        else:
            urgency = 'low'
        
        # Send notification if enabled
        if self.notification_system:
            success = self.notification_system.send_break_reminder(urgency=urgency)
            if success:
                self.last_break_reminder_time = current_time
                self.session_stats['break_reminders_sent'] += 1
                logger.info(f"Break reminder sent (confidence: {confidence:.3f})")
        
        # Send break alert to frontend
        if self.frontend_communicator:
            current_activity = self.activity_monitor.get_current_activity_level()
            session_info = {
                'duration_minutes': (current_time - self.session_stats.get('session_start', current_time).timestamp()) / 60 if self.session_stats.get('session_start') else 0,
                'total_predictions': self.session_stats['total_predictions'],
                'break_reminders_sent': self.session_stats['break_reminders_sent']
            }
            
            self.frontend_communicator.send_break_alert(
                urgency=urgency,
                confidence=confidence,
                activity_data=current_activity,
                session_info=session_info
            )
        
        # Call break reminder callback if set
        if self.break_reminder_callback:
            self.break_reminder_callback(confidence, urgency)
    
    def _train_model(self) -> bool:
        """Train or retrain the ML model"""
        try:
            logger.info("Starting model training")
            
            # Get all available data
            all_data = self.activity_monitor.activity_data
            
            if len(all_data) < 20:
                logger.warning("Insufficient data for training")
                return False
            
            # Prepare training data
            X_train, X_test, y_train, y_test = (
                self.feature_engineer.prepare_training_data(all_data)
            )
            
            if X_train.empty:
                logger.warning("Could not prepare training data")
                return False
            
            # Train model
            metrics = self.break_predictor.train(
                X_train, y_train, X_test, y_test,
                hyperparameter_tuning=len(X_train) > 100
            )
            
            if metrics:
                logger.info(f"Model training completed: {metrics}")
                
                # Send model status to frontend
                if self.frontend_communicator:
                    model_info = self.break_predictor.get_model_info()
                    self.frontend_communicator.send_model_status(model_info, metrics)
                
                return True
            else:
                logger.error("Model training failed")
                return False
        
        except Exception as e:
            logger.error(f"Error training model: {e}")
            return False
    
    def _load_latest_model(self) -> bool:
        """Load the latest saved model"""
        try:
            import os
            import glob
            
            model_pattern = os.path.join(
                self.config['model_path'], 
                f"break_predictor_{self.config['model_type']}_*.joblib"
            )
            
            model_files = glob.glob(model_pattern)
            
            if not model_files:
                logger.info("No existing model found")
                return False
            
            # Get most recent model
            latest_model = max(model_files, key=os.path.getctime)
            
            success = self.break_predictor.load_model(latest_model)
            if success:
                logger.info(f"Loaded model from {latest_model}")
                return True
            else:
                logger.error(f"Failed to load model from {latest_model}")
                return False
        
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def _send_session_summary(self) -> None:
        """Send session summary notification"""
        if not self.notification_system or not self.session_stats['session_start']:
            return
        
        try:
            session_duration = datetime.now() - self.session_stats['session_start']
            duration_hours = session_duration.total_seconds() / 3600
            
            # Get activity statistics
            activity_stats = self.activity_monitor.get_activity_statistics(
                hours=int(duration_hours) + 1
            )
            
            # Calculate productivity score (simple heuristic)
            productivity_score = min(10, max(0, 
                10 - (self.session_stats['break_reminders_sent'] * 2) +
                (self.session_stats['total_predictions'] * 0.1)
            ))
            
            summary_stats = {
                'duration_hours': duration_hours,
                'breaks_taken': self.session_stats['break_reminders_sent'],
                'productivity_score': productivity_score
            }
            
            self.notification_system.send_work_session_summary(summary_stats)
        
        except Exception as e:
            logger.error(f"Error sending session summary: {e}")
    
    def get_current_status(self) -> Dict:
        """Get current monitoring status and statistics"""
        current_activity = self.activity_monitor.get_current_activity_level()
        
        status = {
            'is_monitoring': self.is_monitoring,
            'session_stats': self.session_stats.copy(),
            'current_activity': current_activity,
            'model_info': self.break_predictor.get_model_info(),
            'last_prediction_time': self.last_prediction_time,
            'last_break_reminder_time': self.last_break_reminder_time,
            'total_data_points': len(self.activity_monitor.activity_data)
        }
        
        if self.session_stats['session_start']:
            session_duration = datetime.now() - self.session_stats['session_start']
            status['session_duration_minutes'] = session_duration.total_seconds() / 60
        
        return status
    
    def set_prediction_callback(self, callback: Callable) -> None:
        """Set callback function for predictions"""
        self.prediction_callback = callback
    
    def set_break_reminder_callback(self, callback: Callable) -> None:
        """Set callback function for break reminders"""
        self.break_reminder_callback = callback
    
    def force_prediction(self) -> Dict:
        """Force immediate prediction and return result"""
        try:
            recent_data = self.activity_monitor.get_historical_data(hours=2)
            
            if len(recent_data) < self.config['min_data_points']:
                return {'error': 'Insufficient data for prediction'}
            
            features_df = self.feature_engineer.create_features(recent_data)
            
            if features_df.empty or not self.break_predictor.is_trained:
                return {'error': 'Cannot make prediction'}
            
            latest_features = features_df.iloc[[-1]]
            prediction = self.break_predictor.predict(latest_features)[0]
            probability = self.break_predictor.predict_proba(latest_features)[0]
            
            return {
                'prediction': int(prediction),
                'probability': float(probability[1]),
                'recommendation': 'Take a break' if prediction == 1 else 'Continue working',
                'confidence': 'High' if probability[1] > 0.8 else 'Medium' if probability[1] > 0.6 else 'Low'
            }
        
        except Exception as e:
            logger.error(f"Error in force prediction: {e}")
            return {'error': str(e)}
