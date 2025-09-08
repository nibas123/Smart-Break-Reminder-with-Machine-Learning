"""
Smart Break Reminder with Machine Learning

A Python application that monitors user activity and uses machine learning
to intelligently remind users to take breaks based on their usage patterns.
"""

__version__ = "1.0.0"
__author__ = "Smart Break Reminder Team"

from .activity_monitor import ActivityMonitor
from .feature_engineer import FeatureEngineer
from .ml_model import BreakPredictor
from .notification_system import NotificationSystem
from .real_time_monitor import RealTimeMonitor
from .frontend_communicator import FrontendCommunicator

__all__ = [
    "ActivityMonitor",
    "FeatureEngineer", 
    "BreakPredictor",
    "NotificationSystem",
    "RealTimeMonitor",
    "FrontendCommunicator"
]
