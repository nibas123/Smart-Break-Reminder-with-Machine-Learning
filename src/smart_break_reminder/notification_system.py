"""
Notification System Module

Handles cross-platform desktop notifications for break reminders.
"""

import platform
import logging
from typing import Optional, List
from datetime import datetime
import time

try:
    from plyer import notification
    PLYER_AVAILABLE = True
except ImportError:
    PLYER_AVAILABLE = False

try:
    if platform.system() == "Windows":
        from win10toast import ToastNotifier
        WIN10TOAST_AVAILABLE = True
    else:
        WIN10TOAST_AVAILABLE = False
except ImportError:
    WIN10TOAST_AVAILABLE = False

logger = logging.getLogger(__name__)

class NotificationSystem:
    """
    Cross-platform notification system for break reminders.
    """
    
    def __init__(self, app_name: str = "Smart Break Reminder"):
        """
        Initialize the notification system
        
        Args:
            app_name: Name of the application for notifications
        """
        self.app_name = app_name
        self.platform = platform.system()
        self.notification_history: List[dict] = []
        
        # Initialize platform-specific notifier
        if self.platform == "Windows" and WIN10TOAST_AVAILABLE:
            self.toaster = ToastNotifier()
            self.notification_method = "win10toast"
        elif PLYER_AVAILABLE:
            self.notification_method = "plyer"
        else:
            self.notification_method = "console"
            logger.warning("No notification library available, falling back to console output")
        
        logger.info(f"Notification system initialized using {self.notification_method}")
    
    def send_break_reminder(self, message: Optional[str] = None, 
                          urgency: str = "normal") -> bool:
        """
        Send a break reminder notification
        
        Args:
            message: Custom message (uses default if None)
            urgency: Urgency level ('low', 'normal', 'high')
            
        Returns:
            True if notification was sent successfully
        """
        if message is None:
            message = self._get_break_message(urgency)
        
        title = "⚠️ Time for a Break!"
        
        success = self._send_notification(title, message, urgency)
        
        # Log notification
        self.notification_history.append({
            'timestamp': datetime.now().isoformat(),
            'title': title,
            'message': message,
            'urgency': urgency,
            'success': success
        })
        
        return success
    
    def send_custom_notification(self, title: str, message: str, 
                               urgency: str = "normal") -> bool:
        """
        Send a custom notification
        
        Args:
            title: Notification title
            message: Notification message
            urgency: Urgency level
            
        Returns:
            True if notification was sent successfully
        """
        success = self._send_notification(title, message, urgency)
        
        # Log notification
        self.notification_history.append({
            'timestamp': datetime.now().isoformat(),
            'title': title,
            'message': message,
            'urgency': urgency,
            'success': success
        })
        
        return success
    
    def _send_notification(self, title: str, message: str, urgency: str) -> bool:
        """
        Internal method to send notification using available method
        
        Args:
            title: Notification title
            message: Notification message
            urgency: Urgency level
            
        Returns:
            True if successful
        """
        try:
            if self.notification_method == "win10toast":
                return self._send_win10toast(title, message, urgency)
            elif self.notification_method == "plyer":
                return self._send_plyer(title, message, urgency)
            else:
                return self._send_console(title, message, urgency)
        except Exception as e:
            logger.error(f"Error sending notification: {e}")
            # Fallback to console
            return self._send_console(title, message, urgency)
    
    def _send_win10toast(self, title: str, message: str, urgency: str) -> bool:
        """Send notification using win10toast"""
        try:
            duration = self._get_duration_by_urgency(urgency)
            
            self.toaster.show_toast(
                title=title,
                msg=message,
                duration=duration,
                icon_path=None,
                threaded=True
            )
            
            logger.info(f"Win10Toast notification sent: {title}")
            return True
            
        except Exception as e:
            logger.error(f"Win10Toast error: {e}")
            return False
    
    def _send_plyer(self, title: str, message: str, urgency: str) -> bool:
        """Send notification using plyer"""
        try:
            timeout = self._get_duration_by_urgency(urgency)
            
            notification.notify(
                title=title,
                message=message,
                app_name=self.app_name,
                timeout=timeout
            )
            
            logger.info(f"Plyer notification sent: {title}")
            return True
            
        except Exception as e:
            logger.error(f"Plyer error: {e}")
            return False
    
    def _send_console(self, title: str, message: str, urgency: str) -> bool:
        """Fallback console notification"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        urgency_indicator = self._get_urgency_indicator(urgency)
        
        print(f"\n{urgency_indicator} [{timestamp}] {title}")
        print(f"📱 {message}")
        print("-" * 50)
        
        logger.info(f"Console notification sent: {title}")
        return True
    
    def _get_break_message(self, urgency: str) -> str:
        """Get appropriate break message based on urgency"""
        messages = {
            'low': [
                "Consider taking a short break soon! 😊",
                "Time to stretch and rest your eyes! 👀",
                "A quick break would be refreshing! 🌟"
            ],
            'normal': [
                "You've been working hard! Time for a break! ⏰",
                "Take a break to recharge your energy! 🔋",
                "Step away from the screen for a few minutes! 💪"
            ],
            'high': [
                "⚠️ You've been working too long! Please take a break NOW! ⚠️",
                "🚨 Extended work session detected! Rest is needed! 🚨",
                "⛔ Mandatory break time! Your health matters! ⛔"
            ]
        }
        
        import random
        return random.choice(messages.get(urgency, messages['normal']))
    
    def _get_duration_by_urgency(self, urgency: str) -> int:
        """Get notification duration based on urgency"""
        durations = {
            'low': 5,      # 5 seconds
            'normal': 10,  # 10 seconds
            'high': 15     # 15 seconds
        }
        return durations.get(urgency, 10)
    
    def _get_urgency_indicator(self, urgency: str) -> str:
        """Get visual indicator for urgency level"""
        indicators = {
            'low': '💡',
            'normal': '⚠️',
            'high': '🚨'
        }
        return indicators.get(urgency, '⚠️')
    
    def send_motivational_message(self) -> bool:
        """Send a motivational message for completed break"""
        messages = [
            "Great job taking a break! Ready to continue? 🎉",
            "Refreshed and ready to go! Let's get back to work! 💪",
            "Break completed! Your productivity just got a boost! 🚀",
            "Well done! Taking breaks makes you more effective! ⭐"
        ]
        
        import random
        message = random.choice(messages)
        title = "Break Complete! 🎯"
        
        return self.send_custom_notification(title, message, 'low')
    
    def send_work_session_summary(self, session_stats: dict) -> bool:
        """
        Send a summary of the work session
        
        Args:
            session_stats: Dictionary containing session statistics
            
        Returns:
            True if notification was sent successfully
        """
        try:
            duration_hours = session_stats.get('duration_hours', 0)
            breaks_taken = session_stats.get('breaks_taken', 0)
            productivity_score = session_stats.get('productivity_score', 0)
            
            title = "📊 Work Session Summary"
            message = (
                f"Session Duration: {duration_hours:.1f} hours\n"
                f"Breaks Taken: {breaks_taken}\n"
                f"Productivity Score: {productivity_score:.1f}/10"
            )
            
            return self.send_custom_notification(title, message, 'low')
            
        except Exception as e:
            logger.error(f"Error sending session summary: {e}")
            return False
    
    def get_notification_history(self, hours: int = 24) -> List[dict]:
        """
        Get notification history for the specified time period
        
        Args:
            hours: Number of hours of history to retrieve
            
        Returns:
            List of notification records
        """
        cutoff_time = datetime.now().timestamp() - (hours * 3600)
        
        filtered_history = []
        for record in self.notification_history:
            try:
                record_time = datetime.fromisoformat(record['timestamp']).timestamp()
                if record_time >= cutoff_time:
                    filtered_history.append(record)
            except Exception as e:
                logger.warning(f"Error parsing notification timestamp: {e}")
        
        return filtered_history
    
    def clear_history(self) -> None:
        """Clear notification history"""
        self.notification_history.clear()
        logger.info("Notification history cleared")
    
    def test_notifications(self) -> dict:
        """
        Test all notification methods and return results
        
        Returns:
            Dictionary with test results
        """
        results = {
            'platform': self.platform,
            'method': self.notification_method,
            'tests': {}
        }
        
        # Test different urgency levels
        for urgency in ['low', 'normal', 'high']:
            test_title = f"Test Notification ({urgency.title()})"
            test_message = f"This is a {urgency} urgency test notification."
            
            success = self.send_custom_notification(test_title, test_message, urgency)
            results['tests'][urgency] = success
            
            # Small delay between tests
            time.sleep(1)
        
        logger.info(f"Notification test results: {results}")
        return results
