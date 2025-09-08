"""
Main Application Module

Entry point for the Smart Break Reminder application.
"""

import sys
import os
import signal
import time
import argparse
import logging
from datetime import datetime
from typing import Optional

# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from smart_break_reminder import RealTimeMonitor
from config import settings

def setup_logging() -> None:
    """Set up logging configuration"""
    log_dir = os.path.dirname(settings.LOG_FILE)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(settings.LOG_FILE),
            logging.StreamHandler(sys.stdout)
        ]
    )

class SmartBreakReminderApp:
    """Main application class"""
    
    def __init__(self):
        """Initialize the application"""
        setup_logging()
        self.logger = logging.getLogger(__name__)
        
        # Configuration
        config = {
            'monitoring_interval': settings.MONITORING_INTERVAL,
            'prediction_interval': settings.PREDICTION_INTERVAL,
            'min_data_points': settings.MIN_DATA_POINTS,
            'break_cooldown': settings.BREAK_COOLDOWN,
            'auto_train_threshold': settings.AUTO_TRAIN_THRESHOLD,
            'activity_data_file': settings.ACTIVITY_DATA_FILE,
            'model_type': settings.MODEL_TYPE,
            'model_path': settings.MODEL_PATH,
            'fatigue_threshold': settings.FATIGUE_THRESHOLD,
            'enable_notifications': settings.ENABLE_NOTIFICATIONS,
            'enable_auto_training': settings.ENABLE_AUTO_TRAINING,
            'enable_frontend_communication': settings.ENABLE_FRONTEND_COMMUNICATION,
            'frontend_config': {
                'method': settings.FRONTEND_METHOD,
                'endpoint': settings.FRONTEND_ENDPOINT,
                'websocket_url': settings.FRONTEND_WEBSOCKET_URL,
                'tcp_host': settings.FRONTEND_TCP_HOST,
                'tcp_port': settings.FRONTEND_TCP_PORT,
                'file_path': settings.FRONTEND_FILE_PATH,
                'timeout': settings.FRONTEND_TIMEOUT,
                'auth_token': settings.FRONTEND_AUTH_TOKEN
            }
        }
        
        # Initialize monitor
        self.monitor = RealTimeMonitor(config)
        self.is_running = False
        
        # Set up callbacks
        self.monitor.set_prediction_callback(self._on_prediction)
        self.monitor.set_break_reminder_callback(self._on_break_reminder)
        
        self.logger.info("Smart Break Reminder App initialized")
    
    def _on_prediction(self, prediction: int, probability) -> None:
        """Callback for ML predictions"""
        self.logger.info(f"Prediction made: {prediction} (confidence: {probability[1]:.3f})")
    
    def _on_break_reminder(self, confidence: float, urgency: str) -> None:
        """Callback for break reminders"""
        self.logger.info(f"Break reminder sent: {urgency} urgency (confidence: {confidence:.3f})")
    
    def start(self) -> None:
        """Start the application"""
        try:
            self.logger.info("Starting Smart Break Reminder...")
            
            # Start monitoring
            success = self.monitor.start_monitoring()
            if not success:
                self.logger.error("Failed to start monitoring")
                return
            
            self.is_running = True
            self.logger.info("Smart Break Reminder started successfully!")
            
            # Print initial status
            self._print_status()
            
        except Exception as e:
            self.logger.error(f"Error starting application: {e}")
            raise
    
    def stop(self) -> None:
        """Stop the application"""
        if self.is_running:
            self.logger.info("Stopping Smart Break Reminder...")
            self.monitor.stop_monitoring()
            self.is_running = False
            self.logger.info("Smart Break Reminder stopped")
    
    def run_interactive(self) -> None:
        """Run in interactive mode with command interface"""
        self.start()
        
        print("\n🎯 Smart Break Reminder - Interactive Mode")
        print("=" * 50)
        print("Available commands:")
        print("  status  - Show current status")
        print("  predict - Force immediate prediction")
        print("  stats   - Show activity statistics")
        print("  train   - Manually trigger model training")
        print("  test    - Test notifications")
        print("  testfe  - Test frontend communication")
        print("  help    - Show this help")
        print("  quit    - Exit application")
        print("=" * 50)
        
        try:
            while self.is_running:
                try:
                    command = input("\n> ").strip().lower()
                    
                    if command == 'quit' or command == 'exit':
                        break
                    elif command == 'status':
                        self._print_status()
                    elif command == 'predict':
                        self._force_prediction()
                    elif command == 'stats':
                        self._print_statistics()
                    elif command == 'train':
                        self._manual_training()
                    elif command == 'test':
                        self._test_notifications()
                    elif command == 'testfe':
                        self._test_frontend_communication()
                    elif command == 'help':
                        self._print_help()
                    elif command == '':
                        continue
                    else:
                        print(f"Unknown command: {command}. Type 'help' for available commands.")
                
                except KeyboardInterrupt:
                    print("\nReceived interrupt signal...")
                    break
                except EOFError:
                    break
                except Exception as e:
                    self.logger.error(f"Error processing command: {e}")
                    print(f"Error: {e}")
        
        finally:
            self.stop()
    
    def run_daemon(self) -> None:
        """Run as background daemon"""
        self.start()
        
        # Set up signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        try:
            while self.is_running:
                time.sleep(60)  # Check every minute
                
        except KeyboardInterrupt:
            self.logger.info("Received keyboard interrupt")
        finally:
            self.stop()
    
    def _signal_handler(self, signum, frame):
        """Handle system signals"""
        self.logger.info(f"Received signal {signum}")
        self.is_running = False
    
    def _print_status(self) -> None:
        """Print current application status"""
        status = self.monitor.get_current_status()
        
        print(f"\n📊 Current Status - {datetime.now().strftime('%H:%M:%S')}")
        print("-" * 40)
        print(f"Monitoring: {'✅ Active' if status['is_monitoring'] else '❌ Inactive'}")
        print(f"Model Trained: {'✅ Yes' if status['model_info']['is_trained'] else '❌ No'}")
        print(f"Data Points: {status['total_data_points']}")
        print(f"Predictions Made: {status['session_stats']['total_predictions']}")
        print(f"Break Reminders: {status['session_stats']['break_reminders_sent']}")
        
        if 'session_duration_minutes' in status:
            print(f"Session Duration: {status['session_duration_minutes']:.1f} minutes")
        
        # Current activity
        activity = status['current_activity']
        print(f"\nCurrent Activity:")
        print(f"  Keystrokes: {activity['keystroke_count']}")
        print(f"  Mouse Clicks: {activity['mouse_clicks']}")
        print(f"  Mouse Movements: {activity['mouse_movements']}")
        print(f"  Idle Time: {activity['idle_time']:.1f}s")
        print(f"  Activity Rate: {activity['activity_rate']:.2f}/min")
    
    def _force_prediction(self) -> None:
        """Force immediate prediction"""
        print("\n🔮 Making prediction...")
        result = self.monitor.force_prediction()
        
        if 'error' in result:
            print(f"❌ Error: {result['error']}")
        else:
            prediction_text = "🚨 Take a break!" if result['prediction'] == 1 else "✅ Continue working"
            print(f"Prediction: {prediction_text}")
            print(f"Confidence: {result['confidence']} ({result['probability']:.3f})")
            print(f"Recommendation: {result['recommendation']}")
    
    def _print_statistics(self) -> None:
        """Print activity statistics"""
        stats = self.monitor.activity_monitor.get_activity_statistics()
        
        if not stats:
            print("📊 No activity statistics available yet.")
            return
        
        print(f"\n📊 Activity Statistics (24 hours)")
        print("-" * 40)
        print(f"Total Keystrokes: {stats.get('total_keystrokes', 0):,}")
        print(f"Total Mouse Clicks: {stats.get('total_mouse_clicks', 0):,}")
        print(f"Total Mouse Movements: {stats.get('total_mouse_movements', 0):,}")
        print(f"Average Idle Time: {stats.get('average_idle_time', 0):.1f}s")
        print(f"Max Session Duration: {stats.get('max_session_duration', 0)/3600:.1f}h")
        print(f"Activity Intensity: {stats.get('activity_intensity', 0):.2f}")
        print(f"Data Points: {stats.get('data_points', 0)}")
    
    def _manual_training(self) -> None:
        """Manually trigger model training"""
        print("\n🧠 Starting manual model training...")
        
        # Access the private method for training
        success = self.monitor._train_model()
        
        if success:
            print("✅ Model training completed successfully!")
            model_info = self.monitor.break_predictor.get_model_info()
            print(f"Model type: {model_info['model_type']}")
            print(f"Features: {model_info['feature_count']}")
            if model_info['training_metrics']:
                print(f"Training accuracy: {model_info['training_metrics'].get('train_accuracy', 'N/A'):.3f}")
        else:
            print("❌ Model training failed. Check logs for details.")
    
    def _test_notifications(self) -> None:
        """Test notification system"""
        if not self.monitor.notification_system:
            print("❌ Notifications are disabled in configuration.")
            return
        
        print("\n📱 Testing notifications...")
        results = self.monitor.notification_system.test_notifications()
        
        print(f"Platform: {results['platform']}")
        print(f"Method: {results['method']}")
        print("Test results:")
        for urgency, success in results['tests'].items():
            status = "✅" if success else "❌"
            print(f"  {urgency.title()}: {status}")
    
    def _test_frontend_communication(self) -> None:
        """Test frontend communication"""
        if not self.monitor.frontend_communicator:
            print("❌ Frontend communication is disabled in configuration.")
            return
        
        print("\n🌐 Testing frontend communication...")
        
        # Test connection
        test_result = self.monitor.frontend_communicator.test_connection()
        print(f"Method: {test_result['method']}")
        print(f"Endpoint: {test_result['endpoint']}")
        print(f"Status: {'✅ Connected' if test_result['success'] else '❌ Failed'}")
        
        if test_result['success']:
            # Send test break alert
            test_activity = self.monitor.activity_monitor.get_current_activity_level()
            test_session = {'duration_minutes': 45, 'total_predictions': 5, 'break_reminders_sent': 1}
            
            alert_sent = self.monitor.frontend_communicator.send_break_alert(
                urgency='normal',
                confidence=0.75,
                activity_data=test_activity,
                session_info=test_session
            )
            
            print(f"Test break alert: {'✅ Sent' if alert_sent else '❌ Failed'}")
        
    def _print_help(self) -> None:
        """Print help information"""
        print("\n📖 Help - Available Commands")
        print("=" * 50)
        print("status   - Show current monitoring status and activity")
        print("predict  - Force immediate ML prediction")
        print("stats    - Show detailed activity statistics")
        print("train    - Manually trigger model training")
        print("test     - Test notification system")
        print("testfe   - Test frontend communication")
        print("help     - Show this help message")
        print("quit     - Exit the application")
        print("=" * 50)

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Smart Break Reminder with Machine Learning")
    parser.add_argument(
        '--mode', 
        choices=['interactive', 'daemon'], 
        default='interactive',
        help='Run mode: interactive (default) or daemon'
    )
    parser.add_argument(
        '--config',
        help='Path to custom configuration file'
    )
    
    args = parser.parse_args()
    
    # Create application
    app = SmartBreakReminderApp()
    
    try:
        if args.mode == 'daemon':
            print("Starting Smart Break Reminder in daemon mode...")
            app.run_daemon()
        else:
            app.run_interactive()
    
    except Exception as e:
        print(f"Fatal error: {e}")
        logging.error(f"Fatal error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
