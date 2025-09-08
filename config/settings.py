# Smart Break Reminder Configuration

# Activity Monitoring Settings
MONITORING_INTERVAL = 60  # seconds between data collection
PREDICTION_INTERVAL = 300  # 5 minutes between ML predictions

# Data Settings
ACTIVITY_DATA_FILE = "data/activity_data.json"
MODEL_PATH = "models"
MIN_DATA_POINTS = 10  # minimum data points for prediction

# Break Reminder Settings
BREAK_COOLDOWN = 1800  # 30 minutes between break reminders
FATIGUE_THRESHOLD = None  # auto-calculated if None

# Machine Learning Settings
MODEL_TYPE = "random_forest"  # options: random_forest, logistic, neural_net
AUTO_TRAIN_THRESHOLD = 100  # retrain model after N new data points
ENABLE_AUTO_TRAINING = True

# Notification Settings
ENABLE_NOTIFICATIONS = True
APP_NAME = "Smart Break Reminder"

# Frontend Integration Settings
ENABLE_FRONTEND_COMMUNICATION = True
FRONTEND_METHOD = "http"  # options: http, websocket, tcp, file
FRONTEND_ENDPOINT = "http://localhost:3000/api/break-reminder"
FRONTEND_WEBSOCKET_URL = "ws://localhost:3001/ws"
FRONTEND_TCP_HOST = "localhost"
FRONTEND_TCP_PORT = 8080
FRONTEND_FILE_PATH = "fe_messages.json"
FRONTEND_TIMEOUT = 5
FRONTEND_AUTH_TOKEN = None  # Set if your FE requires authentication

# Logging Settings
LOG_LEVEL = "INFO"
LOG_FILE = "logs/smart_break_reminder.log"

# UI Settings (for future GUI implementation)
SHOW_SYSTEM_TRAY = True
SHOW_ACTIVITY_CHART = True
ENABLE_DARK_MODE = True
