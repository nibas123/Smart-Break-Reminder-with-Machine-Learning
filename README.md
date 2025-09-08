# Smart Break Reminder with Machine Learning

A Python application that monitors user activity (keyboard strokes, mouse movements) and uses machine learning to intelligently predict when users need break reminders.

## Features

- **Real-time Activity Monitoring**: Tracks keyboard and mouse activity using the `pynput` library
- **Machine Learning Predictions**: Uses scikit-learn to predict when users need breaks based on activity patterns
- **Cross-platform Notifications**: Desktop notifications on Windows, macOS, and Linux
- **Intelligent Break Detection**: ML algorithms analyze usage patterns to provide personalized break recommendations
- **Auto-training Models**: Continuously improves predictions based on user behavior
- **Interactive Command Interface**: Real-time monitoring and control
- **Comprehensive Logging**: Detailed activity and prediction logging

## Project Structure

```
smart-break-reminder/
├── src/smart_break_reminder/        # Main package
│   ├── __init__.py                  # Package initialization
│   ├── activity_monitor.py          # Activity tracking module
│   ├── feature_engineer.py          # ML feature engineering
│   ├── ml_model.py                  # Machine learning models
│   ├── notification_system.py       # Cross-platform notifications
│   └── real_time_monitor.py         # Real-time orchestration
├── config/                          # Configuration files
│   └── settings.py                  # Application settings
├── data/                           # Data storage
│   └── activity_data.json          # Activity logs (auto-generated)
├── models/                         # Trained ML models
├── logs/                          # Application logs
├── requirements.txt               # Python dependencies
├── main.py                        # Application entry point
└── README.md                      # This file
```

## Installation

1. **Clone or download this project**
2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   python main.py
   ```

## Usage

### Interactive Mode (Default)
```bash
python main.py --mode interactive
```

Available commands:
- `status` - Show current monitoring status
- `predict` - Force immediate ML prediction  
- `stats` - Show activity statistics
- `train` - Manually trigger model training
- `test` - Test notification system
- `quit` - Exit application

### Daemon Mode
```bash
python main.py --mode daemon
```

Runs silently in the background, providing break reminders based on ML predictions.

## How It Works

### 1. Data Collection
- **Keyboard Monitoring**: Counts keystrokes per minute
- **Mouse Tracking**: Monitors clicks and movements
- **Idle Time Detection**: Tracks periods of inactivity
- **Session Duration**: Records continuous work periods

### 2. Feature Engineering
The system creates ML features from raw activity data:
- Activity rates (keystrokes, clicks, movements per minute)
- Session duration and idle time ratios
- Activity intensity and variance
- Cumulative activity scores with decay
- Time-based features (hour of day, weekend detection)
- Fatigue indicators combining multiple metrics

### 3. Machine Learning
Three model types are supported:
- **Random Forest** (default) - Best for interpretability
- **Logistic Regression** - Fast and lightweight
- **Neural Network** - Best for complex patterns

The system automatically:
- Labels training data based on activity patterns
- Trains models with cross-validation
- Performs hyperparameter tuning
- Retrains models as new data arrives

### 4. Real-time Monitoring
- Continuously collects activity data
- Makes predictions every 5 minutes
- Sends break reminders based on ML confidence
- Includes cooldown periods to avoid spam

### 5. Intelligent Notifications
Break reminders are categorized by urgency:
- **Low**: Gentle suggestions for short breaks
- **Normal**: Standard break recommendations  
- **High**: Urgent warnings for extended work sessions

## Configuration

Edit `config/settings.py` to customize:

```python
# Monitoring intervals
MONITORING_INTERVAL = 60      # Data collection frequency (seconds)
PREDICTION_INTERVAL = 300     # ML prediction frequency (seconds)

# Break settings
BREAK_COOLDOWN = 1800        # Time between reminders (seconds)

# Model settings
MODEL_TYPE = "random_forest"  # Model type
AUTO_TRAIN_THRESHOLD = 100   # Retrain after N data points

# Notifications
ENABLE_NOTIFICATIONS = True
```

## Dependencies

- `pynput` - Keyboard and mouse monitoring
- `scikit-learn` - Machine learning algorithms
- `pandas` - Data manipulation
- `numpy` - Numerical computations
- `plyer` - Cross-platform notifications
- `win10toast` - Windows-specific notifications
- `joblib` - Model serialization

## Privacy & Security

- **Local Processing**: All data stays on your computer
- **No Network Access**: No data is sent to external servers
- **Minimal Data**: Only aggregated activity metrics are stored
- **User Control**: You can view, delete, or export all collected data

## ML Model Performance

The system tracks model performance metrics:
- **Accuracy**: Percentage of correct predictions
- **Precision/Recall**: Break detection effectiveness
- **Cross-validation**: Model generalization
- **Feature Importance**: Which activities matter most

## Troubleshooting

### Permission Issues
Some systems require administrator privileges for activity monitoring:
```bash
# Windows (run as administrator)
python main.py

# macOS/Linux
sudo python main.py
```

### No Notifications
If notifications don't appear:
1. Check notification permissions for your system
2. Try running `test` command in interactive mode
3. Verify `ENABLE_NOTIFICATIONS = True` in settings

### Model Training Issues
If model training fails:
1. Ensure you have sufficient data (20+ activity points)
2. Check the logs in `logs/smart_break_reminder.log`
3. Try manual training with the `train` command

## Example Session

```
🎯 Smart Break Reminder - Interactive Mode
==================================================
Available commands:
  status  - Show current status
  predict - Force immediate prediction
  quit    - Exit application
==================================================

> status
📊 Current Status - 14:30:15
----------------------------------------
Monitoring: ✅ Active
Model Trained: ✅ Yes
Data Points: 45
Predictions Made: 12
Break Reminders: 2

Current Activity:
  Keystrokes: 156
  Mouse Clicks: 23
  Mouse Movements: 89
  Idle Time: 12.3s
  Activity Rate: 4.47/min

> predict
🔮 Making prediction...
Prediction: ✅ Continue working
Confidence: Medium (0.654)
Recommendation: Continue working
```

## Contributing

This project demonstrates:
- Real-time data collection and processing
- Machine learning model development and deployment
- Cross-platform desktop application development
- User behavior analysis and prediction
- Intelligent notification systems

## License

This project is for educational and personal use. Feel free to modify and extend it for your needs.

---

**Note**: This application monitors your computer activity to provide intelligent break reminders. All data processing happens locally on your machine, and no personal information is transmitted or stored externally.
