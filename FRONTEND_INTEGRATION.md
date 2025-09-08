# Frontend Integration Guide

This guide explains how to integrate the Smart Break Reminder with your existing frontend application.

## Overview

The Smart Break Reminder can communicate with your frontend application through multiple methods:
- **HTTP REST API** (recommended)
- **WebSocket** (real-time)
- **TCP Socket** (custom protocol)
- **File-based** (JSON file updates)

## Configuration

Edit `config/settings.py` to configure frontend communication:

```python
# Frontend Integration Settings
ENABLE_FRONTEND_COMMUNICATION = True
FRONTEND_METHOD = "http"  # or "websocket", "tcp", "file"
FRONTEND_ENDPOINT = "http://localhost:3000/api/break-reminder"
FRONTEND_TIMEOUT = 5
FRONTEND_AUTH_TOKEN = None  # Set if your FE requires authentication
```

## Message Types

The system sends 5 types of messages to your frontend:

### 1. Break Alert (Most Important)
Sent when the ML model detects the user needs a break.

```json
{
  "type": "break_alert",
  "timestamp": "2025-09-08T14:30:15.123456",
  "urgency": "normal",
  "confidence": 0.75,
  "activity_data": {
    "keystroke_count": 156,
    "mouse_clicks": 23,
    "mouse_movements": 89,
    "idle_time": 12.3,
    "activity_rate": 4.47
  },
  "session_info": {
    "duration_minutes": 45.5,
    "total_predictions": 12,
    "break_reminders_sent": 2
  },
  "recommendation": {
    "message": "Time for a well-deserved break! ⏰",
    "duration": "10-15 minutes",
    "activities": ["Walk around", "Hydrate", "Eye exercises"],
    "confidence_level": "Medium"
  }
}
```

**Urgency Levels:**
- `"low"` - Gentle suggestion (confidence < 0.6)
- `"normal"` - Standard recommendation (confidence 0.6-0.8)  
- `"high"` - Urgent warning (confidence > 0.8)

### 2. Activity Update
Real-time activity metrics (sent every 5 minutes).

```json
{
  "type": "activity_update",
  "timestamp": "2025-09-08T14:30:15.123456",
  "metrics": {
    "keystroke_count": 45,
    "mouse_clicks": 8,
    "mouse_movements": 23,
    "idle_time": 5.2,
    "session_duration": 2700.5,
    "activity_rate": 1.27
  }
}
```

### 3. Session Summary
Sent when monitoring stops or at end of day.

```json
{
  "type": "session_summary",
  "timestamp": "2025-09-08T17:30:15.123456",
  "summary": {
    "duration_hours": 4.5,
    "breaks_taken": 3,
    "productivity_score": 8.2
  }
}
```

### 4. Model Status
Sent when ML model is retrained.

```json
{
  "type": "model_status",
  "timestamp": "2025-09-08T14:30:15.123456",
  "model_info": {
    "model_type": "random_forest",
    "is_trained": true,
    "feature_count": 14
  },
  "training_metrics": {
    "train_accuracy": 0.892,
    "test_accuracy": 0.845,
    "cv_accuracy": 0.867
  }
}
```

### 5. Connection Test
Sent to verify communication is working.

```json
{
  "type": "connection_test",
  "timestamp": "2025-09-08T14:30:15.123456",
  "message": "Smart Break Reminder connection test"
}
```

## Integration Methods

### HTTP REST API (Recommended)

Your frontend should expose an endpoint that accepts POST requests:

```python
# Flask example
@app.route('/api/break-reminder', methods=['POST'])
def handle_break_reminder():
    data = request.get_json()
    message_type = data.get('type')
    
    if message_type == 'break_alert':
        # Show break notification in your UI
        show_break_notification(data)
    elif message_type == 'activity_update':
        # Update real-time dashboard
        update_activity_dashboard(data['metrics'])
    
    return jsonify({'status': 'success'}), 200
```

**Configuration:**
```python
FRONTEND_METHOD = "http"
FRONTEND_ENDPOINT = "http://localhost:3000/api/break-reminder"
FRONTEND_AUTH_TOKEN = "your_token_here"  # if needed
```

### WebSocket (Real-time)

For real-time communication, configure WebSocket:

```python
FRONTEND_METHOD = "websocket"
FRONTEND_WEBSOCKET_URL = "ws://localhost:3001/ws"
```

### TCP Socket (Custom Protocol)

For custom protocols:

```python
FRONTEND_METHOD = "tcp"
FRONTEND_TCP_HOST = "localhost"
FRONTEND_TCP_PORT = 8080
```

### File-based (Simple)

Messages written to JSON file:

```python
FRONTEND_METHOD = "file"
FRONTEND_FILE_PATH = "fe_messages.json"
```

## Frontend Implementation Examples

### React/JavaScript Example

```javascript
// API endpoint handler
app.post('/api/break-reminder', (req, res) => {
  const { type, urgency, confidence, recommendation } = req.body;
  
  if (type === 'break_alert') {
    // Show notification
    showBreakNotification({
      title: '⚠️ Time for a Break!',
      message: recommendation.message,
      urgency: urgency,
      duration: recommendation.duration
    });
    
    // Update UI state
    updateBreakStatus(true);
  }
  
  res.json({ status: 'success' });
});

function showBreakNotification(alert) {
  // Show browser notification
  if (Notification.permission === 'granted') {
    new Notification(alert.title, {
      body: alert.message,
      icon: '/break-icon.png'
    });
  }
  
  // Update UI
  const notification = document.createElement('div');
  notification.className = `break-alert ${alert.urgency}`;
  notification.innerHTML = `
    <h3>${alert.title}</h3>
    <p>${alert.message}</p>
    <p>Suggested duration: ${alert.duration}</p>
    <button onclick="dismissAlert()">Got it!</button>
  `;
  document.body.appendChild(notification);
}
```

### Vue.js Example

```javascript
// In your Vue component
methods: {
  handleBreakAlert(data) {
    this.showBreakModal = true;
    this.breakData = data;
    
    // Play notification sound
    if (data.urgency === 'high') {
      this.playUrgentSound();
    }
    
    // Update dashboard
    this.updateActivityMetrics(data.activity_data);
  },
  
  updateActivityMetrics(metrics) {
    this.activityRate = metrics.activity_rate;
    this.idleTime = metrics.idle_time;
    this.sessionDuration = metrics.session_duration;
  }
}
```

## Testing the Integration

1. **Start your frontend server** on the configured port
2. **Run the Smart Break Reminder**:
   ```bash
   python main.py
   ```
3. **Test the connection**:
   ```
   > testfe
   ```
4. **Force a test alert**:
   ```
   > predict
   ```

## Sample Frontend Server

A complete example server is provided in `examples/sample_frontend_server.py`:

```bash
# Terminal 1: Start sample frontend
cd examples
python sample_frontend_server.py

# Terminal 2: Start Smart Break Reminder
python main.py
```

## Authentication

If your frontend requires authentication, set the token:

```python
FRONTEND_AUTH_TOKEN = "Bearer your_jwt_token_here"
```

The token will be sent in the `Authorization` header.

## Error Handling

The system includes automatic retry logic and graceful fallbacks:

- **Connection failures**: Logged but won't stop monitoring
- **Timeout errors**: Retried up to 3 times
- **Invalid responses**: Logged for debugging

## Best Practices

1. **Handle all message types** gracefully in your frontend
2. **Implement proper error handling** for API endpoints
3. **Store activity metrics** for historical analysis
4. **Show appropriate UI feedback** for different urgency levels
5. **Allow users to dismiss** or snooze break alerts
6. **Respect user preferences** for notification frequency

## Troubleshooting

### Connection Issues
```bash
# Check if your frontend is running
curl -X POST http://localhost:3000/api/break-reminder \
  -H "Content-Type: application/json" \
  -d '{"type":"test"}'
```

### Enable Debug Logging
```python
# In config/settings.py
LOG_LEVEL = "DEBUG"
```

### Test Configuration
```bash
# In Smart Break Reminder
> testfe
```

This will show connection status and send a test message to your frontend.
