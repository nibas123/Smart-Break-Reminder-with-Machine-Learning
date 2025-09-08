"""
Sample Frontend Server

Example implementation of how your frontend can receive break reminder messages.
This demonstrates the expected message format and handling.
"""

from flask import Flask, request, jsonify
import json
from datetime import datetime
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Store received messages for demonstration
received_messages = []

@app.route('/api/break-reminder', methods=['POST'])
def handle_break_reminder():
    """Handle break reminder messages from Smart Break Reminder"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data received'}), 400
        
        # Log the received message
        logger.info(f"Received message: {data.get('type', 'unknown')}")
        
        # Store message
        received_messages.append({
            'received_at': datetime.now().isoformat(),
            'data': data
        })
        
        # Keep only last 50 messages
        if len(received_messages) > 50:
            received_messages.pop(0)
        
        # Handle different message types
        message_type = data.get('type')
        
        if message_type == 'break_alert':
            handle_break_alert(data)
        elif message_type == 'activity_update':
            handle_activity_update(data)
        elif message_type == 'session_summary':
            handle_session_summary(data)
        elif message_type == 'model_status':
            handle_model_status(data)
        elif message_type == 'connection_test':
            handle_connection_test(data)
        
        return jsonify({'status': 'success', 'message': 'Message received'}), 200
        
    except Exception as e:
        logger.error(f"Error handling request: {e}")
        return jsonify({'error': str(e)}), 500

def handle_break_alert(data):
    """Handle break alert messages"""
    urgency = data.get('urgency', 'normal')
    confidence = data.get('confidence', 0)
    activity_data = data.get('activity_data', {})
    session_info = data.get('session_info', {})
    recommendation = data.get('recommendation', {})
    
    logger.info(f"🚨 BREAK ALERT - Urgency: {urgency}, Confidence: {confidence:.2f}")
    logger.info(f"   Session Duration: {session_info.get('duration_minutes', 0):.1f} minutes")
    logger.info(f"   Activity Rate: {activity_data.get('activity_rate', 0):.2f}/min")
    logger.info(f"   Recommendation: {recommendation.get('message', 'Take a break!')}")
    
    # Here you would integrate with your frontend UI
    # For example:
    # - Show notification popup
    # - Update dashboard with break recommendation
    # - Log activity metrics to your database
    # - Trigger break reminder workflow

def handle_activity_update(data):
    """Handle real-time activity updates"""
    metrics = data.get('metrics', {})
    
    logger.info(f"📊 Activity Update - Rate: {metrics.get('activity_rate', 0):.2f}/min, "
               f"Idle: {metrics.get('idle_time', 0):.1f}s")
    
    # Here you would:
    # - Update real-time activity charts
    # - Store metrics in your database
    # - Update user dashboard

def handle_session_summary(data):
    """Handle session summary messages"""
    summary = data.get('summary', {})
    
    logger.info(f"📈 Session Summary - Duration: {summary.get('duration_hours', 0):.1f}h, "
               f"Breaks: {summary.get('breaks_taken', 0)}")
    
    # Here you would:
    # - Display session completion notification
    # - Store session data for analytics
    # - Update productivity metrics

def handle_model_status(data):
    """Handle ML model status updates"""
    model_info = data.get('model_info', {})
    training_metrics = data.get('training_metrics', {})
    
    logger.info(f"🧠 Model Update - Type: {model_info.get('model_type', 'unknown')}, "
               f"Accuracy: {training_metrics.get('train_accuracy', 0):.3f}")
    
    # Here you would:
    # - Update model performance dashboard
    # - Show training completion notification
    # - Store model metrics

def handle_connection_test(data):
    """Handle connection test messages"""
    logger.info("✅ Connection test successful")

@app.route('/api/messages', methods=['GET'])
def get_messages():
    """Get all received messages for debugging"""
    return jsonify({
        'total_messages': len(received_messages),
        'messages': received_messages
    })

@app.route('/api/messages/latest', methods=['GET'])
def get_latest_message():
    """Get the latest received message"""
    if received_messages:
        return jsonify(received_messages[-1])
    else:
        return jsonify({'message': 'No messages received yet'})

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'messages_received': len(received_messages)
    })

if __name__ == '__main__':
    print("🌐 Starting Sample Frontend Server")
    print("=" * 40)
    print("Listening for Smart Break Reminder messages on:")
    print("  - Break alerts: POST /api/break-reminder")
    print("  - View messages: GET /api/messages")
    print("  - Latest message: GET /api/messages/latest")
    print("  - Health check: GET /health")
    print("=" * 40)
    
    # Run the server
    app.run(host='localhost', port=3000, debug=True)
