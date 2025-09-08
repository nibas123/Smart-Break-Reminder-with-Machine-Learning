"""
Frontend Communication Module

Handles communication with external frontend applications through various methods.
"""

import json
import socket
import requests
import logging
from typing import Dict, Any, Optional, Callable
from datetime import datetime
import threading
import time

logger = logging.getLogger(__name__)

class FrontendCommunicator:
    """
    Communicates with frontend applications via HTTP, WebSocket, or custom protocols.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the frontend communicator
        
        Args:
            config: Configuration dictionary with connection settings
        """
        default_config = {
            'method': 'http',  # 'http', 'websocket', 'tcp', 'file'
            'endpoint': 'http://localhost:3000/api/break-reminder',
            'websocket_url': 'ws://localhost:3001/ws',
            'tcp_host': 'localhost',
            'tcp_port': 8080,
            'file_path': 'fe_messages.json',
            'timeout': 5,
            'retry_attempts': 3,
            'auth_token': None,
            'headers': {'Content-Type': 'application/json'}
        }
        
        self.config = {**default_config, **(config or {})}
        self.is_connected = False
        self.connection = None
        self.message_queue = []
        
        logger.info(f"Frontend communicator initialized with method: {self.config['method']}")
    
    def connect(self) -> bool:
        """
        Establish connection to frontend
        
        Returns:
            True if connection successful
        """
        try:
            if self.config['method'] == 'tcp':
                return self._connect_tcp()
            elif self.config['method'] == 'websocket':
                return self._connect_websocket()
            else:
                # HTTP and file methods don't need persistent connections
                self.is_connected = True
                return True
                
        except Exception as e:
            logger.error(f"Error connecting to frontend: {e}")
            return False
    
    def disconnect(self) -> None:
        """Disconnect from frontend"""
        if self.connection:
            try:
                if self.config['method'] == 'tcp':
                    self.connection.close()
                elif self.config['method'] == 'websocket':
                    self.connection.close()
            except Exception as e:
                logger.error(f"Error disconnecting: {e}")
        
        self.is_connected = False
        self.connection = None
    
    def send_break_alert(self, urgency: str, confidence: float, 
                        activity_data: Dict, session_info: Dict) -> bool:
        """
        Send break alert to frontend
        
        Args:
            urgency: Alert urgency level ('low', 'normal', 'high')
            confidence: ML model confidence (0.0 to 1.0)
            activity_data: Current activity metrics
            session_info: Session duration and statistics
            
        Returns:
            True if message sent successfully
        """
        message = {
            'type': 'break_alert',
            'timestamp': datetime.now().isoformat(),
            'urgency': urgency,
            'confidence': confidence,
            'activity_data': activity_data,
            'session_info': session_info,
            'recommendation': self._get_break_recommendation(urgency, confidence)
        }
        
        return self._send_message(message)
    
    def send_activity_update(self, activity_metrics: Dict) -> bool:
        """
        Send real-time activity update to frontend
        
        Args:
            activity_metrics: Current activity metrics
            
        Returns:
            True if message sent successfully
        """
        message = {
            'type': 'activity_update',
            'timestamp': datetime.now().isoformat(),
            'metrics': activity_metrics
        }
        
        return self._send_message(message)
    
    def send_session_summary(self, summary: Dict) -> bool:
        """
        Send session summary to frontend
        
        Args:
            summary: Session summary data
            
        Returns:
            True if message sent successfully
        """
        message = {
            'type': 'session_summary',
            'timestamp': datetime.now().isoformat(),
            'summary': summary
        }
        
        return self._send_message(message)
    
    def send_model_status(self, model_info: Dict, training_metrics: Dict) -> bool:
        """
        Send ML model status to frontend
        
        Args:
            model_info: Model information
            training_metrics: Training performance metrics
            
        Returns:
            True if message sent successfully
        """
        message = {
            'type': 'model_status',
            'timestamp': datetime.now().isoformat(),
            'model_info': model_info,
            'training_metrics': training_metrics
        }
        
        return self._send_message(message)
    
    def _send_message(self, message: Dict) -> bool:
        """
        Send message using configured method
        
        Args:
            message: Message dictionary to send
            
        Returns:
            True if successful
        """
        try:
            if self.config['method'] == 'http':
                return self._send_http(message)
            elif self.config['method'] == 'websocket':
                return self._send_websocket(message)
            elif self.config['method'] == 'tcp':
                return self._send_tcp(message)
            elif self.config['method'] == 'file':
                return self._send_file(message)
            else:
                logger.error(f"Unknown communication method: {self.config['method']}")
                return False
                
        except Exception as e:
            logger.error(f"Error sending message: {e}")
            return False
    
    def _send_http(self, message: Dict) -> bool:
        """Send message via HTTP POST"""
        try:
            headers = self.config['headers'].copy()
            if self.config['auth_token']:
                headers['Authorization'] = f"Bearer {self.config['auth_token']}"
            
            response = requests.post(
                self.config['endpoint'],
                json=message,
                headers=headers,
                timeout=self.config['timeout']
            )
            
            if response.status_code == 200:
                logger.debug(f"HTTP message sent successfully: {message['type']}")
                return True
            else:
                logger.warning(f"HTTP request failed with status {response.status_code}")
                return False
                
        except requests.exceptions.RequestException as e:
            logger.error(f"HTTP request error: {e}")
            return False
    
    def _send_websocket(self, message: Dict) -> bool:
        """Send message via WebSocket"""
        # Note: This would require websocket-client library
        # For now, we'll simulate WebSocket communication
        logger.info(f"WebSocket message (simulated): {message['type']}")
        return True
    
    def _send_tcp(self, message: Dict) -> bool:
        """Send message via TCP socket"""
        if not self.is_connected:
            if not self._connect_tcp():
                return False
        
        try:
            message_json = json.dumps(message) + '\n'
            self.connection.send(message_json.encode('utf-8'))
            logger.debug(f"TCP message sent: {message['type']}")
            return True
            
        except Exception as e:
            logger.error(f"TCP send error: {e}")
            self.is_connected = False
            return False
    
    def _send_file(self, message: Dict) -> bool:
        """Send message by writing to file"""
        try:
            # Read existing messages
            messages = []
            try:
                with open(self.config['file_path'], 'r') as f:
                    messages = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                messages = []
            
            # Add new message
            messages.append(message)
            
            # Keep only last 100 messages
            if len(messages) > 100:
                messages = messages[-100:]
            
            # Write back to file
            with open(self.config['file_path'], 'w') as f:
                json.dump(messages, f, indent=2)
            
            logger.debug(f"File message written: {message['type']}")
            return True
            
        except Exception as e:
            logger.error(f"File write error: {e}")
            return False
    
    def _connect_tcp(self) -> bool:
        """Establish TCP connection"""
        try:
            self.connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.connection.settimeout(self.config['timeout'])
            self.connection.connect((self.config['tcp_host'], self.config['tcp_port']))
            self.is_connected = True
            logger.info(f"TCP connection established to {self.config['tcp_host']}:{self.config['tcp_port']}")
            return True
            
        except Exception as e:
            logger.error(f"TCP connection failed: {e}")
            return False
    
    def _connect_websocket(self) -> bool:
        """Establish WebSocket connection"""
        # This would require actual WebSocket implementation
        # For now, we'll simulate it
        self.is_connected = True
        logger.info(f"WebSocket connection simulated to {self.config['websocket_url']}")
        return True
    
    def _get_break_recommendation(self, urgency: str, confidence: float) -> Dict:
        """Generate break recommendation based on urgency and confidence"""
        recommendations = {
            'low': {
                'message': 'Consider taking a short break soon! 😊',
                'duration': '5-10 minutes',
                'activities': ['Stretch', 'Look away from screen', 'Take deep breaths']
            },
            'normal': {
                'message': 'Time for a well-deserved break! ⏰',
                'duration': '10-15 minutes',
                'activities': ['Walk around', 'Hydrate', 'Eye exercises', 'Light stretching']
            },
            'high': {
                'message': '⚠️ Extended work session detected! Please take a break NOW! ⚠️',
                'duration': '15-30 minutes',
                'activities': ['Step outside', 'Physical exercise', 'Complete mental break', 'Nutrition break']
            }
        }
        
        recommendation = recommendations.get(urgency, recommendations['normal']).copy()
        recommendation['confidence_level'] = 'High' if confidence > 0.8 else 'Medium' if confidence > 0.6 else 'Low'
        
        return recommendation
    
    def test_connection(self) -> Dict:
        """
        Test connection to frontend
        
        Returns:
            Dictionary with test results
        """
        test_message = {
            'type': 'connection_test',
            'timestamp': datetime.now().isoformat(),
            'message': 'Smart Break Reminder connection test'
        }
        
        success = self._send_message(test_message)
        
        return {
            'method': self.config['method'],
            'endpoint': self.config.get('endpoint', 'N/A'),
            'success': success,
            'timestamp': datetime.now().isoformat()
        }
