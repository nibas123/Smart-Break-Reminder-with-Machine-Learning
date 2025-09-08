"""
Activity Monitor Module

Tracks user keyboard and mouse activity using pynput library.
Collects data for machine learning analysis.
"""

import time
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable
import json
import os
from dataclasses import dataclass, asdict
from pynput import keyboard, mouse
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ActivityData:
    """Data structure for storing activity information"""
    timestamp: float
    keystroke_count: int
    mouse_clicks: int
    mouse_movements: int
    idle_time: float
    session_duration: float

class ActivityMonitor:
    """
    Monitors user keyboard and mouse activity in real-time.
    """
    
    def __init__(self, data_file: str = "data/activity_data.json", 
                 interval: int = 60):
        """
        Initialize the activity monitor.
        
        Args:
            data_file: Path to store collected data
            interval: Time interval in seconds to aggregate data
        """
        self.data_file = data_file
        self.interval = interval
        self.keystroke_count = 0
        self.mouse_clicks = 0
        self.mouse_movements = 0
        self.last_activity_time = time.time()
        self.session_start = time.time()
        self.is_monitoring = False
        self.activity_data: List[ActivityData] = []
        
        # Ensure data directory exists
        os.makedirs(os.path.dirname(self.data_file), exist_ok=True)
        
        # Load existing data
        self._load_existing_data()
        
        # Set up listeners
        self.keyboard_listener: Optional[keyboard.Listener] = None
        self.mouse_listener: Optional[mouse.Listener] = None
        self.data_collection_thread: Optional[threading.Thread] = None
        
    def _load_existing_data(self) -> None:
        """Load existing activity data from file"""
        if os.path.exists(self.data_file):
            try:
                with open(self.data_file, 'r') as f:
                    data = json.load(f)
                    self.activity_data = [
                        ActivityData(**item) for item in data
                    ]
                logger.info(f"Loaded {len(self.activity_data)} existing data points")
            except Exception as e:
                logger.error(f"Error loading existing data: {e}")
                self.activity_data = []
    
    def _save_data(self) -> None:
        """Save activity data to file"""
        try:
            with open(self.data_file, 'w') as f:
                json.dump([asdict(item) for item in self.activity_data], 
                         f, indent=2)
            logger.info(f"Saved {len(self.activity_data)} data points")
        except Exception as e:
            logger.error(f"Error saving data: {e}")
    
    def _on_key_press(self, key) -> None:
        """Callback for keyboard events"""
        self.keystroke_count += 1
        self.last_activity_time = time.time()
    
    def _on_mouse_click(self, x, y, button, pressed) -> None:
        """Callback for mouse click events"""
        if pressed:
            self.mouse_clicks += 1
            self.last_activity_time = time.time()
    
    def _on_mouse_move(self, x, y) -> None:
        """Callback for mouse movement events"""
        self.mouse_movements += 1
        self.last_activity_time = time.time()
    
    def _collect_data_periodically(self) -> None:
        """Collect and store activity data at regular intervals"""
        while self.is_monitoring:
            time.sleep(self.interval)
            
            if self.is_monitoring:
                current_time = time.time()
                idle_time = current_time - self.last_activity_time
                session_duration = current_time - self.session_start
                
                # Create activity data point
                data_point = ActivityData(
                    timestamp=current_time,
                    keystroke_count=self.keystroke_count,
                    mouse_clicks=self.mouse_clicks,
                    mouse_movements=self.mouse_movements,
                    idle_time=idle_time,
                    session_duration=session_duration
                )
                
                self.activity_data.append(data_point)
                logger.info(f"Collected data: {data_point}")
                
                # Reset counters
                self.keystroke_count = 0
                self.mouse_clicks = 0
                self.mouse_movements = 0
                
                # Save data periodically
                if len(self.activity_data) % 10 == 0:
                    self._save_data()
    
    def start_monitoring(self) -> None:
        """Start monitoring user activity"""
        if self.is_monitoring:
            logger.warning("Monitoring is already active")
            return
        
        self.is_monitoring = True
        self.session_start = time.time()
        self.last_activity_time = time.time()
        
        # Start keyboard listener
        self.keyboard_listener = keyboard.Listener(
            on_press=self._on_key_press
        )
        self.keyboard_listener.start()
        
        # Start mouse listener
        self.mouse_listener = mouse.Listener(
            on_click=self._on_mouse_click,
            on_move=self._on_mouse_move
        )
        self.mouse_listener.start()
        
        # Start data collection thread
        self.data_collection_thread = threading.Thread(
            target=self._collect_data_periodically,
            daemon=True
        )
        self.data_collection_thread.start()
        
        logger.info("Activity monitoring started")
    
    def stop_monitoring(self) -> None:
        """Stop monitoring user activity"""
        if not self.is_monitoring:
            logger.warning("Monitoring is not active")
            return
        
        self.is_monitoring = False
        
        # Stop listeners
        if self.keyboard_listener:
            self.keyboard_listener.stop()
        if self.mouse_listener:
            self.mouse_listener.stop()
        
        # Save final data
        self._save_data()
        
        logger.info("Activity monitoring stopped")
    
    def get_current_activity_level(self) -> Dict[str, float]:
        """
        Get current activity level metrics
        
        Returns:
            Dictionary containing current activity metrics
        """
        current_time = time.time()
        idle_time = current_time - self.last_activity_time
        session_duration = current_time - self.session_start
        
        return {
            "keystroke_count": self.keystroke_count,
            "mouse_clicks": self.mouse_clicks,
            "mouse_movements": self.mouse_movements,
            "idle_time": idle_time,
            "session_duration": session_duration,
            "activity_rate": (self.keystroke_count + self.mouse_clicks + 
                            self.mouse_movements) / max(self.interval, 1)
        }
    
    def get_historical_data(self, hours: int = 24) -> List[ActivityData]:
        """
        Get historical activity data for the specified number of hours
        
        Args:
            hours: Number of hours of historical data to retrieve
            
        Returns:
            List of ActivityData objects
        """
        cutoff_time = time.time() - (hours * 3600)
        return [
            data for data in self.activity_data 
            if data.timestamp >= cutoff_time
        ]
    
    def get_activity_statistics(self, hours: int = 24) -> Dict[str, float]:
        """
        Get statistical summary of activity data
        
        Args:
            hours: Number of hours to analyze
            
        Returns:
            Dictionary containing statistical metrics
        """
        data = self.get_historical_data(hours)
        
        if not data:
            return {}
        
        total_keystrokes = sum(d.keystroke_count for d in data)
        total_clicks = sum(d.mouse_clicks for d in data)
        total_movements = sum(d.mouse_movements for d in data)
        avg_idle_time = sum(d.idle_time for d in data) / len(data)
        max_session_duration = max(d.session_duration for d in data)
        
        return {
            "total_keystrokes": total_keystrokes,
            "total_mouse_clicks": total_clicks,
            "total_mouse_movements": total_movements,
            "average_idle_time": avg_idle_time,
            "max_session_duration": max_session_duration,
            "data_points": len(data),
            "activity_intensity": (total_keystrokes + total_clicks + 
                                 total_movements) / max(len(data), 1)
        }
