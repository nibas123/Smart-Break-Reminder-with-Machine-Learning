"""
Data Analysis and Visualization Utilities

Provides tools for analyzing collected activity data and visualizing patterns.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import json
import os
from typing import List, Dict, Optional
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from smart_break_reminder.activity_monitor import ActivityData
from smart_break_reminder.feature_engineer import FeatureEngineer

def load_activity_data(file_path: str = "data/activity_data.json") -> List[ActivityData]:
    """Load activity data from JSON file"""
    if not os.path.exists(file_path):
        print(f"Data file not found: {file_path}")
        return []
    
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        return [ActivityData(**item) for item in data]
    except Exception as e:
        print(f"Error loading data: {e}")
        return []

def create_activity_report(data: List[ActivityData], output_dir: str = "reports") -> str:
    """Create comprehensive activity analysis report"""
    if not data:
        print("No data available for analysis")
        return ""
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Convert to DataFrame
    df = pd.DataFrame([
        {
            'timestamp': pd.to_datetime(item.timestamp, unit='s'),
            'keystroke_count': item.keystroke_count,
            'mouse_clicks': item.mouse_clicks,
            'mouse_movements': item.mouse_movements,
            'idle_time': item.idle_time,
            'session_duration': item.session_duration
        }
        for item in data
    ])
    
    # Create visualizations
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Smart Break Reminder - Activity Analysis Report', fontsize=16)
    
    # 1. Activity over time
    df.set_index('timestamp').resample('H')[['keystroke_count', 'mouse_clicks', 'mouse_movements']].sum().plot(
        ax=axes[0, 0], title='Activity Over Time (Hourly)'
    )
    axes[0, 0].set_ylabel('Activity Count')
    axes[0, 0].legend()
    
    # 2. Idle time distribution
    axes[0, 1].hist(df['idle_time'] / 60, bins=30, alpha=0.7, color='skyblue')
    axes[0, 1].set_title('Idle Time Distribution')
    axes[0, 1].set_xlabel('Idle Time (minutes)')
    axes[0, 1].set_ylabel('Frequency')
    
    # 3. Session duration over time
    df.set_index('timestamp')['session_duration'].plot(ax=axes[0, 2], title='Session Duration Over Time')
    axes[0, 2].set_ylabel('Session Duration (seconds)')
    
    # 4. Activity heatmap by hour and day
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.day_name()
    df['total_activity'] = df['keystroke_count'] + df['mouse_clicks'] + df['mouse_movements']
    
    pivot_table = df.groupby(['day_of_week', 'hour'])['total_activity'].sum().unstack(fill_value=0)
    sns.heatmap(pivot_table, ax=axes[1, 0], cmap='YlOrRd', cbar_kws={'label': 'Total Activity'})
    axes[1, 0].set_title('Activity Heatmap (Day vs Hour)')
    
    # 5. Activity intensity distribution
    activity_intensity = df['total_activity'] / (df['session_duration'] / 60)  # per minute
    activity_intensity = activity_intensity.replace([np.inf, -np.inf], np.nan).dropna()
    
    axes[1, 1].hist(activity_intensity, bins=30, alpha=0.7, color='lightgreen')
    axes[1, 1].set_title('Activity Intensity Distribution')
    axes[1, 1].set_xlabel('Activity per Minute')
    axes[1, 1].set_ylabel('Frequency')
    
    # 6. Break pattern analysis
    break_threshold = 300  # 5 minutes
    df['is_break'] = df['idle_time'] > break_threshold
    break_summary = df.groupby(df['timestamp'].dt.date)['is_break'].sum()
    
    break_summary.plot(kind='bar', ax=axes[1, 2], title='Breaks Taken Per Day')
    axes[1, 2].set_xlabel('Date')
    axes[1, 2].set_ylabel('Number of Breaks')
    axes[1, 2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    # Save report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = os.path.join(output_dir, f"activity_report_{timestamp}.png")
    plt.savefig(report_file, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create text summary
    summary_file = os.path.join(output_dir, f"activity_summary_{timestamp}.txt")
    with open(summary_file, 'w') as f:
        f.write("Smart Break Reminder - Activity Analysis Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Analysis Period: {df['timestamp'].min()} to {df['timestamp'].max()}\n")
        f.write(f"Total Data Points: {len(df)}\n\n")
        
        f.write("Activity Statistics:\n")
        f.write("-" * 20 + "\n")
        f.write(f"Total Keystrokes: {df['keystroke_count'].sum():,}\n")
        f.write(f"Total Mouse Clicks: {df['mouse_clicks'].sum():,}\n")
        f.write(f"Total Mouse Movements: {df['mouse_movements'].sum():,}\n")
        f.write(f"Average Idle Time: {df['idle_time'].mean():.1f} seconds\n")
        f.write(f"Max Session Duration: {df['session_duration'].max()/3600:.1f} hours\n")
        f.write(f"Total Breaks (>5min idle): {df['is_break'].sum()}\n\n")
        
        f.write("Peak Activity Hours:\n")
        f.write("-" * 20 + "\n")
        hourly_activity = df.groupby('hour')['total_activity'].sum().sort_values(ascending=False)
        for i, (hour, activity) in enumerate(hourly_activity.head(5).items()):
            f.write(f"{i+1}. {hour:02d}:00 - {activity:,} total activity\n")
    
    print(f"Report saved to: {report_file}")
    print(f"Summary saved to: {summary_file}")
    
    return report_file

def analyze_break_patterns(data: List[ActivityData]) -> Dict:
    """Analyze break-taking patterns"""
    if not data:
        return {}
    
    # Create features
    feature_engineer = FeatureEngineer()
    features_df = feature_engineer.create_features(data)
    
    if features_df.empty:
        return {}
    
    # Analyze patterns
    analysis = {
        'total_sessions': len(features_df),
        'avg_session_duration': features_df['session_duration_hours'].mean(),
        'avg_time_between_breaks': features_df['time_since_last_break'].mean() / 60,  # minutes
        'high_fatigue_sessions': (features_df['fatigue_indicator'] > 
                                features_df['fatigue_indicator'].quantile(0.8)).sum(),
        'most_active_hours': features_df.groupby('hour_of_day')['total_activity_rate'].mean().idxmax(),
        'weekend_vs_weekday': {
            'weekend_avg_activity': features_df[features_df['is_weekend'] == 1]['total_activity_rate'].mean(),
            'weekday_avg_activity': features_df[features_df['is_weekend'] == 0]['total_activity_rate'].mean()
        }
    }
    
    return analysis

def main():
    """Main function for running data analysis"""
    print("Smart Break Reminder - Data Analysis Tool")
    print("=" * 40)
    
    # Load data
    data = load_activity_data()
    
    if not data:
        print("No activity data found. Start the application to collect data first.")
        return
    
    print(f"Loaded {len(data)} activity data points")
    
    # Create activity report
    print("\nGenerating activity report...")
    report_file = create_activity_report(data)
    
    # Analyze break patterns
    print("\nAnalyzing break patterns...")
    patterns = analyze_break_patterns(data)
    
    if patterns:
        print("\nBreak Pattern Analysis:")
        print("-" * 25)
        print(f"Total Sessions: {patterns['total_sessions']}")
        print(f"Avg Session Duration: {patterns['avg_session_duration']:.1f} hours")
        print(f"Avg Time Between Breaks: {patterns['avg_time_between_breaks']:.1f} minutes")
        print(f"High Fatigue Sessions: {patterns['high_fatigue_sessions']}")
        print(f"Most Active Hour: {patterns['most_active_hours']:02d}:00")
        
        weekend_data = patterns['weekend_vs_weekday']
        print(f"Weekend Activity: {weekend_data['weekend_avg_activity']:.1f}")
        print(f"Weekday Activity: {weekend_data['weekday_avg_activity']:.1f}")

if __name__ == "__main__":
    main()
