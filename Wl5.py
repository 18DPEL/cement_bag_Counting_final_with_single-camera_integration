import sys
import cv2
import json
import os
import queue
import time
import threading
import gc
import psutil
import traceback
import random
import sqlite3
import pandas as pd
import openpyxl
import torch
from datetime import datetime
from collections import defaultdict, deque
from ultralytics import YOLO
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QLabel, QComboBox, QLineEdit, QGroupBox, 
                             QSpinBox, QDoubleSpinBox, QCheckBox, QFileDialog, QMessageBox,
                             QSizePolicy, QScrollArea, QSplitter, QTabWidget, QTableWidget,
                             QTableWidgetItem, QHeaderView, QTextEdit, QDialog, QListWidget,
                             QListWidgetItem, QDialogButtonBox, QInputDialog, QSystemTrayIcon,
                             QMenu)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, pyqtSlot, QSize, QTimer, QSharedMemory
from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont, QIcon, QAction
from threading import Lock, Semaphore

# =========================
# Application Constants
# =========================
APP_NAME = "BeltCounter"
APP_VERSION = "2.0.0"

# =========================
# Instance Manager
# =========================
class InstanceManager:
    """Manages multiple instances with resource isolation"""
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            self._initialized = True
            self._instances = {}
            self._next_instance_id = 1
            self._max_instances = 5
            self._resource_semaphore = Semaphore(self._max_instances)
            self._instance_lock = threading.Lock()
            
            # Create instances directory
            self._instances_dir = os.path.join(os.getcwd(), "instances")
            os.makedirs(self._instances_dir, exist_ok=True)
    
    def create_instance(self, camera_source=None, instance_name=None):
        """Create a new isolated instance"""
        with self._resource_semaphore:
            with self._instance_lock:
                instance_id = self._next_instance_id
                self._next_instance_id += 1
                
                # Create instance configuration
                instance_data = {
                    'id': instance_id,
                    'name': instance_name or f"Instance {instance_id}",
                    'camera_source': camera_source,
                    'status': 'stopped',
                    'pid': os.getpid(),
                    'created': datetime.now().isoformat(),
                    'resource_usage': {
                        'cpu_percent': 0,
                        'memory_mb': 0,
                        'gpu_memory_mb': 0
                    }
                }
                
                # Create instance directory
                instance_dir = os.path.join(self._instances_dir, f"instance_{instance_id}")
                os.makedirs(instance_dir, exist_ok=True)
                
                # Instance-specific paths
                instance_data['paths'] = {
                    'config': os.path.join(instance_dir, "config.json"),
                    'database': os.path.join(instance_dir, "database.db"),
                    'recordings': os.path.join(instance_dir, "recordings"),
                    'logs': os.path.join(instance_dir, "logs")
                }
                
                # Create subdirectories
                for path in instance_data['paths'].values():
                    if path.endswith('/') or 'recordings' in path or 'logs' in path:
                        os.makedirs(path, exist_ok=True)
                
                self._instances[instance_id] = instance_data
                
                # Initialize default config
                self._init_instance_config(instance_id)
                
                return instance_id
    
    def _init_instance_config(self, instance_id):
        """Initialize instance configuration"""
        instance = self._instances[instance_id]
        config_path = instance['paths']['config']
        
        if not os.path.exists(config_path):
            default_config = {
                'instance_id': instance_id,
                'instance_name': instance['name'],
                'camera_source': instance['camera_source'] or "rtsp://admin:Admin%4012345@192.168.53.202:554/cam/realmonitor?channel=1&subtype=0",
                'model_path': self._get_default_model_path(),
                'roi': None,
                'axis': 'y',
                'forward_positive': True,
                'target_value': 0,
                'wagon_number': "Unknown",
                'loading_point': "Unknown",
                'frame_width': 640,
                'frame_height': 480,
                'conf_thresh': 0.5,
                'iou_thresh': 0.45,
                'last_updated': datetime.now().isoformat()
            }
            
            with open(config_path, 'w') as f:
                json.dump(default_config, f, indent=2)
    
    def _get_default_model_path(self):
        """Get default model path with resource_path support"""
        # Specific path provided by user
        user_path = r"C:\Users\ayuba\Downloads\best (21).pt"
        if os.path.exists(user_path):
            return user_path
            
        if hasattr(sys, '_MEIPASS'):
            return os.path.join(sys._MEIPASS, "best.pt")
        return "best.pt"
    
    def get_instance(self, instance_id):
        """Get instance data"""
        with self._instance_lock:
            return self._instances.get(instance_id)
    
    def get_all_instances(self):
        """Get all instances"""
        with self._instance_lock:
            return list(self._instances.values())
    
    def update_instance_status(self, instance_id, status, resource_usage=None):
        """Update instance status and resource usage"""
        with self._instance_lock:
            if instance_id in self._instances:
                self._instances[instance_id]['status'] = status
                if resource_usage:
                    self._instances[instance_id]['resource_usage'].update(resource_usage)
    
    def remove_instance(self, instance_id):
        """Remove an instance"""
        with self._instance_lock:
            if instance_id in self._instances:
                del self._instances[instance_id]
                self._resource_semaphore.release()
                return True
        return False
    
    def get_available_resources(self):
        """Get available system resources"""
        try:
            cpu_percent = psutil.cpu_percent(interval=0.1)
            memory = psutil.virtual_memory()
            
            # Check GPU memory if available
            gpu_memory = 0
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024
            
            return {
                'cpu_percent': cpu_percent,
                'memory_percent': memory.percent,
                'memory_available_mb': memory.available / 1024 / 1024,
                'gpu_memory_mb': gpu_memory,
                'active_instances': len(self._instances),
                'max_instances': self._max_instances
            }
        except Exception as e:
            return {
                'cpu_percent': 0,
                'memory_percent': 0,
                'memory_available_mb': 0,
                'gpu_memory_mb': 0,
                'active_instances': len(self._instances),
                'max_instances': self._max_instances
            }

# =========================
# Custom ComboBox that ignores wheel events
# =========================
class NoScrollComboBox(QComboBox):
    """ComboBox that doesn't respond to mouse wheel scrolling to prevent accidental selection changes"""
    def wheelEvent(self, event):
        event.ignore()

class NoScrollSpinBox(QSpinBox):
    """SpinBox that doesn't respond to mouse wheel scrolling to prevent accidental value changes"""
    def wheelEvent(self, event):
        event.ignore()

# =========================
# Single Application Instance Check
# =========================
class SingleApplication:
    """Ensures only one main application instance runs"""
    
    def __init__(self, app_name):
        self.app_name = app_name
        self.shared_memory = QSharedMemory(app_name)
        
    def is_running(self):
        """Check if another instance is already running"""
        if self.shared_memory.attach():
            return True
        return self.shared_memory.create(1)
    
    def cleanup(self):
        """Clean up shared memory"""
        if self.shared_memory.isAttached():
            self.shared_memory.detach()

# =========================
# Instance Selection Dialog
# =========================
class InstanceSelectionDialog(QDialog):
    """Dialog for selecting or creating instances"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} - Select Instance")
        self.setMinimumSize(500, 400)
        self.selected_instance_id = None
        self.instance_manager = InstanceManager()
        self.init_ui()
        
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        # Title
        title_label = QLabel(f"{APP_NAME} v{APP_VERSION}")
        title_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #4A90E2;")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title_label)
        
        # System resources info
        resources = self.instance_manager.get_available_resources()
        resources_text = (
            f"CPU: {resources['cpu_percent']:.1f}% | "
            f"Memory: {resources['memory_available_mb']:.0f}MB available | "
            f"Active Instances: {resources['active_instances']}/{resources['max_instances']}"
        )
        resources_label = QLabel(resources_text)
        resources_label.setStyleSheet("font-size: 10px; color: #666; padding: 5px;")
        layout.addWidget(resources_label)
        
        # Existing instances list
        layout.addWidget(QLabel("Existing Instances:"))
        self.instances_list = QListWidget()
        self.instances_list.itemDoubleClicked.connect(self.accept_selection)
        layout.addWidget(self.instances_list)
        
        # Load existing instances
        self.load_instances()
        
        # New instance section
        layout.addWidget(QLabel("Create New Instance:"))
        
        # Instance name
        name_layout = QHBoxLayout()
        name_layout.addWidget(QLabel("Instance Name:"))
        self.instance_name_edit = QLineEdit()
        self.instance_name_edit.setPlaceholderText("Enter instance name")
        name_layout.addWidget(self.instance_name_edit)
        layout.addLayout(name_layout)
        
        # Camera selection
        camera_layout = QHBoxLayout()
        camera_layout.addWidget(QLabel("Camera Source:"))
        self.camera_combo = NoScrollComboBox()
        self.camera_combo.addItems([
            "Camera 1 - RTSP Stream 1",
            "Camera 2 - RTSP Stream 2", 
            "Camera 3 - RTSP Stream 3",
            "Camera 4 - RTSP Stream 4",
            "Custom RTSP"
        ])
        camera_layout.addWidget(self.camera_combo)
        layout.addLayout(camera_layout)
        
        # Custom RTSP input
        self.custom_rtsp_edit = QLineEdit()
        self.custom_rtsp_edit.setPlaceholderText("Enter custom RTSP URL")
        self.custom_rtsp_edit.setVisible(False)
        layout.addWidget(self.custom_rtsp_edit)
        
        self.camera_combo.currentTextChanged.connect(self.on_camera_changed)
        
        # Buttons
        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | 
            QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self.create_new_instance)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)
        
    def on_camera_changed(self, text):
        self.custom_rtsp_edit.setVisible("Custom" in text)
        
    def load_instances(self):
        """Load existing instances"""
        self.instances_list.clear()
        instances = self.instance_manager.get_all_instances()
        
        for instance in instances:
            item_text = (
                f"{instance['name']} (ID: {instance['id']}) | "
                f"Status: {instance['status']} | "
                f"Created: {datetime.fromisoformat(instance['created']).strftime('%Y-%m-%d %H:%M')}"
            )
            item = QListWidgetItem(item_text)
            item.setData(Qt.ItemDataRole.UserRole, instance['id'])
            self.instances_list.addItem(item)
            
    def accept_selection(self, item):
        """Accept selected instance"""
        self.selected_instance_id = item.data(Qt.ItemDataRole.UserRole)
        self.accept()
        
    def create_new_instance(self):
        """Create a new instance"""
        instance_name = self.instance_name_edit.text().strip()
        if not instance_name:
            QMessageBox.warning(self, "Warning", "Please enter an instance name")
            return
            
        # Get camera source
        camera_text = self.camera_combo.currentText()
        if "Custom" in camera_text:
            camera_source = self.custom_rtsp_edit.text().strip()
            if not camera_source:
                QMessageBox.warning(self, "Warning", "Please enter a camera RTSP URL")
                return
        else:
            # Map to actual RTSP URLs
            camera_sources = {
                "Camera 1 - RTSP Stream 1": "rtsp://admin:Admin%4012345@192.168.53.127:554/cam/realmonitor?channel=1&subtype=0",
                "Camera 2 - RTSP Stream 2": "rtsp://admin:Admin%4012345@192.168.53.202:554/cam/realmonitor?channel=1&subtype=0",
                "Camera 3 - RTSP Stream 3": "rtsp://admin:Admin%4012345@192.168.53.126:554/cam/realmonitor?channel=1&subtype=0",
                "Camera 4 - RTSP Stream 4": "rtsp://localhost:8554/mystream",
            }
            camera_source = camera_sources.get(camera_text, "")
        
        # Check resource availability
        resources = self.instance_manager.get_available_resources()
        if resources['active_instances'] >= resources['max_instances']:
            QMessageBox.warning(self, "Resource Limit", 
                               f"Maximum instances ({resources['max_instances']}) reached. "
                               "Please stop another instance first.")
            return
            
        # Create instance
        instance_id = self.instance_manager.create_instance(camera_source, instance_name)
        self.selected_instance_id = instance_id
        self.accept()

# =========================
# Thread-Safe Database Handler
# =========================
class DatabaseHandler:
    def __init__(self, db_file):
        self.db_file = db_file
        self.lock = threading.Lock()
        self.init_database()
        
    def get_connection(self):
        """Get a new database connection with thread safety settings"""
        conn = sqlite3.connect(self.db_file, timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn
        
    def init_database(self):
        """Initialize database with required tables"""
        with self.lock:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            try:
                # Create sessions table
                cursor.execute('''
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_start_date TEXT NOT NULL,
                    session_start_time TEXT NOT NULL,
                    session_end_date TEXT,
                    session_end_time TEXT,
                    target_set_date TEXT,
                    target_set_time TEXT,
                    target_value INTEGER DEFAULT 0,
                    target_reached_date TEXT,
                    target_reached_time TEXT,
                    final_count INTEGER DEFAULT 0,
                    target_reached BOOLEAN DEFAULT 0,
                    duration_seconds INTEGER,
                    wagon_number TEXT DEFAULT 'Unknown',
                    loading_point TEXT DEFAULT 'Unknown',
                    status TEXT DEFAULT 'completed'
                )
                ''')
                
                # Create count_logs table
                cursor.execute('''
                CREATE TABLE IF NOT EXISTS count_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER,
                    timestamp TEXT NOT NULL,
                    current_count INTEGER NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions (session_id)
                )
                ''')
                
                # Create target_logs table
                cursor.execute('''
                CREATE TABLE IF NOT EXISTS target_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER,
                    target_set_date TEXT NOT NULL,
                    target_set_time TEXT NOT NULL,
                    target_value INTEGER NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions (session_id)
                )
                ''')
                
                conn.commit()
                    
            except Exception as e:
                print(f"Database init error: {e}")
                conn.rollback()
            finally:
                conn.close()
        
    def create_session(self, target_value=0, wagon_number="Unknown", loading_point="Unknown"):
        """Create a new counting session"""
        with self.lock:
            now = datetime.now()
            session_start_date = now.strftime("%Y-%m-%d")
            session_start_time = now.strftime("%H:%M:%S")
            
            conn = self.get_connection()
            cursor = conn.cursor()
            
            try:
                cursor.execute('''
                INSERT INTO sessions (session_start_date, session_start_time, wagon_number, loading_point, status, target_value)
                VALUES (?, ?, ?, ?, ?, ?)
                ''', (session_start_date, session_start_time, wagon_number, loading_point, 'running', target_value))
                
                session_id = cursor.lastrowid
                
                if target_value > 0:
                    target_set_date = now.strftime("%Y-%m-%d")
                    target_set_time = now.strftime("%H:%M:%S")
                    
                    cursor.execute('''
                    INSERT INTO target_logs (session_id, target_set_date, target_set_time, target_value)
                    VALUES (?, ?, ?, ?)
                    ''', (session_id, target_set_date, target_set_time, target_value))
                    
                conn.commit()
                return session_id
                
            except Exception as e:
                print(f"Create session error: {e}")
                conn.rollback()
                return None
            finally:
                conn.close()
    
    def log_target_set(self, session_id, target_value):
        """Log when target value is set"""
        with self.lock:
            now = datetime.now()
            target_set_date = now.strftime("%Y-%m-%d")
            target_set_time = now.strftime("%H:%M:%S")
            
            conn = self.get_connection()
            cursor = conn.cursor()
            
            try:
                cursor.execute('''
                INSERT INTO target_logs (session_id, target_set_date, target_set_time, target_value)
                VALUES (?, ?, ?, ?)
                ''', (session_id, target_set_date, target_set_time, target_value))
                
                cursor.execute('''
                UPDATE sessions 
                SET target_set_date = ?, target_set_time = ?, target_value = ?
                WHERE session_id = ?
                ''', (target_set_date, target_set_time, target_value, session_id))
                
                conn.commit()
            except Exception as e:
                print(f"Log target set error: {e}")
                conn.rollback()
            finally:
                conn.close()
    
    def log_target_reached(self, session_id, final_count):
        """Log when target is reached"""
        with self.lock:
            now = datetime.now()
            target_reached_date = now.strftime("%Y-%m-%d")
            target_reached_time = now.strftime("%H:%M:%S")
            
            conn = self.get_connection()
            cursor = conn.cursor()
            
            try:
                cursor.execute('''
                UPDATE sessions 
                SET target_reached_date = ?, target_reached_time = ?, 
                    final_count = ?, target_reached = 1
                WHERE session_id = ?
                ''', (target_reached_date, target_reached_time, final_count, session_id))
                
                conn.commit()
            except Exception as e:
                print(f"Log target reached error: {e}")
                conn.rollback()
            finally:
                conn.close()
    
    def update_session_end(self, session_id, final_count, target_reached=False, loading_point=None):
        """Update session with end time and final count"""
        with self.lock:
            now = datetime.now()
            session_end_date = now.strftime("%Y-%m-%d")
            session_end_time = now.strftime("%H:%M:%S")
            
            conn = self.get_connection()
            cursor = conn.cursor()
            
            try:
                cursor.execute('SELECT session_start_date, session_start_time FROM sessions WHERE session_id = ?', (session_id,))
                start_data = cursor.fetchone()
                
                if start_data:
                    session_start_date, session_start_time_str = start_data
                    start_datetime = datetime.strptime(f"{session_start_date} {session_start_time_str}", "%Y-%m-%d %H:%M:%S")
                    end_datetime = datetime.strptime(f"{session_end_date} {session_end_time}", "%Y-%m-%d %H:%M:%S")
                    duration_seconds = int((end_datetime - start_datetime).total_seconds())
                    
                    if loading_point and loading_point != "Unknown":
                        cursor.execute('''
                        UPDATE sessions 
                        SET session_end_date = ?, session_end_time = ?, final_count = ?, 
                            target_reached = ?, duration_seconds = ?, loading_point = ?, status = 'completed'
                        WHERE session_id = ?
                        ''', (session_end_date, session_end_time, final_count, 
                            1 if target_reached else 0, duration_seconds, loading_point, session_id))
                    else:
                        cursor.execute('''
                        UPDATE sessions 
                        SET session_end_date = ?, session_end_time = ?, final_count = ?, 
                            target_reached = ?, duration_seconds = ?, status = 'completed'
                        WHERE session_id = ?
                        ''', (session_end_date, session_end_time, final_count, 
                            1 if target_reached else 0, duration_seconds, session_id))
                    
                conn.commit()
            except Exception as e:
                print(f"Update session end error: {e}")
                conn.rollback()
            finally:
                conn.close()
    
    def log_count_update(self, session_id, current_count):
        """Log periodic count updates"""
        with self.lock:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            conn = self.get_connection()
            cursor = conn.cursor()
            
            try:
                cursor.execute('''
                INSERT INTO count_logs (session_id, timestamp, current_count)
                VALUES (?, ?, ?)
                ''', (session_id, timestamp, current_count))
                
                conn.commit()
            except Exception as e:
                print(f"Log count update error: {e}")
                conn.rollback()
            finally:
                conn.close()
    
    def get_all_sessions(self):
        """Retrieve all sessions for display/export"""
        with self.lock:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            try:
                cursor.execute('''
                SELECT 
                    session_id,
                    session_start_date,
                    session_start_time,
                    session_end_date,
                    session_end_time,
                    target_set_date,
                    target_set_time,
                    target_value,
                    target_reached_date,
                    target_reached_time,
                    final_count,
                    CASE WHEN target_reached = 1 THEN 'Yes' ELSE 'No' END as target_reached,
                    duration_seconds,
                    wagon_number,
                    loading_point,
                    status
                FROM sessions
                ORDER BY session_id DESC
                ''')
                
                sessions = cursor.fetchall()
                columns = [description[0] for description in cursor.description]
                return sessions, columns
                
            except Exception as e:
                print(f"Get all sessions error: {e}")
                return [], []
            finally:
                conn.close()
    
    def export_to_excel(self, filename):
        """Export all sessions and count logs to Excel"""
        try:
            sessions, session_columns = self.get_all_sessions()
            
            with self.lock:
                conn = self.get_connection()
                
                with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                    sessions_df = pd.DataFrame(sessions, columns=session_columns)
                    sessions_df.to_excel(writer, sheet_name='Sessions', index=False)
                    
                    count_logs_df = pd.read_sql_query('''
                        SELECT 
                            cl.log_id,
                            cl.session_id,
                            cl.timestamp,
                            cl.current_count,
                            s.target_value,
                            s.wagon_number,
                            s.loading_point
                        FROM count_logs cl
                        JOIN sessions s ON cl.session_id = s.session_id
                        ORDER BY cl.session_id, cl.timestamp
                    ''', conn)
                    
                    if not count_logs_df.empty:
                        count_logs_df.to_excel(writer, sheet_name='Count_Logs', index=False)
                    
                    target_logs_df = pd.read_sql_query('''
                        SELECT 
                            tl.log_id,
                            tl.session_id,
                            tl.target_set_date,
                            tl.target_set_time,
                            tl.target_value,
                            s.wagon_number,
                            s.loading_point
                        FROM target_logs tl
                        JOIN sessions s ON tl.session_id = s.session_id
                        ORDER BY tl.session_id, tl.target_set_date, tl.target_set_time
                    ''', conn)
                    
                    if not target_logs_df.empty:
                        target_logs_df.to_excel(writer, sheet_name='Target_Logs', index=False)
                    
                    if sessions:
                        summary_data = {
                            'Total Sessions': [len(sessions)],
                            'Sessions with Target Reached': [sum(1 for s in sessions if s[11] == 'Yes')],
                            'Total Counted Objects': [sum(s[10] for s in sessions if s[10] is not None)],
                            'Average Duration (seconds)': [int(sum(s[12] for s in sessions if s[12] is not None) / len(sessions)) if sessions else 0],
                            'Unique Wagon Numbers': [len(set(s[13] for s in sessions if s[13]))],
                            'Unique Loading Points': [len(set(s[14] for s in sessions if s[14] and s[14] != 'Unknown'))]
                        }
                    else:
                        summary_data = {
                            'Total Sessions': [0],
                            'Sessions with Target Reached': [0],
                            'Total Counted Objects': [0],
                            'Average Duration (seconds)': [0],
                            'Unique Wagon Numbers': [0],
                            'Unique Loading Points': [0]
                        }
                        
                    summary_df = pd.DataFrame(summary_data)
                    summary_df.to_excel(writer, sheet_name='Summary', index=False)
                
                conn.close()
                return True, f"Data exported successfully to {filename}"
                
        except Exception as e:
            return False, f"Export failed: {str(e)}"
    
    def cleanup_old_logs(self, count_logs_days=7, sessions_days=30):
        """
        Automatically cleanup old database records to prevent unbounded growth.
        
        Args:
            count_logs_days: Delete count_logs older than this many days (default: 7)
            sessions_days: Delete completed sessions older than this many days (default: 30)
        
        Returns:
            Tuple of (count_logs_deleted, sessions_deleted, target_logs_deleted)
        """
        with self.lock:
            conn = self.get_connection()
            cursor = conn.cursor()
            
            try:
                # Calculate cutoff dates
                from datetime import timedelta
                count_logs_cutoff = (datetime.now() - timedelta(days=count_logs_days)).strftime("%Y-%m-%d %H:%M:%S")
                sessions_cutoff = (datetime.now() - timedelta(days=sessions_days)).strftime("%Y-%m-%d")
                
                # Get counts before deletion for logging
                cursor.execute('SELECT COUNT(*) FROM count_logs WHERE timestamp < ?', (count_logs_cutoff,))
                count_logs_to_delete = cursor.fetchone()[0]
                
                cursor.execute('''
                    SELECT COUNT(*) FROM sessions 
                    WHERE status = 'completed' 
                    AND session_end_date IS NOT NULL 
                    AND session_end_date < ?
                ''', (sessions_cutoff,))
                sessions_to_delete = cursor.fetchone()[0]
                
                # Get session IDs to be deleted (for cleaning related records)
                cursor.execute('''
                    SELECT session_id FROM sessions 
                    WHERE status = 'completed' 
                    AND session_end_date IS NOT NULL 
                    AND session_end_date < ?
                ''', (sessions_cutoff,))
                old_session_ids = [row[0] for row in cursor.fetchall()]
                
                # Delete old count_logs by timestamp
                cursor.execute('DELETE FROM count_logs WHERE timestamp < ?', (count_logs_cutoff,))
                
                # Delete target_logs for old sessions
                target_logs_deleted = 0
                if old_session_ids:
                    placeholders = ','.join('?' * len(old_session_ids))
                    cursor.execute(f'SELECT COUNT(*) FROM target_logs WHERE session_id IN ({placeholders})', old_session_ids)
                    target_logs_deleted = cursor.fetchone()[0]
                    cursor.execute(f'DELETE FROM target_logs WHERE session_id IN ({placeholders})', old_session_ids)
                
                # Delete old completed sessions
                cursor.execute('''
                    DELETE FROM sessions 
                    WHERE status = 'completed' 
                    AND session_end_date IS NOT NULL 
                    AND session_end_date < ?
                ''', (sessions_cutoff,))
                
                conn.commit()
                
                print(f"[DB Cleanup] Deleted: {count_logs_to_delete} count_logs, {sessions_to_delete} sessions, {target_logs_deleted} target_logs")
                
                return count_logs_to_delete, sessions_to_delete, target_logs_deleted
                
            except Exception as e:
                print(f"Database cleanup error: {e}")
                conn.rollback()
                return 0, 0, 0
            finally:
                conn.close()

# =========================
# Enhanced Frame Capture Thread with Infinite Reconnection
# =========================
class FrameCaptureThread(QThread):
    new_frame_signal = pyqtSignal(object)
    stream_status_signal = pyqtSignal(bool, str)
    reconnection_signal = pyqtSignal(int, float)  # New signal: (attempt_count, next_delay)
    
    def __init__(self, video_source, frame_queue_size=10, show_connection_status=False):
        super().__init__()
        self.video_source = video_source
        self.frame_queue = queue.Queue(maxsize=frame_queue_size)
        self.running = False
        self.is_stream_active = False
        self.show_connection_status = show_connection_status
        self.FRAME_WIDTH = 640
        self.FRAME_HEIGHT = 480
        
        # Exponential backoff reconnection settings
        self.base_reconnect_delay = 1.0  # Start with 1 second
        self.max_reconnect_delay = 60.0  # Max 60 seconds between retries
        self.current_reconnect_delay = self.base_reconnect_delay
        self.connection_attempts = 0
        self.consecutive_frame_errors = 0
        self.max_consecutive_frame_errors = 10  # Errors before triggering reconnect
    
    def reset_reconnect_delay(self):
        """Reset backoff delay after successful connection"""
        self.current_reconnect_delay = self.base_reconnect_delay
        self.connection_attempts = 0
        self.consecutive_frame_errors = 0
    
    def get_next_reconnect_delay(self):
        """Calculate next delay using exponential backoff"""
        delay = self.current_reconnect_delay
        self.current_reconnect_delay = min(
            self.current_reconnect_delay * 2, 
            self.max_reconnect_delay
        )
        return delay
    
    def run(self):
        self.running = True
        
        while self.running:
            cap = None
            try:
                self.connection_attempts += 1
                print(f"[RTSP] Connection attempt #{self.connection_attempts} to {self.video_source}")
                
                cap = cv2.VideoCapture(self.video_source, cv2.CAP_FFMPEG)
                
                if not cap.isOpened():
                    print(f"[RTSP] Failed to open stream {self.video_source}")
                    if self.show_connection_status:
                        self.stream_status_signal.emit(False, self.video_source)
                    
                    # Exponential backoff before retry
                    delay = self.get_next_reconnect_delay()
                    self.reconnection_signal.emit(self.connection_attempts, delay)
                    print(f"[RTSP] Retrying in {delay:.1f}s...")
                    
                    # Sleep in small increments to allow for stop signal
                    sleep_start = time.time()
                    while self.running and (time.time() - sleep_start) < delay:
                        time.sleep(0.5)
                    continue
                
                # Connection successful - reset backoff
                self.reset_reconnect_delay()
                
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_FPS, 15)
                
                if self.show_connection_status:
                    self.stream_status_signal.emit(True, self.video_source)
                self.is_stream_active = True
                print(f"[RTSP] Successfully connected to {self.video_source}")
                
                # Read first frame
                ret, frame = cap.read()
                if ret:
                    frame = cv2.resize(frame, (self.FRAME_WIDTH, self.FRAME_HEIGHT))
                    self.new_frame_signal.emit(frame)
                    try:
                        self.frame_queue.put(frame, timeout=1)
                    except queue.Full:
                        pass
                
                # Main frame capture loop
                while self.running:
                    ret, frame = cap.read()
                    if not ret:
                        self.consecutive_frame_errors += 1
                        print(f"[RTSP] Frame grab failed ({self.consecutive_frame_errors}/{self.max_consecutive_frame_errors})")
                        
                        if self.consecutive_frame_errors >= self.max_consecutive_frame_errors:
                            print(f"[RTSP] Too many frame errors, attempting reconnection...")
                            break  # Break inner loop to trigger reconnection
                        
                        time.sleep(0.5)
                        continue
                    
                    # Reset frame error count on success
                    self.consecutive_frame_errors = 0
                    
                    frame = cv2.resize(frame, (self.FRAME_WIDTH, self.FRAME_HEIGHT))
                    self.new_frame_signal.emit(frame)
                    
                    try:
                        if self.frame_queue.full():
                            self.frame_queue.get_nowait()
                        self.frame_queue.put(frame, timeout=1)
                    except queue.Full:
                        pass
                    except Exception as e:
                        print(f"[RTSP] Error adding frame to queue: {e}")
                
            except Exception as e:
                print(f"[RTSP] Error in frame capture thread: {e}")
            finally:
                if cap is not None:
                    cap.release()
                if self.show_connection_status:
                    self.stream_status_signal.emit(False, self.video_source)
                self.is_stream_active = False
            
            # If we exited the inner loop but still running, wait before reconnect
            if self.running:
                delay = self.get_next_reconnect_delay()
                self.reconnection_signal.emit(self.connection_attempts, delay)
                print(f"[RTSP] Stream disconnected. Reconnecting in {delay:.1f}s...")
                
                sleep_start = time.time()
                while self.running and (time.time() - sleep_start) < delay:
                    time.sleep(0.5)
        
        print(f"[RTSP] Frame capture thread stopped for {self.video_source}")
    
    def stop(self):
        self.running = False
        self.wait(2000)
    
    def get_frame(self):
        try:
            return self.frame_queue.get_nowait()
        except queue.Empty:
            return None

# =========================
# Resource-Aware Video Thread
# =========================
class ResourceAwareVideoThread(QThread):
    change_pixmap_signal = pyqtSignal(QImage)
    update_count_signal = pyqtSignal(int)
    update_info_signal = pyqtSignal(str)
    connection_status_signal = pyqtSignal(bool, str)
    recording_status_signal = pyqtSignal(bool, str)
    target_reached_signal = pyqtSignal(int, int)
    counting_status_signal = pyqtSignal(bool)
    resource_update_signal = pyqtSignal(dict)
    
    def __init__(self, instance_id, instance_config, parent=None):
        super().__init__(parent)
        self.instance_id = instance_id
        self.instance_config = instance_config
        self.instance_manager = InstanceManager()
        
        # Thread control
        self.run_flag = True
        self.paused = False
        self.edit_mode = False
        
        # Configuration
        self.video_source = instance_config.get('camera_source')
        self.model_path = instance_config.get('model_path')
        self.class_filter = None
        self.conf_thresh = instance_config.get('conf_thresh', 0.5)
        self.iou_thresh = instance_config.get('iou_thresh', 0.45)
        self.tracker = "bytetrack.yaml"
        self.axis = instance_config.get('axis', 'y')
        self.forward_positive = instance_config.get('forward_positive', True)
        
        # State management
        self.roi = instance_config.get('roi')
        self.obj_state = {}
        self.max_obj_state_size = 2000
        self.count_value = 0
        self.target_value = instance_config.get('target_value', 0)
        self.target_reached = False
        self.wagon_number = instance_config.get('wagon_number', "Unknown")
        self.loading_point = instance_config.get('loading_point', "Unknown")
        
        # Database
        self.current_session_id = None
        self.last_logged_count = 0
        self.log_count_interval = 5
        
        # Thread safety
        self.state_lock = Lock()
        self.frame_lock = Lock()
        
        # UI interaction
        self.dragging = False
        self.resizing = False
        self.drag_offset = (0, 0)
        self.resize_corner = None
        self.mouse_down_pt = None
        self.handle_size = 10
        
        # Components
        self.cap_thread = None
        self.model = None
        
        # Recording
        self.recording = False
        self.video_writer = None
        self.recording_filename = None
        self.recording_start_time = None
        self.recording_split_interval = 3600  # Split recording every 1 hour (3600 seconds)
        self.recording_segment = 0  # Track current segment number
        
        # Frame dimensions
        self.FRAME_WIDTH = instance_config.get('frame_width', 640)
        self.FRAME_HEIGHT = instance_config.get('frame_height', 480)
        
        # Resource management
        self.last_resource_update = 0
        self.resource_update_interval = 2  # Update every 2 seconds
        self.memory_cleanup_interval = 30
        
        # Create directories
        self.recordings_dir = self.instance_config['paths']['recordings']
        if not os.path.exists(self.recordings_dir):
            os.makedirs(self.recordings_dir)
            
        # Database handler
        self.db_handler = DatabaseHandler(self.instance_config['paths']['database'])
        
        # Initialize with resource limits
        self.set_resource_limits()
        
    def set_resource_limits(self):
        """Set resource limits based on number of active instances"""
        active_instances = len(self.instance_manager.get_all_instances())
        
        # Adjust parameters based on instance count
        if active_instances > 3:
            self.FRAME_WIDTH = 480
            self.FRAME_HEIGHT = 360
            self.conf_thresh = min(self.conf_thresh + 0.1, 0.8)  # Higher threshold for less processing
        elif active_instances > 1:
            self.FRAME_WIDTH = 560
            self.FRAME_HEIGHT = 420
    
    def safe_cleanup(self):
        """Comprehensive cleanup method"""
        try:
            self.run_flag = False
            self.paused = True
            
            self.stop_recording()
            
            if self.cap_thread is not None:
                self.cap_thread.stop()
                
            with self.state_lock:
                self.obj_state.clear()
                
            gc.collect()
            
            # Update instance status
            self.instance_manager.update_instance_status(self.instance_id, 'stopped')
            
        except Exception as e:
            print(f"Error during safe_cleanup: {e}")
    
    def update_resources(self):
        """Update and emit resource usage"""
        try:
            current_time = time.time()
            if current_time - self.last_resource_update < self.resource_update_interval:
                return
                
            self.last_resource_update = current_time
            
            process = psutil.Process()
            memory_mb = process.memory_info().rss / 1024 / 1024
            cpu_percent = process.cpu_percent()
            
            resource_usage = {
                'cpu_percent': cpu_percent,
                'memory_mb': memory_mb,
                'gpu_memory_mb': 0
            }
            
            # Check GPU memory if available
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.memory_allocated() / 1024 / 1024
                resource_usage['gpu_memory_mb'] = gpu_memory
            
            # Update instance manager
            self.instance_manager.update_instance_status(
                self.instance_id, 
                'running' if self.run_flag else 'stopped',
                resource_usage
            )
            
            # Emit for UI update
            self.resource_update_signal.emit(resource_usage)
            
            # Auto-adjust based on memory usage
            if memory_mb > 800:
                self.perform_light_cleanup()
                
        except Exception as e:
            print(f"Resource update error: {e}")
    
    def perform_light_cleanup(self):
        """Perform light memory cleanup"""
        try:
            with self.state_lock:
                if len(self.obj_state) > 1000:
                    keys_to_keep = list(self.obj_state.keys())[-500:]
                    self.obj_state = {k: self.obj_state[k] for k in keys_to_keep}
            
            gc.collect()
            
        except Exception as e:
            print(f"Light cleanup error: {e}")
    
    def set_target_value(self, target):
        self.target_value = target
        self.target_reached = False
        self.update_info_signal.emit(f"Target value set to: {target}")
        
        if self.current_session_id is not None and target > 0:
            self.db_handler.log_target_set(self.current_session_id, target)
    
    def set_wagon_number(self, wagon_number):
        self.wagon_number = wagon_number
        self.update_info_signal.emit(f"Wagon number set to: {wagon_number}")
    
    def set_loading_point(self, loading_point):
        self.loading_point = loading_point
        self.update_info_signal.emit(f"Loading point set to: {loading_point}")
    
    def start_recording(self):
        if not self.recording:
            try:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                wagon_prefix = f"wagon_{self.wagon_number}_" if self.wagon_number != "Unknown" else ""
                
                # Include segment number in filename for auto-split support
                segment_suffix = f"_seg{self.recording_segment}" if self.recording_segment > 0 else ""
                
                self.recording_filename = os.path.join(
                    self.recordings_dir, 
                    f"{wagon_prefix}recording_{timestamp}{segment_suffix}.mp4"
                )
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                self.video_writer = cv2.VideoWriter(
                    self.recording_filename, 
                    fourcc, 
                    15.0,
                    (self.FRAME_WIDTH, self.FRAME_HEIGHT)
                )
                
                if self.video_writer.isOpened():
                    self.recording = True
                    self.recording_start_time = time.time()  # Track when recording started
                    self.recording_status_signal.emit(
                        True, 
                        f"Recording started - Wagon: {self.wagon_number}, Loading Point: {self.loading_point}, Segment: {self.recording_segment}"
                    )
                else:
                    self.recording_status_signal.emit(False, "Failed to start recording")
                    
            except Exception as e:
                self.recording_status_signal.emit(False, f"Error starting recording: {e}")
    
    def stop_recording(self):
        if self.recording:
            try:
                if self.video_writer is not None:
                    self.video_writer.release()
                    self.video_writer = None
                
                self.recording = False
                self.recording_start_time = None
                self.recording_segment = 0  # Reset segment counter on full stop
                self.recording_status_signal.emit(
                    False, 
                    f"Recording saved for wagon {self.wagon_number} at {self.loading_point}: {self.recording_filename}"
                )
            except Exception as e:
                self.recording_status_signal.emit(False, f"Error stopping recording: {e}")
    
    def split_recording(self):
        """Split recording to a new file (for auto-split every hour)"""
        if self.recording:
            try:
                # Close current recording
                if self.video_writer is not None:
                    self.video_writer.release()
                    self.video_writer = None
                    self.update_info_signal.emit(f"Auto-split: Saved segment {self.recording_segment} - {self.recording_filename}")
                
                # Increment segment and start new recording
                self.recording_segment += 1
                self.recording = False  # Temporarily set to false so start_recording works
                self.start_recording()
                
            except Exception as e:
                self.update_info_signal.emit(f"Error splitting recording: {e}")
    
    def write_frame_to_recording(self, frame):
        if self.recording:
            try:
                # Check if it's time to split the recording (every hour)
                if self.recording_start_time is not None:
                    elapsed = time.time() - self.recording_start_time
                    if elapsed >= self.recording_split_interval:
                        self.split_recording()
                        return  # Skip this frame, next frame will go to new file
                
                if self.video_writer is not None:
                    self.video_writer.write(frame)
            except Exception as e:
                print(f"Error writing frame to recording: {e}")
    
    def save_config(self):
        """Save configuration to instance config file"""
        try:
            config_path = self.instance_config['paths']['config']
            
            # Update config with current values
            self.instance_config.update({
                'model_path': self.model_path,
                'roi': self.roi,
                'axis': self.axis,
                'forward_positive': self.forward_positive,
                'target_value': self.target_value,
                'wagon_number': self.wagon_number,
                'loading_point': self.loading_point,
                'last_updated': datetime.now().isoformat()
            })
            
            with open(config_path, 'w') as f:
                json.dump(self.instance_config, f, indent=2)
                
            self.update_info_signal.emit(f"Configuration saved for {self.instance_config['name']}")
            
        except Exception as e:
            self.update_info_signal.emit(f"Error saving config: {str(e)}")
    
    def load_config(self):
        """Load configuration from instance config file"""
        try:
            config_path = self.instance_config['paths']['config']
            
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    data = json.load(f)
                
                # Update from saved config
                new_model_path = data.get('model_path')
                if new_model_path and os.path.exists(new_model_path):
                    self.model_path = new_model_path
                elif not self.model_path or not os.path.exists(self.model_path):
                    # Fallback to hardcoded path if current is invalid
                    fallback_path = r"C:\Users\ayuba\Downloads\best (21).pt"
                    if os.path.exists(fallback_path):
                        self.model_path = fallback_path
                
                self.roi = data.get('roi')
                self.axis = data.get('axis', self.axis)
                self.forward_positive = data.get('forward_positive', self.forward_positive)
                self.target_value = data.get('target_value', 0)
                
                # Only load if not already set
                if self.wagon_number == "Unknown":
                    self.wagon_number = data.get('wagon_number', "Unknown")
                if self.loading_point == "Unknown":
                    self.loading_point = data.get('loading_point', "Unknown")
                
                self.update_info_signal.emit(f"Loaded configuration for {self.instance_config['name']}")
                
        except Exception as e:
            self.update_info_signal.emit(f"Error loading config: {str(e)}")
    
    # ROI methods (same as before but adapted)
    def normalize_roi(self, r):
        if r is None:
            return None
        x1, y1, x2, y2 = r
        if x1 > x2: 
            x1, x2 = x2, x1
        if y1 > y2: 
            y1, y2 = y2, y1
        return [x1, y1, x2, y2]
    
    def point_in_rect(self, pt, r):
        if r is None: 
            return False
        x, y = pt
        x1, y1, x2, y2 = r
        return (x1 <= x <= x2) and (y1 <= y <= y2)
    
    def corner_hit(self, pt, r, size=10):
        if r is None: 
            return None
        x, y = pt
        x1, y1, x2, y2 = r
        corners = {
            'tl': (x1, y1),
            'tr': (x2, y1),
            'bl': (x1, y2),
            'br': (x2, y2),
        }
        for name, (cx, cy) in corners.items():
            if abs(x - cx) <= size and abs(y - cy) <= size:
                return name
        return None
    
    def move_roi(self, r, dx, dy, w, h):
        x1, y1, x2, y2 = r
        nx1, ny1 = max(0, min(w-1, x1+dx)), max(0, min(h-1, y1+dy))
        nx2, ny2 = max(0, min(w-1, x2+dx)), max(0, min(h-1, y2+dy))
        return [nx1, ny1, nx2, ny2]
    
    def resize_roi(self, r, corner, pt, frame_w, frame_h, min_size=20):
        x1, y1, x2, y2 = r
        x, y = pt
        if corner == 'tl':
            x1, y1 = x, y
        elif corner == 'tr':
            x2, y1 = x, y
        elif corner == 'bl':
            x1, y2 = x, y
        elif corner == 'br':
            x2, y2 = x, y
        
        x1 = max(0, min(frame_w-1, x1))
        x2 = max(0, min(frame_w-1, x2))
        y1 = max(0, min(frame_h-1, y1))
        y2 = max(0, min(frame_h-1, y2))
        r2 = self.normalize_roi([x1, y1, x2, y2])
        
        if r2 and (r2[2]-r2[0] < min_size or r2[3]-r2[1] < min_size):
            return r
        return r2
    
    def draw_roi(self, frame, r, color=(0, 255, 0)):
        if r is None: 
            return frame
        
        x1, y1, x2, y2 = r
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        if self.edit_mode:
            for (cx, cy) in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
                cv2.rectangle(frame, (cx-self.handle_size, cy-self.handle_size), 
                             (cx+self.handle_size, cy+self.handle_size), color, -1)
        
        if self.axis == 'x':
            cv2.putText(frame, "IN", (x1+5, (y1+y2)//2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, "OUT", (x2-20, (y1+y2)//2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        else:
            cv2.putText(frame, "IN", ((x1+x2)//2-10, y1+20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, "OUT", ((x1+x2)//2-10, y2-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        return frame
    
    def side_of_rect(self, pt, r, axis):
        if r is None:
            return 'outside'
        x, y = pt
        x1, y1, x2, y2 = r
        inside = (x1 <= x <= x2) and (y1 <= y <= y2)
        if inside:
            return 'inside'
        if axis == 'x':
            return 'A' if x < x1 else ('B' if x > x2 else 'inside')
        else:
            return 'A' if y < y1 else ('B' if y > y2 else 'inside')
    
    def update_counter(self, track_id, pt):
        try:
            with self.state_lock:
                if len(self.obj_state) > self.max_obj_state_size:
                    keys_to_remove = list(self.obj_state.keys())[:self.max_obj_state_size // 5]
                    for key in keys_to_remove:
                        del self.obj_state[key]
                
                st = self.obj_state.setdefault(track_id, {'state': 'outside', 'entry_side': None})
                
                pos = self.side_of_rect(pt, self.roi, self.axis)
                
                if st['state'] == 'outside':
                    if pos == 'inside':
                        if self.axis == 'x':
                            x = pt[0]
                            x1, y1, x2, y2 = self.roi
                            st['entry_side'] = 'A' if abs(x - x1) < abs(x - x2) else 'B'
                        else:
                            y = pt[1]
                            x1, y1, x2, y2 = self.roi
                            st['entry_side'] = 'A' if abs(y - y1) < abs(y - y2) else 'B'
                        st['state'] = 'inside'
                
                elif st['state'] == 'inside':
                    if pos in ('A', 'B'):
                        exit_side = pos
                        if st['entry_side'] and exit_side != st['entry_side']:
                            if self.forward_positive:
                                delta = +1 if (st['entry_side'] == 'A' and exit_side == 'B') else -1
                            else:
                                delta = -1 if (st['entry_side'] == 'A' and exit_side == 'B') else +1
                            self.count_value += delta
                            self.update_count_signal.emit(self.count_value)
                            
                            if (self.target_value > 0 and 
                                not self.target_reached and 
                                self.count_value >= self.target_value):
                                self.target_reached = True
                                if self.current_session_id is not None:
                                    self.db_handler.log_target_reached(self.current_session_id, self.count_value)
                                self.target_reached_signal.emit(self.count_value, self.target_value)
                        
                        st['state'] = 'outside'
                        st['entry_side'] = None
                        
        except Exception as e:
            print(f"Error in update_counter: {e}")
    
    def process_mouse_event(self, event, x, y, flags, frame_w, frame_h):
        if not self.edit_mode:
            return
        
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.roi is not None:
                hit = self.corner_hit((x, y), self.roi, self.handle_size)
                if hit:
                    self.resizing = True
                    self.resize_corner = hit
                    return
                if self.point_in_rect((x, y), self.roi):
                    self.dragging = True
                    self.drag_offset = (x - self.roi[0], y - self.roi[1])
                    return
            
            self.mouse_down_pt = (x, y)
            self.roi = [x, y, x, y]
        
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.resizing and self.roi is not None:
                self.roi = self.resize_roi(self.roi, self.resize_corner, (x, y), frame_w, frame_h)
            elif self.dragging and self.roi is not None:
                dx = x - (self.roi[0] + self.drag_offset[0])
                dy = y - (self.roi[1] + self.drag_offset[1])
                self.roi = self.move_roi(self.roi, dx, dy, frame_w, frame_h)
            elif self.mouse_down_pt is not None:
                x0, y0 = self.mouse_down_pt
                self.roi = self.normalize_roi([x0, y0, x, y])
        
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging = False
            self.resizing = False
            self.resize_corner = None
            self.mouse_down_pt = None
    
    def init_video(self, show_connection_status=False):
        if self.cap_thread is not None:
            self.cap_thread.stop()
        
        self.cap_thread = FrameCaptureThread(self.video_source, show_connection_status=show_connection_status)
        self.cap_thread.new_frame_signal.connect(self.handle_primary_frame)
        self.cap_thread.stream_status_signal.connect(self.handle_stream_status)
        self.cap_thread.start()
        
        return True
    
    def handle_primary_frame(self, frame):
        pass
    
    def handle_stream_status(self, status, source):
        if status:
            self.connection_status_signal.emit(True, f"Connected to stream: {source}")
        else:
            self.connection_status_signal.emit(False, f"Failed to connect to stream: {source}")
    
    def init_model(self):
        try:
            if not self.model_path or not os.path.exists(self.model_path):
                self.update_info_signal.emit(f"Error: Model path invalid or not found: {self.model_path}")
                return False
                
            # Load model with resource awareness
            self.model = YOLO(self.model_path)
            
            # Configure model based on available resources
            if self.model and hasattr(self.model, 'predictor') and self.model.predictor is not None:
                # Limit batch size for multiple instances
                if hasattr(self.model.predictor, 'args') and self.model.predictor.args is not None:
                    self.model.predictor.args.batch = 1
            
            self.update_info_signal.emit(f"Loaded model for {self.instance_config['name']}")
            return True
        except Exception as e:
            self.update_info_signal.emit(f"Error loading model: {str(e)}")
            return False
    
    def add_frame_overlays(self, frame, width, height):
        try:
            # Count display
            cv2.putText(frame, f"Count: {self.count_value}", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            
            # Instance info
            # cv2.putText(frame, f"Instance: {self.instance_config['name']}", (width - 300, 35),
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Target value info
            if self.target_value > 0:
                target_text = f"Target: {self.target_value}"
                cv2.putText(frame, target_text, (20, 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                
                progress = min(1.0, self.count_value / self.target_value)
                bar_width = 200
                bar_height = 20
                bar_x = width - bar_width - 20
                bar_y = 120
                
                cv2.rectangle(frame, (bar_x, bar_y), 
                            (bar_x + bar_width, bar_y + bar_height), 
                            (100, 100, 100), -1)
                
                progress_width = int(bar_width * progress)
                if progress_width > 0:
                    color = (0, 165, 255) if self.target_reached else (0, 255, 0)
                    cv2.rectangle(frame, (bar_x, bar_y), 
                                (bar_x + progress_width, bar_y + bar_height), 
                                color, -1)
                
                progress_text = f"{self.count_value}/{self.target_value} ({progress*100:.1f}%)"
                cv2.putText(frame, progress_text, (bar_x, bar_y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Mode info
            cv2.putText(frame,
                        f"Edit:{'ON' if self.edit_mode else 'OFF'}  Axis:{self.axis}",
                        (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        
        except Exception as e:
            print(f"Error adding overlays: {e}")
    
    def run(self):
        """Main processing loop with resource awareness"""
        self.run_flag = True
        self.instance_manager.update_instance_status(self.instance_id, 'starting')
        
        try:
            self.load_config()
        
            if not self.init_video(show_connection_status=False):
                self.run_flag = False
                return
            
            if not self.init_model():
                self.run_flag = False
                return
            
            self.instance_manager.update_instance_status(self.instance_id, 'running')
            
            frame_count = 0
            error_count = 0
            max_errors = 100
            last_count_log_time = time.time()
            
            while self.run_flag and error_count < max_errors:
                try:
                    if not self.paused and self.cap_thread is not None:
                        # Update resource usage
                        if frame_count % 30 == 0:
                            self.update_resources()
                        
                        primary_frame = self.cap_thread.get_frame()
                        
                        if primary_frame is None:
                            self.msleep(10)
                            continue
                        
                        # Process frame
                        H, W = primary_frame.shape[:2]
                        primary_display_frame = primary_frame.copy()
                            
                        # Process detection and tracking if not in edit mode
                        if not self.edit_mode and self.roi is not None:

                            if primary_frame is not None:
                                results = self.model.track(
                                    source=primary_frame,
                                    persist=True,
                                    tracker=self.tracker,
                                    conf=self.conf_thresh,
                                    iou=self.iou_thresh,
                                    verbose=False
                                )
                                    
                                if len(results) > 0:
                                    r = results[0]
                                    if r.boxes is not None and r.boxes.id is not None:
                                        ids = r.boxes.id.cpu().tolist()
                                        xyxy = r.boxes.xyxy.cpu().tolist()
                                        cls = r.boxes.cls.cpu().tolist() if r.boxes.cls is not None else [None] * len(ids)
                                        
                                        for (x1, y1, x2, y2), tid, c in zip(xyxy, ids, cls):
                                            if self.class_filter is not None and (c is None or int(c) not in self.class_filter):
                                                continue
                                            
                                            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                                            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                                            
                                            self.update_counter(int(tid), (cx, cy))
                                            
                                            cv2.rectangle(primary_display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                            cv2.circle(primary_display_frame, (cx, cy), 3, (0, 0, 255), -1)
                                            cv2.putText(primary_display_frame, f"ID {int(tid)}", (x1, y1 - 6),
                                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                        
                        # Draw ROI if it exists
                        if self.roi is not None:
                            primary_display_frame = self.draw_roi(primary_display_frame, self.roi)
                        
                        # Add overlays
                        self.add_frame_overlays(primary_display_frame, W, H)
                        
                        # Write frames to recordings
                        self.write_frame_to_recording(primary_display_frame)
                        
                        # Convert to QImage for display
                        rgb_image = cv2.cvtColor(primary_display_frame, cv2.COLOR_BGR2RGB)
                        h, w, ch = rgb_image.shape
                        bytes_per_line = ch * w
                        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
                        self.change_pixmap_signal.emit(qt_image)
                        
                        frame_count += 1
                        error_count = 0  # Reset error count on successful frame processing
                        
                        # Log count to database periodically
                        current_time = time.time()
                        if (self.current_session_id is not None and 
                            current_time - last_count_log_time >= self.log_count_interval):
                            last_count_log_time = current_time
                            self.update_count_signal.emit(self.count_value)
                    
                    self.msleep(10)
                    
                except Exception as e:
                    error_count += 1
                    error_msg = f"Frame processing error #{error_count}: {str(e)}"
                    self.update_info_signal.emit(error_msg)
                    print(f"ERROR: {error_msg}")
                    print(traceback.format_exc())
                    
                    if error_count >= max_errors:
                        self.update_info_signal.emit("❌ Too many errors, stopping thread")
                        break
                    
                    self.msleep(100)
                    
        except Exception as e:
            error_msg = f"Critical error in video thread: {str(e)}"
            self.update_info_signal.emit(error_msg)
            print(f"CRITICAL ERROR: {error_msg}")
            print(traceback.format_exc())
        finally:
            self.safe_cleanup()

    def stop(self):
        self.run_flag = False
        self.safe_cleanup()
        self.wait(5000)
    
    def toggle_pause(self):
        self.paused = not self.paused
    
    def reset_counter(self):
        self.count_value = 0
        with self.state_lock:
            self.obj_state.clear()
        self.target_reached = False
        self.update_count_signal.emit(self.count_value)
    
    def clear_roi(self):
        self.roi = None
        with self.state_lock:
            self.obj_state.clear()
        self.count_value = 0
        self.target_reached = False
        self.update_count_signal.emit(self.count_value)

# =========================
# Enhanced Main GUI Window
# =========================
class MainWindow(QMainWindow):
    def __init__(self, instance_id):
        super().__init__()
        
        self.instance_id = instance_id
        self.instance_manager = InstanceManager()
        self.instance_data = self.instance_manager.get_instance(instance_id)
        
        if not self.instance_data:
            QMessageBox.critical(None, "Error", f"Instance {instance_id} not found!")
            sys.exit(1)
        
        self.setWindowTitle(f"{APP_NAME} - {self.instance_data['name']} (ID: {instance_id})")
        
        # State management
        self.target_reached_handled = False
        self.application_closing = False
        self.wagon_queue = deque() # Queue for sequential wagon processing
        
        # Database handler
        self.db_handler = DatabaseHandler(self.instance_data['paths']['database'])
        
        # Get screen dimensions
        screen = QApplication.primaryScreen()
        screen_geometry = screen.geometry()
        screen_width = screen_geometry.width()
        screen_height = screen_geometry.height()
        
        # Set window size based on screen dimensions
        window_width = int(screen_width * 0.85)
        window_height = int(screen_height * 0.85)
        self.setGeometry(100, 50, window_width, window_height)
        
        # Central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Create tab widget
        self.tab_widget = QTabWidget()
        main_layout = QVBoxLayout(central_widget)
        main_layout.addWidget(self.tab_widget)
        
        # Tab 1: Main Control Panel
        main_tab = QWidget()
        self.setup_main_tab(main_tab)
        self.tab_widget.addTab(main_tab, "🎮 Main Control")
        
        # Tab 2: Database Logs
        logs_tab = QWidget()
        self.setup_logs_tab(logs_tab)
        self.tab_widget.addTab(logs_tab, "📊 Database Logs")
        
        # Tab 3: Instance Manager
        instance_tab = QWidget()
        self.setup_instance_tab(instance_tab)
        self.tab_widget.addTab(instance_tab, "🖥️ Instance Manager")
        
        # Enhanced initialization
        self.enhanced_init()
        
        # Apply styles
        self.apply_styles()
        
        # Load initial logs
        self.load_session_logs()
        
        # Start resource monitor
        self.start_resource_monitor()
        
        # Start database cleanup timer (runs on startup and every 24 hours)
        self.start_database_cleanup_timer()
        
        # Setup system tray
        self.setup_system_tray()
    
    def setup_system_tray(self):
        """Setup system tray icon and menu"""
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray_icon = QSystemTrayIcon(self)
            
            # Create tray icon menu
            tray_menu = QMenu()
            
            # Show/Hide action
            show_action = QAction("Show/Hide", self)
            show_action.triggered.connect(self.toggle_window_visibility)
            tray_menu.addAction(show_action)
            
            # Instance manager action
            instances_action = QAction("Manage Instances", self)
            instances_action.triggered.connect(self.show_instance_manager)
            tray_menu.addAction(instances_action)
            
            tray_menu.addSeparator()
            
            # Exit action
            exit_action = QAction("Exit", self)
            exit_action.triggered.connect(self.close_application)
            tray_menu.addAction(exit_action)
            
            self.tray_icon.setContextMenu(tray_menu)
            
            # Set icon
            icon = QIcon.fromTheme("system-run")
            if icon.isNull():
                # Fallback icon
                icon = self.style().standardIcon(self.style().StandardPixmap.SP_ComputerIcon)
            self.tray_icon.setIcon(icon)
            self.tray_icon.setToolTip(f"{APP_NAME} - {self.instance_data['name']}")
            
            # Show tray icon
            self.tray_icon.show()
    
    def toggle_window_visibility(self):
        if self.isVisible():
            self.hide()
        else:
            self.show()
            self.raise_()
            self.activateWindow()
    
    def show_instance_manager(self):
        """Show instance manager dialog"""
        self.tab_widget.setCurrentIndex(2)  # Switch to instance tab
    
    def close_application(self):
        """Close application properly"""
        self.application_closing = True
        QApplication.quit()
    
    def setup_main_tab(self, tab):
        """Setup the main control panel tab"""
        main_splitter = QSplitter(Qt.Orientation.Horizontal)
        layout = QHBoxLayout(tab)
        layout.addWidget(main_splitter)
        
        # Left panel for controls (scrollable)
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(300)
        
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(10)
        left_layout.setContentsMargins(10, 10, 10, 10)
        
        # Instance info section
        instance_group = QGroupBox("🖥️ Instance Information")
        instance_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        instance_layout = QVBoxLayout(instance_group)
        
        self.instance_name_label = QLabel(f"Instance: {self.instance_data['name']}")
        self.instance_name_label.setStyleSheet("font-weight: bold; color: #4A90E2;")
        instance_layout.addWidget(self.instance_name_label)
        
        self.instance_id_label = QLabel(f"ID: {self.instance_id}")
        instance_layout.addWidget(self.instance_id_label)
        
        self.instance_status_label = QLabel("Status: Stopped")
        instance_layout.addWidget(self.instance_status_label)
        
        # Resource monitor
        self.resource_label = QLabel("CPU: 0% | Memory: 0MB")
        self.resource_label.setStyleSheet("font-size: 10px; color: #666;")
        instance_layout.addWidget(self.resource_label)
        
        left_layout.addWidget(instance_group)
        
        # Camera selection section
        camera_group = QGroupBox("📷 Camera Setup")
        camera_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        camera_layout = QVBoxLayout(camera_group)
        
        self.primary_rtsp_edit = QLineEdit(self.instance_data['camera_source'])
        camera_layout.addWidget(QLabel("RTSP URL:"))
        camera_layout.addWidget(self.primary_rtsp_edit)
        
        self.connect_primary_btn = QPushButton("🔗 Connect Camera")
        self.connect_primary_btn.clicked.connect(self.connect_primary_rtsp)
        camera_layout.addWidget(self.connect_primary_btn)
        
        left_layout.addWidget(camera_group)
        
        # ROI settings section
        roi_group = QGroupBox("🎯 ROI Settings")
        roi_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        roi_layout = QVBoxLayout(roi_group)
        
        self.draw_roi_btn = QPushButton("📐 Enable ROI Drawing")
        self.draw_roi_btn.clicked.connect(self.toggle_edit_mode)
        
        self.clear_roi_btn = QPushButton("🗑️ Clear ROI")
        self.clear_roi_btn.clicked.connect(self.clear_roi)
        
        roi_layout.addWidget(self.draw_roi_btn)
        roi_layout.addWidget(self.clear_roi_btn)
        
        left_layout.addWidget(roi_group)
        
        # Wagon Number section
        wagon_group = QGroupBox("🚂 Wagon Information")
        wagon_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        wagon_layout = QVBoxLayout(wagon_group)
        
        wagon_layout.addWidget(QLabel("Wagon Number (Sequence):"))
        self.wagon_input_edit = QTextEdit()
        self.wagon_input_edit.setPlaceholderText("Enter wagon numbers (one per line)\nExample:\nWagon101\nWagon102\nWagon103")
        self.wagon_input_edit.setMaximumHeight(100)
        self.wagon_input_edit.setText(self.instance_data.get('wagon_number', 'Unknown'))
        wagon_layout.addWidget(self.wagon_input_edit)
        
        self.set_wagon_btn = QPushButton("🚂 Set Wagon Number")
        self.set_wagon_btn.clicked.connect(self.set_wagon_number)
        wagon_layout.addWidget(self.set_wagon_btn)
        
        self.wagon_status_label = QLabel("Wagon: Not Set")
        self.wagon_status_label.setStyleSheet("font-weight: bold; color: #FFA500;")
        wagon_layout.addWidget(self.wagon_status_label)
        
        left_layout.addWidget(wagon_group)
        
        # Loading Point section
        loading_point_group = QGroupBox("🏗️ Loading Point")
        loading_point_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        loading_point_layout = QVBoxLayout(loading_point_group)
        # Predefined loading points
        LOADING_POINTS = ["WL-1-Gate_1","WL-1-Gate_2", "WL-2-Gate_1", "WL-2-Gate_2", "WL-3-Gate_1", "WL-3-Gate_2", "WL-4-Gate_1", "WL-4-Gate_2",
        "WL-5-Gate_1", "WL-5-Gate_2", "WL6-Gate_1", "WL-6-Gate_2", "WL-7-Gate_1", "WL-7-Gate_2", "WL-8-Gate_1", "WL-8-Gate_2", "WL-9-Gate_1", "WL-9-Gate_2", "WL-10-Gate_1", "WL-10-Gate_2", "Custom"]
        
        loading_point_layout.addWidget(QLabel("Loading Point:"))
        self.loading_point_combo = NoScrollComboBox()
        self.loading_point_combo.addItems(LOADING_POINTS)
        
        # Get current loading point from instance data
        current_lp = self.instance_data.get('loading_point', 'Unknown')
        
        # Define custom loading point edit field BEFORE setting combo text or connecting signal
        self.custom_loading_point_edit = QLineEdit()
        self.custom_loading_point_edit.setPlaceholderText("Enter custom loading point")
        
        # Set current loading point (might trigger signal, but custom_loading_point_edit exists now)
        if current_lp in LOADING_POINTS:
            self.loading_point_combo.setCurrentText(current_lp)
        else:
            self.loading_point_combo.setCurrentText("Custom")
            self.custom_loading_point_edit.setText(current_lp)
        
        # Connect signal AFTER initializing everything
        self.loading_point_combo.currentTextChanged.connect(self.on_loading_point_changed)
        
        loading_point_layout.addWidget(self.loading_point_combo)
        
        # Set visibility for custom loading point
        self.custom_loading_point_edit.setVisible(self.loading_point_combo.currentText() == "Custom")
        loading_point_layout.addWidget(self.custom_loading_point_edit)
        
        self.set_loading_point_btn = QPushButton("🏗️ Set Loading Point")
        self.set_loading_point_btn.clicked.connect(self.set_loading_point)
        loading_point_layout.addWidget(self.set_loading_point_btn)
        
        self.loading_point_status_label = QLabel("Loading Point: Not Set")
        self.loading_point_status_label.setStyleSheet("font-weight: bold; color: #FFA500;")
        loading_point_layout.addWidget(self.loading_point_status_label)
        
        left_layout.addWidget(loading_point_group)
        
        # Target Value section
        target_group = QGroupBox("🎯 Target Value Settings")
        target_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        target_layout = QVBoxLayout(target_group)
        
        target_layout.addWidget(QLabel("Target Value:"))
        self.target_value_spin = NoScrollSpinBox()
        self.target_value_spin.setRange(0, 10000)
        self.target_value_spin.setValue(self.instance_data.get('target_value', 0))
        self.target_value_spin.valueChanged.connect(self.on_target_value_changed)
        target_layout.addWidget(self.target_value_spin)
        
        self.set_target_btn = QPushButton("🎯 Set Target Value")
        self.set_target_btn.clicked.connect(self.set_target_value)
        target_layout.addWidget(self.set_target_btn)
        
        self.target_status_label = QLabel("Target: Not Set")
        self.target_status_label.setStyleSheet("font-weight: bold; color: #FFA500;")
        target_layout.addWidget(self.target_status_label)
        
        left_layout.addWidget(target_group)
        
        # Control buttons section
        control_group = QGroupBox("🎮 Controls")
        control_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        control_layout = QVBoxLayout(control_group)
        
        self.start_btn = QPushButton("▶️ Start Counting & Recording")
        self.start_btn.clicked.connect(self.start_counting)
        
        self.stop_btn = QPushButton("⏹️ Stop Counting")
        self.stop_btn.clicked.connect(self.stop_counting)
        self.stop_btn.setEnabled(False)
        
        self.reset_btn = QPushButton("🔄 Reset Counter")
        self.reset_btn.clicked.connect(self.reset_counter)
        
        self.save_cfg_btn = QPushButton("💾 Save Configuration")
        self.save_cfg_btn.clicked.connect(self.save_config)
        
        self.load_cfg_btn = QPushButton("📂 Load Configuration")
        self.load_cfg_btn.clicked.connect(self.load_config)
        
        control_layout.addWidget(self.start_btn)
        control_layout.addWidget(self.stop_btn)
        control_layout.addWidget(self.reset_btn)
        control_layout.addWidget(self.save_cfg_btn)
        control_layout.addWidget(self.load_cfg_btn)
        
        left_layout.addWidget(control_group)
        
        # Status section
        status_group = QGroupBox("📊 Status")
        status_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        status_layout = QVBoxLayout(status_group)
        
        self.count_label = QLabel("Count: 0")
        self.count_label.setStyleSheet("font-weight: bold; font-size: 60px; color: #FF6B6B;")
        
        self.recording_status_label = QLabel("Status: Ready")
        self.recording_status_label.setStyleSheet("color: #DDDDDD;")
        
        self.info_label = QLabel("Ready to start")
        self.info_label.setWordWrap(True)
        
        status_layout.addWidget(self.count_label)
        status_layout.addWidget(self.recording_status_label)
        status_layout.addWidget(self.info_label)
        
        left_layout.addWidget(status_group)
        left_layout.addStretch()
        
        # Set left panel to scroll area
        left_scroll.setWidget(left_panel)
        
        # Right panel for video display
        video_container = QWidget()
        video_layout = QVBoxLayout(video_container)
        video_layout.setSpacing(10)
        video_layout.setContentsMargins(10, 10, 10, 10)
        
        # Camera view
        video_group = QGroupBox("📹 Camera (Detection Active)")
        video_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        video_group_layout = QVBoxLayout(video_group)
        
        self.primary_video_label = QLabel()
        self.primary_video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.primary_video_label.setMinimumSize(320, 240)
        self.primary_video_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.primary_video_label.setText("Camera Feed")
        self.primary_video_label.setStyleSheet("""
            border: 2px solid #4A4A4A; 
            background-color: #1E1E1E; 
            border-radius: 5px;
            color: #FFFFFF;
            font-weight: bold;
        """)
        video_group_layout.addWidget(self.primary_video_label)
        
        video_layout.addWidget(video_group)
        
        # Add panels to main splitter
        main_splitter.addWidget(left_scroll)
        main_splitter.addWidget(video_container)
        
        main_splitter.setChildrenCollapsible(False)
        main_splitter.setStretchFactor(0, 0)
        main_splitter.setStretchFactor(1, 1)
    
    def setup_logs_tab(self, tab):
        """Setup the database logs tab"""
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)
        layout.setContentsMargins(10, 10, 10, 10)
        
        logs_control_group = QGroupBox("Logs Controls")
        logs_control_layout = QHBoxLayout(logs_control_group)
        
        self.refresh_logs_btn = QPushButton("🔄 Refresh Logs")
        self.refresh_logs_btn.clicked.connect(self.load_session_logs)
        
        self.export_excel_btn = QPushButton("📊 Export to Excel")
        self.export_excel_btn.clicked.connect(self.export_to_excel)
        
        self.clear_logs_btn = QPushButton("🗑️ Clear All Logs")
        self.clear_logs_btn.clicked.connect(self.clear_all_logs)
        
        logs_control_layout.addWidget(self.refresh_logs_btn)
        logs_control_layout.addWidget(self.export_excel_btn)
        logs_control_layout.addWidget(self.clear_logs_btn)
        logs_control_layout.addStretch()
        
        self.logs_table = QTableWidget()
        self.logs_table.setAlternatingRowColors(True)
        self.logs_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.logs_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        
        self.logs_info_label = QLabel("No logs available")
        self.logs_info_label.setStyleSheet("font-weight: bold; color: #FFA500;")
        
        layout.addWidget(logs_control_group)
        layout.addWidget(self.logs_info_label)
        layout.addWidget(self.logs_table, 1)
    
    def setup_instance_tab(self, tab):
        """Setup instance management tab"""
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)
        layout.setContentsMargins(10, 10, 10, 10)
        
        # System resources
        resources_group = QGroupBox("🖥️ System Resources")
        resources_layout = QVBoxLayout(resources_group)
        
        self.system_resources_label = QLabel("Loading...")
        self.system_resources_label.setStyleSheet("font-family: monospace;")
        resources_layout.addWidget(self.system_resources_label)
        
        layout.addWidget(resources_group)
        
        # Active instances
        instances_group = QGroupBox("🚀 Active Instances")
        instances_layout = QVBoxLayout(instances_group)
        
        self.instances_list = QListWidget()
        instances_layout.addWidget(self.instances_list)
        
        # Instance controls
        instance_controls_layout = QHBoxLayout()
        
        self.refresh_instances_btn = QPushButton("🔄 Refresh")
        self.refresh_instances_btn.clicked.connect(self.refresh_instances_list)
        
        self.create_instance_btn = QPushButton("➕ Create New")
        self.create_instance_btn.clicked.connect(self.create_new_instance)
        
        self.switch_instance_btn = QPushButton("🔄 Switch To")
        self.switch_instance_btn.clicked.connect(self.switch_to_instance)
        
        instance_controls_layout.addWidget(self.refresh_instances_btn)
        instance_controls_layout.addWidget(self.create_instance_btn)
        instance_controls_layout.addWidget(self.switch_instance_btn)
        instance_controls_layout.addStretch()
        
        instances_layout.addLayout(instance_controls_layout)
        
        layout.addWidget(instances_group, 1)
        
        # Refresh initially
        self.refresh_instances_list()
    
    def start_resource_monitor(self):
        """Start periodic resource monitoring"""
        self.resource_timer = QTimer()
        self.resource_timer.timeout.connect(self.update_resource_display)
        self.resource_timer.start(2000)  # Update every 2 seconds
    
    def update_resource_display(self):
        """Update resource display"""
        try:
            # Update system resources
            resources = self.instance_manager.get_available_resources()
            resources_text = (
                f"CPU Usage: {resources['cpu_percent']:.1f}%\n"
                f"Memory Available: {resources['memory_available_mb']:.0f}MB ({resources['memory_percent']:.1f}% used)\n"
                f"GPU Memory: {resources['gpu_memory_mb']:.0f}MB\n"
                f"Active Instances: {resources['active_instances']}/{resources['max_instances']}"
            )
            self.system_resources_label.setText(resources_text)
            
        except Exception as e:
            print(f"Resource update error: {e}")
    
    def start_database_cleanup_timer(self):
        """Start periodic database cleanup timer (runs on startup and every 24 hours)"""
        # Run cleanup immediately on startup
        self.perform_database_cleanup()
        
        # Setup timer to run every 24 hours (86400000 ms)
        self.db_cleanup_timer = QTimer()
        self.db_cleanup_timer.timeout.connect(self.perform_database_cleanup)
        self.db_cleanup_timer.start(86400000)  # 24 hours in milliseconds
        
        print("[DB Cleanup] Automatic database cleanup timer started (runs every 24 hours)")
    
    def perform_database_cleanup(self):
        """Perform database cleanup - deletes old logs to prevent unbounded growth"""
        try:
            count_logs_deleted, sessions_deleted, target_logs_deleted = self.db_handler.cleanup_old_logs(
                count_logs_days=7,   # Delete count_logs older than 7 days
                sessions_days=30     # Delete completed sessions older than 30 days
            )
            
            total_deleted = count_logs_deleted + sessions_deleted + target_logs_deleted
            if total_deleted > 0:
                self.update_info(f"🧹 DB Cleanup: Removed {total_deleted} old records")
            else:
                print("[DB Cleanup] No old records to clean up")
                
        except Exception as e:
            print(f"[DB Cleanup] Error during cleanup: {e}")

    def refresh_instances_list(self):
        """Refresh the instances list"""
        self.instances_list.clear()
        instances = self.instance_manager.get_all_instances()
        
        for instance in instances:
            status = instance['status']
            resources = instance['resource_usage']
            item_text = (
                f"{instance['name']} (ID: {instance['id']})\n"
                f"Status: {status} | "
                f"CPU: {resources['cpu_percent']:.1f}% | "
                f"Mem: {resources['memory_mb']:.0f}MB"
            )
            item = QListWidgetItem(item_text)
            item.setData(Qt.ItemDataRole.UserRole, instance['id'])
            
            # Color code based on status
            if status == 'running':
                item.setBackground(QColor(200, 255, 200))
            elif status == 'stopped':
                item.setBackground(QColor(255, 200, 200))
            elif status == 'starting':
                item.setBackground(QColor(255, 255, 200))
            
            self.instances_list.addItem(item)
    
    def create_new_instance(self):
        """Create a new instance"""
        dialog = InstanceSelectionDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            instance_id = dialog.selected_instance_id
            if instance_id:
                # Launch new instance
                self.launch_new_instance(instance_id)
    
    def launch_new_instance(self, instance_id):
        """Launch a new instance window"""
        # This would launch a new process in a real implementation
        # For now, show message
        QMessageBox.information(
            self, 
            "New Instance", 
            f"Instance {instance_id} created. Please launch a new application window for this instance."
        )
    
    def switch_to_instance(self):
        """Switch to selected instance"""
        selected_items = self.instances_list.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "Warning", "Please select an instance first")
            return
        
        item = selected_items[0]
        instance_id = item.data(Qt.ItemDataRole.UserRole)
        
        if instance_id == self.instance_id:
            QMessageBox.information(self, "Info", "You are already in this instance")
            return
        
        reply = QMessageBox.question(
            self,
            "Switch Instance",
            f"Switch to instance {instance_id}?\n\nNote: This will close the current instance and open the selected one.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            # In a real implementation, you would close this window and open the new one
            QMessageBox.information(
                self,
                "Not Implemented",
                "Instance switching in the same window is not fully implemented.\n"
                "Please launch a separate application window for each instance."
            )
    
    def enhanced_init(self):
        """Enhanced initialization"""
        try:
            # Initialize video thread with instance config
            self.thread = ResourceAwareVideoThread(
                self.instance_id,
                self.instance_data
            )
            
            # Connect signals
            self.thread.change_pixmap_signal.connect(self.update_primary_image)
            self.thread.update_count_signal.connect(self.update_count)
            self.thread.update_info_signal.connect(self.update_info)
            self.thread.connection_status_signal.connect(self.handle_connection_status)
            self.thread.recording_status_signal.connect(self.handle_recording_status)
            self.thread.target_reached_signal.connect(self.handle_target_reached)
            self.thread.counting_status_signal.connect(self.handle_counting_status)
            self.thread.resource_update_signal.connect(self.handle_resource_update)
            
        except Exception as e:
            self.show_critical_error(f"Application initialization failed: {e}")
    
    @pyqtSlot(dict)
    def handle_resource_update(self, resource_usage):
        """Handle resource update from thread"""
        try:
            cpu_text = f"CPU: {resource_usage['cpu_percent']:.1f}%"
            mem_text = f"Memory: {resource_usage['memory_mb']:.0f}MB"
            if resource_usage['gpu_memory_mb'] > 0:
                gpu_text = f"GPU: {resource_usage['gpu_memory_mb']:.0f}MB"
                self.resource_label.setText(f"{cpu_text} | {mem_text} | {gpu_text}")
            else:
                self.resource_label.setText(f"{cpu_text} | {mem_text}")
                
        except Exception as e:
            print(f"Resource update display error: {e}")
    
    def apply_styles(self):
        """Apply application styles"""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #2C2C2C;
            }
            QWidget {
                background-color: #2C2C2C;
                color: #FFFFFF;
            }
            QGroupBox {
                font-weight: bold;
                font-size: 10pt;
                color: #FFFFFF;
                border: 2px solid #4A4A4A;
                border-radius: 8px;
                margin-top: 1ex;
                padding-top: 10px;
                background-color: #3C3C3C;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #FFD700;
            }
            QPushButton {
                font-size: 9pt;
                padding: 8px;
                min-height: 30px;
                border: 1px solid #555555;
                border-radius: 5px;
                background-color: #4A4A4A;
                color: #FFFFFF;
            }
            QPushButton:hover {
                background-color: #5A5A5A;
                border: 1px solid #666666;
            }
            QPushButton:pressed {
                background-color: #3A3A3A;
            }
            QPushButton:disabled {
                background-color: #333333;
                color: #888888;
            }
            QLabel {
                font-size: 9pt;
                color: #DDDDDD;
            }
            QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {
                font-size: 9pt;
                padding: 5px;
                border: 1px solid #555555;
                border-radius: 4px;
                background-color: #3C3C3C;
                color: #FFFFFF;
                selection-background-color: #555555;
            }
            QTableWidget {
                background-color: #2C2C2C;
                alternate-background-color: #3C3C3C;
                gridline-color: #4A4A4A;
                color: #DDDDDD;
                font-size: 9pt;
                border: 1px solid #4A4A4A;
            }
            QListWidget {
                background-color: #2C2C2C;
                color: #DDDDDD;
                border: 1px solid #4A4A4A;
                font-size: 9pt;
            }
        """)
        
        # Special button styling
        self.start_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-weight: bold;
                border: 1px solid #3E8E41;
            }
            QPushButton:hover {
                background-color: #45A049;
            }
            QPushButton:pressed {
                background-color: #3E8E41;
            }
        """)
        
        self.stop_btn.setStyleSheet("""
            QPushButton {
                background-color: #FF9800;
                color: white;
                font-weight: bold;
                border: 1px solid #F57C00;
            }
            QPushButton:hover {
                background-color: #FB8C00;
            }
            QPushButton:pressed {
                background-color: #F57C00;
            }
        """)
        
        self.create_instance_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196F3;
                color: white;
                font-weight: bold;
                border: 1px solid #0B7DDA;
            }
            QPushButton:hover {
                background-color: #1E88E5;
            }
            QPushButton:pressed {
                background-color: #0B7DDA;
            }
        """)
    
    def connect_primary_rtsp(self):
        """Manual primary RTSP connection test"""
        rtsp_url = self.primary_rtsp_edit.text().strip()
        if rtsp_url:
            cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
            if cap.isOpened():
                cap.release()
                self.show_connection_popup(True, f"Successfully connected to RTSP stream:\n{rtsp_url}")
                self.update_info(f"Connected to RTSP stream: {rtsp_url}")
                self.thread.video_source = rtsp_url
                
                if self.thread.isRunning():
                    self.thread.stop()
                    self.thread.init_video(show_connection_status=True)
            else:
                self.show_connection_popup(False, f"Failed to connect to RTSP stream:\n{rtsp_url}")
                self.update_info(f"Failed to connect to RTSP stream: {rtsp_url}")
        else:
            self.show_connection_popup(False, "Please enter a valid RTSP URL")
            self.update_info("Please enter a valid RTSP URL")
    
    def show_connection_popup(self, success, message):
        """Show a popup message for connection status"""
        msg = QMessageBox(self)
        msg.setWindowTitle("Connection Status")
        msg.setText(message)
        
        if success:
            msg.setIcon(QMessageBox.Icon.Information)
            msg.setStandardButtons(QMessageBox.StandardButton.Ok)
        else:
            msg.setIcon(QMessageBox.Icon.Warning)
            msg.setStandardButtons(QMessageBox.StandardButton.Ok)
        
        msg.exec()
    
    @pyqtSlot(bool, str)
    def handle_connection_status(self, status, message):
        """Handle connection status signals from the video thread"""
        self.show_connection_popup(status, message)
        self.update_info(message)
    
    @pyqtSlot(bool, str)
    def handle_recording_status(self, is_recording, message):
        """Handle recording status updates from video thread"""
        if is_recording:
            self.recording_status_label.setText("Status: Recording...")
            self.recording_status_label.setStyleSheet("color: #FF4444; font-weight: bold;")
        else:
            self.recording_status_label.setText("Status: Ready")
            self.recording_status_label.setStyleSheet("color: #DDDDDD;")
        self.update_info(message)
    
    def toggle_edit_mode(self):
        self.thread.edit_mode = not self.thread.edit_mode
        if self.thread.edit_mode:
            self.draw_roi_btn.setText("🛑 Disable ROI Drawing")
            self.draw_roi_btn.setStyleSheet("""
                QPushButton {
                    background-color: #FF6B6B;
                    color: white;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background-color: #FF5252;
                }
            """)
            self.update_info("ROI drawing mode enabled. Click and drag on video to draw ROI.")
        else:
            self.draw_roi_btn.setText("📐 Enable ROI Drawing")
            self.draw_roi_btn.setStyleSheet("")
            self.update_info("ROI drawing mode disabled.")
    
    def clear_roi(self):
        self.thread.clear_roi()
        self.update_info("ROI cleared")
    
    def start_counting(self):
        # Reset counting state
        self.thread.paused = False
        self.thread.run_flag = True
        
        self.thread.video_source = self.primary_rtsp_edit.text()
        
        # Set wagon number (parse queue if needed)
        # Note: If user didn't explicitly click "Set Wagon Number", we parse it here
        if not self.thread.wagon_number or self.thread.wagon_number == "Unknown":
            self.set_wagon_number()
        
        # Set loading point
        loading_point = self.thread.loading_point
        
        # Create new database session with thread-safe database handler
        target_value = self.target_value_spin.value()
        self.thread.current_session_id = self.db_handler.create_session(
            target_value, 
            self.thread.wagon_number,
            loading_point
        )
        
        # Start recording automatically when counting starts
        self.thread.start_recording()
        
        # Start the thread
        self.thread.start()
        
        # Update UI state
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        
        # Set up mouse event handlers
        self.primary_video_label.mousePressEvent = self.mouse_press_event
        self.primary_video_label.mouseMoveEvent = self.mouse_move_event
        self.primary_video_label.mouseReleaseEvent = self.mouse_release_event
        
        self.update_info(f"Video processing started for wagon {self.thread.wagon_number} at {loading_point} - Session ID: {self.thread.current_session_id}")
    
    def stop_counting(self):
        """Enhanced stop counting with comprehensive cleanup"""
        try:
            self.update_info("🛑 Stopping counting and recording...")
            
            # Get the current loading point from UI or thread
            if hasattr(self, 'thread'):
                # First try to get from UI controls if they're set
                loading_point = None
                
                # Check if custom loading point is set
                if self.loading_point_combo.currentText() == "Custom":
                    loading_point = self.custom_loading_point_edit.text().strip()
                
                # If custom loading point is empty or not set, use the combo box value
                if not loading_point or self.loading_point_combo.currentText() != "Custom":
                    loading_point = self.loading_point_combo.currentText()
                
                # If still not set, use thread's loading point
                if not loading_point or loading_point == "Unknown":
                    loading_point = self.thread.loading_point
            else:
                loading_point = "Unknown"
            
            # Update database session with final count
            if self.thread.current_session_id is not None:
                final_count = self.thread.count_value
                target_reached = self.thread.target_reached
                
                self.db_handler.update_session_end(
                    self.thread.current_session_id, 
                    final_count, 
                    target_reached,
                    loading_point  # Pass the properly retrieved loading point
                )
                
                # Log final count
                self.db_handler.log_count_update(self.thread.current_session_id, final_count)
            
            # Stop thread safely
            if hasattr(self, 'thread') and self.thread.isRunning():
                self.thread.safe_cleanup()
                if not self.thread.wait(5000):
                    self.update_info("⚠️ Thread didn't stop gracefully, forcing...")
                    self.thread.terminate()
                    self.thread.wait(1000)
            
            # Update UI
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            
            # Reset video labels with placeholder text to maintain layout
            self.primary_video_label.clear()
            self.primary_video_label.setText("Camera Feed")
            
            # Remove mouse event handlers
            self.primary_video_label.mousePressEvent = None
            self.primary_video_label.mouseMoveEvent = None
            self.primary_video_label.mouseReleaseEvent = None
            
            # Force garbage collection
            gc.collect()
            
            self.update_info(f"✅ Counting stopped for wagon {self.thread.wagon_number} at {loading_point}")
            
            # Refresh logs table
            self.load_session_logs()
            
        except Exception as e:
            self.update_info(f"❌ Error stopping counting: {e}")
            if hasattr(self, 'thread'):
                self.thread.terminate()
    
    def reset_counter(self):
        self.thread.reset_counter()
        self.update_info("Counter reset")
    
    def save_config(self):
        self.thread.save_config()
    
    def load_config(self):
        self.thread.load_config()
        # Update UI with loaded values
        self.target_value_spin.setValue(self.thread.target_value)
        self.on_target_value_changed(self.thread.target_value)
        self.wagon_input_edit.setText(self.thread.wagon_number)
        self.set_wagon_number()
        
        # Load loading point
        if hasattr(self.thread, 'loading_point'):
            loading_point = self.thread.loading_point
            if loading_point != "Unknown":
                # Try to find in combo box
                index = self.loading_point_combo.findText(loading_point)
                if index >= 0:
                    self.loading_point_combo.setCurrentIndex(index)
                else:
                    self.loading_point_combo.setCurrentText("Custom")
                    self.custom_loading_point_edit.setText(loading_point)
                    self.custom_loading_point_edit.setVisible(True)
                self.loading_point_status_label.setText(f"Loading Point: {loading_point}")
                self.loading_point_status_label.setStyleSheet("font-weight: bold; color: #4CAF50;")
    
    @pyqtSlot(QImage)
    def update_primary_image(self, image):
        self.primary_video_label.setPixmap(QPixmap.fromImage(image).scaled(
            self.primary_video_label.width(), 
            self.primary_video_label.height(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        ))
    
    @pyqtSlot(int)
    def update_count(self, count):
        self.count_label.setText(f"{count}")
        
        # Log count to database with thread-safe handler
        if (hasattr(self.thread, 'current_session_id') and 
            self.thread.current_session_id is not None):
            self.db_handler.log_count_update(self.thread.current_session_id, count)
    
    @pyqtSlot(str)
    def update_info(self, message):
        self.info_label.setText(message)
        print(f"INFO: {message}")
    
    # Database Logs Methods
    def load_session_logs(self):
        """Load and display session logs in the table"""
        try:
            sessions, columns = self.db_handler.get_all_sessions()
            
            if not sessions:
                self.logs_info_label.setText("No logs available")
                self.logs_table.setRowCount(0)
                self.logs_table.setColumnCount(0)
                return
            
            # Set up table
            self.logs_table.setRowCount(len(sessions))
            self.logs_table.setColumnCount(len(columns))
            self.logs_table.setHorizontalHeaderLabels(columns)
            
            # Populate table with data
            for row_idx, session in enumerate(sessions):
                for col_idx, value in enumerate(session):
                    item = QTableWidgetItem(str(value) if value is not None else "")
                    
                    # Color coding for target reached
                    if columns[col_idx] == "target_reached":
                        if str(value) == "Yes":
                            item.setBackground(QColor(0, 100, 0))
                            item.setForeground(QColor(255, 255, 255))
                        else:
                            item.setBackground(QColor(100, 0, 0))
                            item.setForeground(QColor(255, 255, 255))
                    
                    # Highlight wagon number column
                    if columns[col_idx] == "wagon_number" and str(value) != "Unknown":
                        item.setBackground(QColor(0, 0, 100))
                        item.setForeground(QColor(255, 255, 255))
                    
                    # Highlight loading point column
                    if columns[col_idx] == "loading_point" and str(value) != "Unknown":
                        item.setBackground(QColor(100, 50, 0))
                        item.setForeground(QColor(255, 255, 255))
                    
                    self.logs_table.setItem(row_idx, col_idx, item)
            
            # Adjust column widths
            self.logs_table.horizontalHeader().setStretchLastSection(True)
            for i in range(len(columns)):
                self.logs_table.horizontalHeader().setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
            
            self.logs_info_label.setText(f"Showing {len(sessions)} session(s)")
            
        except Exception as e:
            self.logs_info_label.setText(f"Error loading logs: {str(e)}")
    
    def export_to_excel(self):
        """Export database logs to Excel file"""
        try:
            filename, _ = QFileDialog.getSaveFileName(
                self, 
                "Export to Excel", 
                "", 
                "Excel Files (*.xlsx);;All Files (*)"
            )
            
            if filename:
                if not filename.endswith('.xlsx'):
                    filename += '.xlsx'
                
                success, message = self.db_handler.export_to_excel(filename)
                
                if success:
                    QMessageBox.information(self, "Export Successful", message)
                    self.update_info(f"Data exported to {filename}")
                else:
                    QMessageBox.warning(self, "Export Failed", message)
                    self.update_info(f"Export failed: {message}")
                    
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Error exporting data: {str(e)}")
            self.update_info(f"Export error: {str(e)}")
    
    def clear_all_logs(self):
        """Clear all logs from database with confirmation"""
        try:
            reply = QMessageBox.question(
                self, 
                "Clear All Logs",
                "Are you sure you want to delete ALL logs from the database?\nThis action cannot be undone.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )
            
            if reply == QMessageBox.StandardButton.Yes:
                conn = sqlite3.connect(self.instance_data['paths']['database'])
                cursor = conn.cursor()
                
                # Clear all tables
                cursor.execute("DELETE FROM count_logs")
                cursor.execute("DELETE FROM target_logs")
                cursor.execute("DELETE FROM sessions")
                conn.commit()
                
                # VACUUM must be run outside of a transaction
                conn.isolation_level = None
                cursor.execute("VACUUM")
                conn.isolation_level = '' # Reset to default
                
                conn.close()
                
                self.load_session_logs()
                self.update_info("All logs have been cleared from the database")
                
                QMessageBox.information(self, "Logs Cleared", "All logs have been successfully cleared.")
                
        except Exception as e:
            QMessageBox.critical(self, "Clear Error", f"Error clearing logs: {str(e)}")
            self.update_info(f"Error clearing logs: {str(e)}")
    
    def mouse_press_event(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.thread.edit_mode:
            x = event.pos().x()
            y = event.pos().y()
            
            pixmap = self.primary_video_label.pixmap()
            if pixmap:
                label_width = self.primary_video_label.width()
                label_height = self.primary_video_label.height()
                pixmap_width = pixmap.width()
                pixmap_height = pixmap.height()
                
                x_offset = (label_width - pixmap_width) // 2 if label_width > pixmap_width else 0
                y_offset = (label_height - pixmap_height) // 2 if label_height > pixmap_height else 0
                
                x = max(0, min(pixmap_width - 1, x - x_offset))
                y = max(0, min(pixmap_height - 1, y - y_offset))
                
                x = int(x * self.thread.FRAME_WIDTH / pixmap_width)
                y = int(y * self.thread.FRAME_HEIGHT / pixmap_height)
                
                self.thread.process_mouse_event(
                    cv2.EVENT_LBUTTONDOWN, x, y, 0, self.thread.FRAME_WIDTH, self.thread.FRAME_HEIGHT
                )
    
    def mouse_move_event(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton and self.thread.edit_mode:
            x = event.pos().x()
            y = event.pos().y()
            
            pixmap = self.primary_video_label.pixmap()
            if pixmap:
                label_width = self.primary_video_label.width()
                label_height = self.primary_video_label.height()
                pixmap_width = pixmap.width()
                pixmap_height = pixmap.height()
                
                x_offset = (label_width - pixmap_width) // 2 if label_width > pixmap_width else 0
                y_offset = (label_height - pixmap_height) // 2 if label_height > pixmap_height else 0
                
                x = max(0, min(pixmap_width - 1, x - x_offset))
                y = max(0, min(pixmap_height - 1, y - y_offset))
                
                x = int(x * self.thread.FRAME_WIDTH / pixmap_width)
                y = int(y * self.thread.FRAME_HEIGHT / pixmap_height)
                
                self.thread.process_mouse_event(
                    cv2.EVENT_MOUSEMOVE, x, y, 0, self.thread.FRAME_WIDTH, self.thread.FRAME_HEIGHT
                )
    
    def mouse_release_event(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.thread.edit_mode:
            x = event.pos().x()
            y = event.pos().y()
            
            pixmap = self.primary_video_label.pixmap()
            if pixmap:
                label_width = self.primary_video_label.width()
                label_height = self.primary_video_label.height()
                pixmap_width = pixmap.width()
                pixmap_height = pixmap.height()
                
                x_offset = (label_width - pixmap_width) // 2 if label_width > pixmap_width else 0
                y_offset = (label_height - pixmap_height) // 2 if label_height > pixmap_height else 0
                
                x = max(0, min(pixmap_width - 1, x - x_offset))
                y = max(0, min(pixmap_height - 1, y - y_offset))
                
                x = int(x * self.thread.FRAME_WIDTH / pixmap_width)
                y = int(y * self.thread.FRAME_HEIGHT / pixmap_height)
                
                self.thread.process_mouse_event(
                    cv2.EVENT_LBUTTONUP, x, y, 0, self.thread.FRAME_WIDTH, self.thread.FRAME_HEIGHT
                )
    
    def resizeEvent(self, event):
        if hasattr(self, 'thread') and self.thread.isRunning():
            pixmap = self.primary_video_label.pixmap()
            if pixmap and not pixmap.isNull():
                self.primary_video_label.setPixmap(pixmap.scaled(
                    self.primary_video_label.width(),
                    self.primary_video_label.height(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                ))
        super().resizeEvent(event)
    
    def closeEvent(self, event):
        """Enhanced close event with guaranteed cleanup"""
        try:
            self.application_closing = True
            
            self.update_info("📋 Application shutting down...")
            
            # Stop counting if running
            if hasattr(self, 'thread') and self.thread.isRunning():
                self.stop_counting()
            
            # Show recordings info
            self.show_recordings_info()
            
            # Final cleanup
            gc.collect()
            
            self.update_info("👋 Application closed safely")
            
        except Exception as e:
            print(f"Error during close: {e}")
        finally:
            event.accept()
    
    def show_recordings_info(self):
        """Show information about saved recordings"""
        try:
            recordings_dir = self.instance_data['paths']['recordings']
            if os.path.exists(recordings_dir) and os.listdir(recordings_dir):
                files = os.listdir(recordings_dir)
                recent_files = [f for f in files if f.endswith('.mp4')]
                if recent_files:
                    recent_files.sort(key=lambda x: os.path.getmtime(os.path.join(recordings_dir, x)), reverse=True)
                    recent_files = recent_files[:4]
                    
                    msg = QMessageBox(self)
                    msg.setWindowTitle("Recordings Saved")
                    msg.setText(f"All recordings have been saved to:\n{os.path.abspath(recordings_dir)}\n\nRecent files:\n" + "\n".join(recent_files))
                    msg.setIcon(QMessageBox.Icon.Information)
                    msg.exec()
        except Exception as e:
            print(f"Error showing recordings info: {e}")
    
    def show_critical_error(self, message):
        """Show critical error message and exit safely"""
        try:
            msg = QMessageBox(self)
            msg.setWindowTitle("Critical Error")
            msg.setText(f"Application encountered a critical error and must close:\n\n{message}")
            msg.setIcon(QMessageBox.Icon.Critical)
            msg.setStandardButtons(QMessageBox.StandardButton.Ok)
            msg.exec()
        finally:
            QApplication.quit()
    
    def on_target_value_changed(self, value):
        """Update target status label when spinbox value changes"""
        if value > 0:
            self.target_status_label.setText(f"Target: {value}")
            self.target_status_label.setStyleSheet("font-weight: bold; color: #FFA500;")
        else:
            self.target_status_label.setText("Target: Not Set")
            self.target_status_label.setStyleSheet("font-weight: bold; color: #FFA500;")
    
    def set_target_value(self):
        """Set the target value in the video thread"""
        target = self.target_value_spin.value()
        if target > 0:
            self.thread.set_target_value(target)
            self.target_status_label.setText(f"Target: {target}")
            self.target_status_label.setStyleSheet("font-weight: bold; color: #4CAF50;")
        else:
            self.thread.set_target_value(0)
            self.target_status_label.setText("Target: Not Set")
            self.target_status_label.setStyleSheet("font-weight: bold; color: #FFA500;")
    
    def set_wagon_number(self):
        """Set the wagon number queue in the video thread"""
        text = self.wagon_input_edit.toPlainText().strip()
        
        # Split by newlines or commas and filter empty strings
        raw_wagons = [w.strip() for w in text.replace(',', '\n').split('\n') if w.strip()]
        
        if raw_wagons:
            current_wagon = raw_wagons[0]
            self.wagon_queue = deque(raw_wagons[1:])
            
            self.thread.set_wagon_number(current_wagon)
            
            queue_msg = f" (+{len(self.wagon_queue)} in queue)" if self.wagon_queue else ""
            self.wagon_status_label.setText(f"Wagon: {current_wagon}{queue_msg}")
            self.wagon_status_label.setStyleSheet("font-weight: bold; color: #4CAF50;")
            
            # Update info about the queue
            if self.wagon_queue:
                self.update_info(f"Set current wagon: {current_wagon}. Queue: {', '.join(self.wagon_queue)}")
        else:
            self.thread.set_wagon_number("Unknown")
            self.wagon_queue.clear()
            self.wagon_status_label.setText("Wagon: Not Set")
            self.wagon_status_label.setStyleSheet("font-weight: bold; color: #FFA500;")
    
    def on_loading_point_changed(self, loading_point):
        """Handle loading point selection change - only show/hide custom input"""
        if not hasattr(self, 'custom_loading_point_edit'):
            return
            
        if loading_point == "Custom":
            self.custom_loading_point_edit.setVisible(True)
            self.custom_loading_point_edit.setFocus()
        else:
            self.custom_loading_point_edit.setVisible(False)
    
    def set_loading_point(self):
        """Set the loading point in the video thread"""
        if self.loading_point_combo.currentText() == "Custom":
            loading_point = self.custom_loading_point_edit.text().strip()
            if not loading_point:
                QMessageBox.warning(self, "Warning", "Please enter a custom loading point")
                return
        else:
            loading_point = self.loading_point_combo.currentText()
        
        if loading_point:
            self.thread.set_loading_point(loading_point)
            self.loading_point_status_label.setText(f"Loading Point: {loading_point}")
            self.loading_point_status_label.setStyleSheet("font-weight: bold; color: #4CAF50;")
        else:
            self.thread.set_loading_point("Unknown")
            self.loading_point_status_label.setText("Loading Point: Not Set")
            self.loading_point_status_label.setStyleSheet("font-weight: bold; color: #FFA500;")
    
    @pyqtSlot(int, int)
    def handle_target_reached(self, current_count, target_value):
        """Robust target reached handler"""
        try:
            if self.target_reached_handled:
                return
                
            self.target_reached_handled = True
            
            QTimer.singleShot(0, lambda: self._execute_target_reached(current_count, target_value))
            
        except Exception as e:
            error_msg = f"Error in target reached handler: {e}"
            self.update_info(error_msg)
            print(f"TARGET_REACHED_ERROR: {error_msg}")
    
    def _execute_target_reached(self, current_count, target_value):
        """Execute target reached actions in main thread"""
        try:
            wagon_number = self.thread.wagon_number
            loading_point = self.thread.loading_point
            
            # ---- Auto-Sequence Logic ----
            if hasattr(self, 'wagon_queue') and self.wagon_queue:
                next_wagon = self.wagon_queue.popleft()
                
                # 1. Log completion of current session
                if self.thread.current_session_id is not None:
                    self.db_handler.update_session_end(
                        self.thread.current_session_id, 
                        current_count, 
                        True, # target reached
                        loading_point
                    )
                
                # 2. Stop current recording
                self.thread.stop_recording()
                
                self.update_info(f"✅ Target reached for {wagon_number}. Switching to next wagon: {next_wagon}")
                
                # 3. Setup next wagon
                self.thread.set_wagon_number(next_wagon)
                
                # 4. Reset counter
                self.thread.count_value = 0
                self.thread.target_reached = False
                with self.thread.state_lock:
                    self.thread.obj_state.clear()
                self.thread.update_count_signal.emit(0)
                
                # 5. Create NEW session for next wagon
                self.thread.current_session_id = self.db_handler.create_session(
                    target_value, 
                    next_wagon, 
                    loading_point
                )
                
                # 6. Start NEW recording
                self.thread.start_recording()
                
                # 7. Update UI Status
                queue_msg = f" (+{len(self.wagon_queue)} in queue)" if self.wagon_queue else ""
                self.wagon_status_label.setText(f"Wagon: {next_wagon}{queue_msg}")
                
                # Show notification instead of blocking popup
                if QSystemTrayIcon.isSystemTrayAvailable() and hasattr(self, 'tray_icon'):
                    self.tray_icon.showMessage(
                        "Wagon Completed",
                        f"Target reached for {wagon_number}. Auto-switching to {next_wagon}.",
                        QSystemTrayIcon.MessageIcon.Information,
                        3000
                    )
                else:
                    self.show_target_reached_popup(current_count, target_value, wagon_number, loading_point, auto_switch=True, next_wagon=next_wagon)
                    
            else:
                # Standard behavior (No queue)
                message = f"🎉 TARGET REACHED! Count: {current_count}, Target: {target_value}, Wagon: {wagon_number}, Loading: {loading_point}"
                self.update_info(message)
                
                # Show popup
                self.show_target_reached_popup(current_count, target_value, wagon_number, loading_point)
            
        except Exception as e:
            error_msg = f"Error executing target reached: {e}"
            self.update_info(error_msg)
            print(f"EXECUTE_TARGET_ERROR: {error_msg}")
            print(traceback.format_exc())
        finally:
            QTimer.singleShot(1000, lambda: setattr(self, 'target_reached_handled', False))
    
    def show_target_reached_popup(self, current_count, target_value, wagon_number, loading_point, auto_switch=False, next_wagon=None):
        """Show target reached popup safely"""
        try:
            if self.application_closing or not QApplication.instance():
                return
                
            msg = QMessageBox(self)
            msg.setWindowTitle("🎉 Target Reached!")
            
            base_text = f"Target value has been reached!\n\nCurrent Count: {current_count}\nTarget Value: {target_value}\nWagon Number: {wagon_number}\nLoading Point: {loading_point}"
            
            if auto_switch and next_wagon:
                extra_text = f"\n\n🔄 Auto-switching to next wagon: {next_wagon}"
                msg.setText(base_text + extra_text)
            else:
                msg.setText(base_text)
                
            msg.setIcon(QMessageBox.Icon.Information)
            msg.setStandardButtons(QMessageBox.StandardButton.Ok)
            msg.setWindowModality(Qt.WindowModality.ApplicationModal)
            msg.exec()
            
        except Exception as e:
            print(f"Error showing target popup: {e}")
    
    @pyqtSlot(bool)
    def handle_counting_status(self, is_counting):
        """Update UI based on counting status"""
        if is_counting:
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
        else:
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)

# Global exception handler
def exception_hook(exctype, value, traceback_obj):
    """Global exception handler"""
    error_msg = ''.join(traceback.format_exception(exctype, value, traceback_obj))
    print(f"UNHANDLED EXCEPTION:\n{error_msg}")
    
    try:
        app = QApplication.instance()
        if app is not None:
            msg = QMessageBox()
            msg.setWindowTitle("Unhandled Exception")
            msg.setText(f"An unhandled exception occurred:\n\n{str(value)}")
            msg.setIcon(QMessageBox.Icon.Critical)
            msg.setStandardButtons(QMessageBox.StandardButton.Ok)
            msg.exec()
    except:
        pass
    
    sys.__excepthook__(exctype, value, traceback_obj)

sys.excepthook = exception_hook

def main():
    """Main application entry point"""
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    
    # Check if another instance of the main app is running
    single_app = SingleApplication(f"{APP_NAME}_Launcher")
    if single_app.is_running():
        QMessageBox.information(None, "Application Running", 
                               f"{APP_NAME} is already running. You can launch multiple instances from the Instance Manager.")
    
    # Show instance selection dialog
    dialog = InstanceSelectionDialog()
    if dialog.exec() == QDialog.DialogCode.Accepted:
        instance_id = dialog.selected_instance_id
        if instance_id:
            # Create and show main window for selected instance
            window = MainWindow(instance_id)
            window.show()
            
            ret = app.exec()
            
            # Cleanup
            single_app.cleanup()
            sys.exit(ret)
    else:
        sys.exit(0)

if __name__ == "__main__":
    main()
