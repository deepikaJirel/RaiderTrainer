"""workout_dashboard.py

Provides the primary user interface for standard users. Includes a live
session timer, weight configuration, workout controls, and data persistence.
"""

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
    QPushButton, QComboBox, QFrame, QSpinBox, QMessageBox
)

class WorkoutDashboardView(QWidget):
    """Main dashboard for users to track workouts and save performance data."""

    def __init__(self, json_manager, username):
        super().__init__()
        self.db = json_manager
        self.username = username
        
        # Workout session states
        self.is_workout_active = False
        self.elapsed_seconds = 0
        self.current_reps = 0  # Placeholder until CV rep-counting is integrated
        
        # Setup background timer for tracking session duration
        self.session_timer = QTimer()
        self.session_timer.timeout.connect(self.update_timer)

        self.init_ui()

    def init_ui(self):
        self.setWindowTitle(f"Raider Trainer | Welcome, {self.username}")
        self.resize(800, 600)
        
        self.setStyleSheet("""
            QWidget { font-family: Inter, sans-serif; background-color: #f3f4f6; color: #111827; }
            QLabel { font-weight: bold; }
            
            #CameraFeed { background-color: #000000; color: #ffffff; border-radius: 8px; }
            
            .StatCard { background-color: white; border: 1px solid #d1d5db; border-radius: 8px; padding: 15px; }
            .StatValue { font-size: 24px; color: #026937; }
            
            QComboBox, QSpinBox { padding: 8px; border: 1px solid #d1d5db; border-radius: 4px; background: white; }
            
            QPushButton { 
                background-color: #026937; color: white; border-radius: 6px; 
                padding: 10px 20px; font-weight: bold; font-size: 14px; border: none;
            }
            QPushButton:hover { background-color: #014d28; }
            
            #StopBtn { background-color: #dc2626; }
            #StopBtn:hover { background-color: #b91c1c; }
            
            #LogoutBtn { background-color: #ef4444; }
            #LogoutBtn:hover { background-color: #dc2626; }
        """)

        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        # --- HEADER ROW ---
        header_layout = QHBoxLayout()
        
        title_label = QLabel(f"Dashboard: {self.username}")
        title_label.setStyleSheet("font-size: 20px; color: #026937;")
        
        self.btn_logout = QPushButton("Log Out")
        self.btn_logout.setObjectName("LogoutBtn")
        self.btn_logout.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_logout.clicked.connect(self.handle_logout)
        
        header_layout.addWidget(title_label)
        header_layout.addStretch()
        header_layout.addWidget(self.btn_logout)
        main_layout.addLayout(header_layout)

        # --- CONTENT ROW ---
        content_layout = QHBoxLayout()
        
        # Left Side: Camera Feed Placeholder
        self.camera_placeholder = QLabel("Live Camera Feed Offline\n(Waiting for Phase 3 CV Integration)")
        self.camera_placeholder.setObjectName("CameraFeed")
        self.camera_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.camera_placeholder.setMinimumSize(480, 360)
        content_layout.addWidget(self.camera_placeholder, stretch=2)

        # Right Side: Controls and Stats Panel
        right_panel = QVBoxLayout()
        right_panel.setSpacing(15)

        # Exercise Selector
        right_panel.addWidget(QLabel("Select Exercise:"))
        self.workout_selector = QComboBox()
        self.workout_selector.addItems(["Bicep Curls", "Military Press"])
        right_panel.addWidget(self.workout_selector)

        # Weight Selector (in lbs)
        right_panel.addWidget(QLabel("Weight / Load (lbs):"))
        self.weight_spinner = QSpinBox()
        self.weight_spinner.setRange(0, 500)
        self.weight_spinner.setValue(20)  # Default starting weight
        right_panel.addWidget(self.weight_spinner)

        # Dynamic Start/Stop Button
        self.btn_toggle_workout = QPushButton("Start Workout")
        self.btn_toggle_workout.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle_workout.clicked.connect(self.toggle_workout_session)
        right_panel.addWidget(self.btn_toggle_workout)

        # Stat Card: Live Timer
        timer_card = QFrame()
        timer_card.setProperty("class", "StatCard")
        timer_layout = QVBoxLayout(timer_card)
        timer_layout.addWidget(QLabel("Session Time"))
        self.timer_label = QLabel("00:00")
        self.timer_label.setProperty("class", "StatValue")
        self.timer_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        timer_layout.addWidget(self.timer_label)
        right_panel.addWidget(timer_card)

        # Stat Card: Reps
        rep_card = QFrame()
        rep_card.setProperty("class", "StatCard")
        rep_layout = QVBoxLayout(rep_card)
        rep_layout.addWidget(QLabel("Current Reps"))
        self.rep_count_label = QLabel("0")
        self.rep_count_label.setProperty("class", "StatValue")
        self.rep_count_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        rep_layout.addWidget(self.rep_count_label)
        right_panel.addWidget(rep_card)

        # Stat Card: Form Feedback
        form_card = QFrame()
        form_card.setProperty("class", "StatCard")
        form_layout = QVBoxLayout(form_card)
        form_layout.addWidget(QLabel("Form Feedback"))
        self.form_feedback_label = QLabel("Ready")
        self.form_feedback_label.setWordWrap(True)
        form_layout.addWidget(self.form_feedback_label)
        right_panel.addWidget(form_card)

        right_panel.addStretch()
        content_layout.addLayout(right_panel, stretch=1)

        main_layout.addLayout(content_layout)
        self.setLayout(main_layout)

    def toggle_workout_session(self):
        """Toggles the workout session between active tracking and saved state."""
        if not self.is_workout_active:
            # --- START WORKOUT ---
            self.is_workout_active = True
            self.elapsed_seconds = 0
            self.current_reps = 0  # Reset for testing session
            self.rep_count_label.setText(str(self.current_reps))
            
            # Update button appearance
            self.btn_toggle_workout.setText("End & Save Workout")
            self.btn_toggle_workout.setObjectName("StopBtn")
            self.btn_toggle_workout.setStyleSheet("background-color: #dc2626; color: white; border-radius: 6px; padding: 10px 20px; font-weight: bold;")
            
            # Lock input controls during active session
            self.workout_selector.setEnabled(False)
            self.weight_spinner.setEnabled(False)
            
            # Start the session clock
            self.session_timer.start(1000)
            self.form_feedback_label.setText("Workout active. Monitoring form...")
        else:
            # --- END & SAVE WORKOUT ---
            self.is_workout_active = False
            self.session_timer.stop()

            # Gather session metrics
            exercise = self.workout_selector.currentText()
            weight = self.weight_spinner.value()
            reps = self.current_reps

            # Save to JSON database
            success, message = self.db.save_workout_log(self.username, exercise, reps, weight)
            
            if success:
                QMessageBox.information(self, "Workout Saved", f"{message}\n\nExercise: {exercise}\nReps: {reps}\nWeight: {weight} lbs")

            # Reset button appearance
            self.btn_toggle_workout.setText("Start Workout")
            self.btn_toggle_workout.setObjectName("")
            self.btn_toggle_workout.setStyleSheet("background-color: #026937; color: white; border-radius: 6px; padding: 10px 20px; font-weight: bold;")
            
            # Unlock input controls
            self.workout_selector.setEnabled(True)
            self.weight_spinner.setEnabled(True)
            self.form_feedback_label.setText("Ready")
            self.timer_label.setText("00:00")

    def update_timer(self):
        """Ticks upward every second and formats the output into MM:SS."""
        self.elapsed_seconds += 1
        minutes = self.elapsed_seconds // 60
        seconds = self.elapsed_seconds % 60
        self.timer_label.setText(f"{minutes:02d}:{seconds:02d}")

    def handle_logout(self):
        """Closes the dashboard and returns to the login screen."""
        if self.is_workout_active:
            self.session_timer.stop()
            
        from views.login_window import LoginWindow
        self.login_window = LoginWindow(self.db)
        self.login_window.show()
        self.close()