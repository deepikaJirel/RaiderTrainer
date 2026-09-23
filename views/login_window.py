"""login_window.py

Provides the Universal Login and Registration graphical interface, 
routing authenticated users to their respective dashboards based on roles.
"""

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
    QLineEdit, QPushButton, QMessageBox, QTabWidget, QFormLayout
)
from views.admin_dashboard import AdminDashboardView
from views.workout_dashboard import WorkoutDashboardView


class LoginWindow(QWidget):
    """Primary authentication screen for Raider Trainer."""

    def __init__(self, json_manager):
        super().__init__()
        self.db = json_manager
        self.admin_dashboard = None
        self.workout_dashboard = None
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("Raider Trainer | Secure Login")
        self.resize(400, 350)
        
        # Globally protected stylesheet covering popups (QMessageBox)
        self.setStyleSheet("""
            QWidget { font-family: Inter, sans-serif; color: #111827; }
            LoginWindow { background-color: #f3f4f6; }
            
            /* Fix for popup windows to ensure light background and dark text */
            QMessageBox { background-color: #f3f4f6; }
            QMessageBox QLabel { color: #111827; }
            
            QLabel { font-weight: bold; }
            QLineEdit { padding: 8px; border: 1px solid #d1d5db; border-radius: 4px; background: white; }
            QLineEdit:focus { border: 2px solid #026937; }
            
            QPushButton { 
                background-color: #026937; 
                color: #ffffff; 
                border-radius: 6px; 
                padding: 10px; 
                font-weight: bold; 
                border: none; 
            }
            QPushButton:hover { background-color: #014d28; }
            QPushButton:focus { border: 2px solid #F2A900; background-color: #014d28; outline: none; }
            
            QTabWidget::pane { border: 1px solid #d1d5db; background: white; border-radius: 6px; }
            QTabBar::tab { background: #e5e7eb; color: #4b5563; padding: 8px 20px; margin-right: 2px; border-top-left-radius: 4px; border-top-right-radius: 4px; }
            QTabBar::tab:selected { background: white; border-bottom-color: white; font-weight: bold; color: #026937; }
        """)

        main_layout = QVBoxLayout()
        
        # Header text
        header = QLabel("Raider Trainer Platform")
        header.setStyleSheet("font-size: 18px; color: #026937; margin-bottom: 10px;")
        header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_layout.addWidget(header)

        # Tab Widget
        self.tabs = QTabWidget()
        
        # --- LOGIN TAB ---
        self.login_tab = QWidget()
        login_layout = QFormLayout()
        login_layout.setContentsMargins(20, 20, 20, 20)
        login_layout.setSpacing(15)

        self.login_username = QLineEdit()
        self.login_password = QLineEdit()
        self.login_password.setEchoMode(QLineEdit.EchoMode.Password)
        
        self.btn_login = QPushButton("Log In")
        self.btn_login.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_login.setAutoDefault(True) # Helps Windows recognize Enter key

        # Allow Enter key to trigger login when typing inside the text boxes
        self.login_username.returnPressed.connect(self.btn_login.click)
        self.login_password.returnPressed.connect(self.btn_login.click)
        self.btn_login.clicked.connect(self.handle_login)

        login_layout.addRow(QLabel("Username:"), self.login_username)
        login_layout.addRow(QLabel("Password:"), self.login_password)
        login_layout.addRow(self.btn_login)
        self.login_tab.setLayout(login_layout)

        # --- REGISTER TAB ---
        self.register_tab = QWidget()
        reg_layout = QFormLayout()
        reg_layout.setContentsMargins(20, 20, 20, 20)
        reg_layout.setSpacing(15)

        self.reg_username = QLineEdit()
        self.reg_password = QLineEdit()
        self.reg_password.setEchoMode(QLineEdit.EchoMode.Password)
        self.reg_confirm = QLineEdit()
        self.reg_confirm.setEchoMode(QLineEdit.EchoMode.Password)

        self.btn_register = QPushButton("Create Account")
        self.btn_register.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_register.setAutoDefault(True)

        # Allow Enter key to trigger registration when typing inside text boxes
        self.reg_username.returnPressed.connect(self.btn_register.click)
        self.reg_password.returnPressed.connect(self.btn_register.click)
        self.reg_confirm.returnPressed.connect(self.btn_register.click)
        self.btn_register.clicked.connect(self.handle_register)

        reg_layout.addRow(QLabel("Username:"), self.reg_username)
        reg_layout.addRow(QLabel("Password:"), self.reg_password)
        reg_layout.addRow(QLabel("Confirm:"), self.reg_confirm)
        reg_layout.addRow(self.btn_register)
        self.register_tab.setLayout(reg_layout)

        # Add tabs to widget
        self.tabs.addTab(self.login_tab, "Log In")
        self.tabs.addTab(self.register_tab, "Register")
        
        main_layout.addWidget(self.tabs)
        self.setLayout(main_layout)

    def handle_login(self):
        """Validates credentials and routes the user based on their role."""
        username = self.login_username.text().strip()
        password = self.login_password.text()

        if not username or not password:
            QMessageBox.warning(self, "Input Error", "Please fill in all fields.")
            return

        success, message = self.db.authenticate_user(username, password)

        if success:
            QMessageBox.information(self, "Success", message)
            
            users = self.db._read_json(self.db.users_file)
            user_role = users[username].get("role", "user")

            if user_role == "admin":
                self.admin_dashboard = AdminDashboardView(self.db)
                self.admin_dashboard.show()
                self.close()
            else:
                # Launch the actual Workout Dashboard for standard users
                self.workout_dashboard = WorkoutDashboardView(self.db, username)
                self.workout_dashboard.show()
                self.close()
        else:
            QMessageBox.critical(self, "Authentication Failed", message)

    def handle_register(self):
        """Validates new account data and creates a standard user profile."""
        username = self.reg_username.text().strip()
        password = self.reg_password.text()
        confirm = self.reg_confirm.text()

        if not username or not password or not confirm:
            QMessageBox.warning(self, "Input Error", "Please fill in all fields.")
            return

        if password != confirm:
            QMessageBox.warning(self, "Mismatch", "Passwords do not match.")
            return

        success, message = self.db.register_user(username, password)

        if success:
            QMessageBox.information(self, "Success", message)
            self.tabs.setCurrentIndex(0) 
            self.login_username.setText(username)
            self.login_password.clear()
            self.reg_username.clear()
            self.reg_password.clear()
            self.reg_confirm.clear()
        else:
            QMessageBox.warning(self, "Registration Failed", message)

    def keyPressEvent(self, event):
        """Forces the Enter/Return key to click a button if it is currently highlighted."""
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self.btn_login.hasFocus():
                self.btn_login.click()
                return
            elif self.btn_register.hasFocus():
                self.btn_register.click()
                return
        super().keyPressEvent(event)