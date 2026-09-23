"""admin_dashboard.py

Provides the PyQt6 administrative management interface allowing supervisors
to review locked accounts and restore authentication access.
"""

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QWidget,
)


class AdminDashboardView(QWidget):
    """Graphical interface for managing locked user security states."""

    def __init__(self, json_manager):
        """Initializes the admin window with reference to the JSON database manager."""
        super().__init__()
        self.json_manager = json_manager
        self.init_ui()

    def init_ui(self):
        """Sets up window dimensions, styling rules, and layout widgets."""
        self.setWindowTitle("Raider Trainer | Admin Dashboard")
        self.resize(450, 350)

        # Apply global stylesheet adhering to project design standards
        self.setStyleSheet(
            """
            /* Added color: #111827; to the base QWidget to force dark text globally */
            QWidget { background-color: #f3f4f6; color: #111827; font-family: Inter, sans-serif; }
            QLabel { font-size: 14px; font-weight: bold; }
            
            QPushButton { 
                background-color: #026937; color: white; border-radius: 6px; 
                padding: 8px 16px; font-weight: bold; font-size: 13px; 
            }
            QPushButton:hover { background-color: #014d28; }
            QListWidget { background: white; border: 1px solid #e5e7eb; border-radius: 6px; padding: 5px; }
            """
        )

        # Main vertical layout container
        layout = QVBoxLayout()
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)

        # Title text label
        title_label = QLabel("Admin Security Panel: Locked Accounts")
        layout.addWidget(title_label)

        # List box widget to display locked account usernames
        self.locked_list_widget = QListWidget()
        layout.addWidget(self.locked_list_widget)

        # Horizontal layout for control buttons
        btn_layout = QHBoxLayout()

        # Refresh button to reload the locked account list from disk
        self.refresh_btn = QPushButton("Refresh List")
        self.refresh_btn.setStyleSheet("background-color: #4b5563;")
        self.refresh_btn.clicked.connect(self.load_locked_users)
        btn_layout.addWidget(self.refresh_btn)

        # Action button to restore selected user accounts
        self.unlock_btn = QPushButton("Unlock Selected Account")
        self.unlock_btn.clicked.connect(self.unlock_selected_account)
        btn_layout.addWidget(self.unlock_btn)

        layout.addLayout(btn_layout)
        self.setLayout(layout)

        # Populate list widget upon initialization
        self.load_locked_users()

    def load_locked_users(self):
        """Fetches locked accounts from JSON storage and populates the list view."""
        self.locked_list_widget.clear()
        locked_users = self.json_manager.get_locked_users()

        # Handle UI state based on whether locked accounts exist
        if not locked_users:
            self.locked_list_widget.addItem("No locked accounts found.")
            self.unlock_btn.setEnabled(False)
        else:
            self.unlock_btn.setEnabled(True)
            for username in locked_users:
                self.locked_list_widget.addItem(username)

    def unlock_selected_account(self):
        """Unlocks the user account highlighted within the list widget."""
        selected_item = self.locked_list_widget.currentItem()

        # Show warning popup if no item is selected
        if not selected_item:
            QMessageBox.warning(
                self, "Selection Error", "Please select a user account to unlock."
            )
            return

        username = selected_item.text()
        success, message = self.json_manager.unlock_user(username)

        # Display success or failure message boxes based on database response
        if success:
            QMessageBox.information(self, "Success", message)
            self.load_locked_users()
        else:
            QMessageBox.critical(self, "Error", message)