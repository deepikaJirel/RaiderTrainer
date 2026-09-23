"""main.py

Primary entry point for the Raider Trainer application. Initializes core
database structures and launches the authentication GUI.
"""

import sys
from PyQt6.QtWidgets import QApplication
from models.json_manager import JSONManager
from views.login_window import LoginWindow


def main():
    """Initializes the Qt application loop and displays the Login Screen."""
    app = QApplication(sys.argv)

    # Initialize the local JSON flat-file storage manager
    db_manager = JSONManager()
    print("Raider Trainer Database & Security Layer Initialized Successfully.")

    # Instantiate and display the universal Login Window
    login_screen = LoginWindow(db_manager)
    login_screen.show()

    # Execute the application event loop and exit cleanly when closed
    sys.exit(app.exec())


if __name__ == "__main__":
    main()