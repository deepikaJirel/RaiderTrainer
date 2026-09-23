# Raider Trainer

A secure, desktop-based fitness tracking and form-analysis platform built with **Python**, **PyQt6**, and a local JSON storage architecture. Developed as a student project at Wright State University.

## 🚀 Current Features & Architecture

Raider Trainer is divided into modular security and interface layers:

### Phase 1: Backend Data & Security Layer (`models/`)
* **`json_manager.py`**: Manages flat-file JSON storage (`users.json`, `workout_logs.json`), handles SHA-256 password hashing, enforces strict 12-character complexity rules, and tracks failed login attempts for automated 3-attempt account lockouts.
* **`admin_dashboard.py`**: A dedicated PyQt6 security panel that allows administrators to view locked accounts and instantly restore user access.

### Phase 2: Front-End GUI & Workflows (`views/`)
* **`login_window.py`**: A tabbed authentication screen for logging in and registering new accounts. Includes robust input validation, WSU-themed design styling, keyboard tabbing accessibility, and role-based routing.
* **`workout_dashboard.py`**: The primary user interface for standard users. Features a live session timer, weight/load selector (in lbs), dynamic start/stop workout controls, and automatic database persistence for completed sessions.
* **`main.py`**: The primary application entry point that initializes the database environment and launches the authentication GUI.

---

## 📂 Project Structure

```text
Raider-Trainer/
│
├── database/            # Local JSON storage directory (auto-generated)
│   ├── users.json       # User credentials, roles, and lockout tracking
│   └── workout_logs.json# Saved workout telemetry and session history
│
├── models/
│   └── json_manager.py  # Data handling, hashing, and security rules
│
├── views/
│   ├── admin_dashboard.py   # Administrator account lockout panel
│   ├── login_window.py      # Universal login and registration screen
│   └── workout_dashboard.py # User workout telemetry and timer interface
│
├── .gitignore           # Excludes bytecode, venv, and local database files
└── main.py              # Application entry point
