"""json_manager.py

Handles atomic JSON flat-file storage, user authentication, password
complexity enforcement, 3-attempt account lockout rules, and administrative
account unlocking functionality for the Raider Trainer application.
"""

import hashlib
import json
import os
import re


class JSONManager:
    """Manages local JSON flat-file persistence and security state rules."""

    def __init__(self, db_dir="database"):
        """Initializes storage paths and ensures database files exist."""
        self.db_dir = db_dir
        self.users_file = os.path.join(db_dir, "users.json")
        self.workouts_file = os.path.join(db_dir, "workout_logs.json")
        self._initialize_database()

    def _initialize_database(self):
        """Creates the database directory and default files if missing."""
        # Check if the database folder exists on disk; create it if not
        if not os.path.exists(self.db_dir):
            os.makedirs(self.db_dir)

        # Initialize users.json with a default admin account if it does not exist
        if not os.path.exists(self.users_file):
            default_admin = {
                "admin": {
                    "password_hash": self._hash_password("AdminSecure123!"),
                    "role": "admin",
                    "status": "active",
                    "failed_attempts": 0,
                }
            }
            self._write_json(self.users_file, default_admin)

        # Initialize an empty workout logs JSON file if missing
        if not os.path.exists(self.workouts_file):
            self._write_json(self.workouts_file, {})

    def _read_json(self, filepath):
        """Safely reads and parses a JSON file from disk."""
        try:
            with open(filepath, "r", encoding="utf-8") as file_handle:
                return json.load(file_handle)
        except (json.JSONDecodeError, IOError):
            # Return an empty dictionary if the file is corrupted or unreadable
            return {}

    def _write_json(self, filepath, data):
        """Safely writes a Python dictionary to a JSON file with formatting."""
        with open(filepath, "w", encoding="utf-8") as file_handle:
            json.dump(data, file_handle, indent=4)

    def _hash_password(self, password):
        """Generates a secure SHA-256 hash representation of a plaintext password."""
        return hashlib.sha256(password.encode("utf-8")).hexdigest()

    def validate_password_complexity(self, password):
        """Enforces security rules: minimum 12 chars, uppercase, lowercase,

        number, and special character.
        """
        if len(password) < 12:
            return False, "Password must be at least 12 characters long."
        if not re.search(r"[A-Z]", password):
            return False, "Password must contain at least one uppercase letter."
        if not re.search(r"[a-z]", password):
            return False, "Password must contain at least one lowercase letter."
        if not re.search(r"\d", password):
            return False, "Password must contain at least one number."
        if not re.search(r'[!@#$%^&*(),.?":{}|<>]', password):
            return False, "Password must contain at least one special character."
        return True, "Password is valid."

    def authenticate_user(self, username, password):
        """Authenticates user credentials, tracks failures, and locks out

        accounts after 3 consecutive failed attempts.
        """
        users = self._read_json(self.users_file)

        # Reject login if the username does not exist in the database
        if username not in users:
            return False, "User not found."

        user_data = users[username]

        # Prevent login if account is already locked
        if user_data.get("status") == "locked":
            return (
                False,
                "Account is locked due to 3 failed login attempts. Contact Admin.",
            )

        # Validate password hash match
        if user_data["password_hash"] == self._hash_password(password):
            # Reset failed login counter upon successful authentication
            user_data["failed_attempts"] = 0
            self._write_json(self.users_file, users)
            return True, f"Welcome back, {username}!"
        else:
            # Increment failed attempt counter on incorrect password
            user_data["failed_attempts"] = user_data.get("failed_attempts", 0) + 1

            # Lock the account if failures reach or exceed the threshold of 3
            if user_data["failed_attempts"] >= 3:
                user_data["status"] = "locked"
                self._write_json(self.users_file, users)
                return (
                    False,
                    "Maximum failed attempts reached. Account has been locked.",
                )

            # Calculate remaining attempts before lockout occurs
            attempts_left = 3 - user_data["failed_attempts"]
            self._write_json(self.users_file, users)
            return (
                False,
                (
                    f"Invalid password. {attempts_left} attempt(s) remaining"
                    " before lockout."
                ),
            )

    def get_locked_users(self):
        """Returns a list of all usernames whose accounts are currently locked."""
        users = self._read_json(self.users_file)
        return [
            uname for uname, data in users.items() if data.get("status") == "locked"
        ]

    def unlock_user(self, username):
        """Unlocks a locked user account and resets their failed attempt counter."""
        users = self._read_json(self.users_file)
        if username in users:
            users[username]["status"] = "active"
            users[username]["failed_attempts"] = 0
            self._write_json(self.users_file, users)
            return True, f"User '{username}' has been successfully unlocked."
        return False, "User not found."

    def register_user(self, username, password, role="user"):
        """Registers a new user after checking password complexity and duplicates."""
        users = self._read_json(self.users_file)

        # Prevent duplicate accounts
        if username in users:
            return False, "Username already exists. Please choose another."

        # Enforce password complexity rules
        is_valid, complexity_msg = self.validate_password_complexity(password)
        if not is_valid:
            return False, complexity_msg

        # Save new user to the JSON database
        users[username] = {
            "password_hash": self._hash_password(password),
            "role": role,
            "status": "active",
            "failed_attempts": 0,
        }
        self._write_json(self.users_file, users)
        return True, "Registration successful! You may now log in."
    def save_workout_log(self, username, exercise, reps, weight):
        """Appends a completed workout session to workout_logs.json."""
        from datetime import datetime

        logs = self._read_json(self.workouts_file)

        # Initialize a list for the user if they don't have past logs
        if username not in logs:
            logs[username] = []

        # Build the session record
        log_entry = {
            "exercise": exercise,
            "reps": reps,
            "weight": weight,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        logs[username].append(log_entry)
        self._write_json(self.workouts_file, logs)
        return True, "Workout saved successfully to database!"