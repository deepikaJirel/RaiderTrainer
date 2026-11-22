from datetime import datetime
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import shutil

from core.exercises import EXERCISE_NAMES


class DataStore:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.users_file = self.data_dir / "users.json"
        self.exercise_file = self.data_dir / "exercise.json"
        self.audit_file = self.data_dir / "admin_audit.json"
        self.routines_file = self.data_dir / "routines.json"

    # -----------------------------------------------------
    # NORMALIZATION HELPERS
    # -----------------------------------------------------

    @staticmethod
    def normalize_user_record(record):
        if not isinstance(record, dict):
            record = {}

        raw_goals = record.get("weekly_goals")
        if not isinstance(raw_goals, dict):
            raw_goals = {}

        try:
            legacy_workouts = int(record.get("weekly_goal", 3))
        except (TypeError, ValueError):
            legacy_workouts = 3

        try:
            workouts_target = max(1, int(raw_goals.get("workouts", legacy_workouts)))
        except (TypeError, ValueError):
            workouts_target = max(1, legacy_workouts)

        try:
            reps_target = max(0, int(raw_goals.get("total_reps", 0)))
        except (TypeError, ValueError):
            reps_target = 0

        try:
            volume_target = max(0.0, float(raw_goals.get("total_volume", 0.0)))
        except (TypeError, ValueError):
            volume_target = 0.0

        volume_unit = str(raw_goals.get("volume_unit", "lb")).lower()
        if volume_unit not in ("lb", "kg"):
            volume_unit = "lb"

        try:
            min_form_score = max(0, min(100, int(raw_goals.get("min_form_score", 0))))
        except (TypeError, ValueError):
            min_form_score = 0

        raw_ex_goals = raw_goals.get("exercises")
        if not isinstance(raw_ex_goals, dict):
            raw_ex_goals = {}

        exercises_goals = {}
        for ex_name in EXERCISE_NAMES:
            ex_entry = raw_ex_goals.get(ex_name)
            if not isinstance(ex_entry, dict):
                ex_entry = {}
            try:
                ex_sessions = max(0, int(ex_entry.get("sessions", 0)))
            except (TypeError, ValueError):
                ex_sessions = 0
            try:
                ex_weight = max(0.0, float(ex_entry.get("target_weight", 0.0)))
            except (TypeError, ValueError):
                ex_weight = 0.0
            ex_w_unit = str(ex_entry.get("weight_unit", "lb")).lower()
            if ex_w_unit not in ("lb", "kg"):
                ex_w_unit = "lb"
            try:
                ex_volume = max(0.0, float(ex_entry.get("target_volume", 0.0)))
            except (TypeError, ValueError):
                ex_volume = 0.0
            ex_v_unit = str(ex_entry.get("volume_unit", "lb")).lower()
            if ex_v_unit not in ("lb", "kg"):
                ex_v_unit = "lb"

            exercises_goals[ex_name] = {
                "sessions": ex_sessions,
                "target_weight": ex_weight,
                "weight_unit": ex_w_unit,
                "target_volume": ex_volume,
                "volume_unit": ex_v_unit,
            }

        raw_profile = record.get("body_profile")
        if not isinstance(raw_profile, dict):
            raw_profile = {}

        gender = str(raw_profile.get("gender", "Male")).strip().title()
        if gender not in ("Male", "Female", "Neutral"):
            gender = "Male"

        try:
            height_cm = max(135.0, min(220.0, float(raw_profile.get("height_cm", 175.0))))
        except (TypeError, ValueError):
            height_cm = 175.0

        try:
            weight_kg = max(40.0, min(200.0, float(raw_profile.get("weight_kg", 75.0))))
        except (TypeError, ValueError):
            weight_kg = 75.0

        unit_system = str(raw_profile.get("unit_system", "imperial")).lower()
        if unit_system not in ("imperial", "metric"):
            unit_system = "imperial"

        return {
            "password": str(record.get("password", "")),
            "role": str(record.get("role", "user")),
            "locked": bool(record.get("locked", False)),
            "attempts": int(record.get("attempts", 0)),
            "must_change_password": bool(record.get("must_change_password", False)),
            "weekly_goal": workouts_target,
            "weekly_goals": {
                "workouts": workouts_target,
                "total_reps": reps_target,
                "total_volume": volume_target,
                "volume_unit": volume_unit,
                "min_form_score": min_form_score,
                "exercises": exercises_goals,
            },
            "body_profile": {
                "gender": gender,
                "height_cm": round(height_cm, 1),
                "weight_kg": round(weight_kg, 1),
                "unit_system": unit_system,
            },
        }

    def normalize_workout_record(self, record):
        if not isinstance(record, dict):
            record = {}
        raw_feedback = record.get("rep_feedback", [])
        clean_feedback = []
        if isinstance(raw_feedback, list):
            for entry in raw_feedback:
                if isinstance(entry, dict):
                    clean_feedback.append({
                        "set_number": int(entry.get("set_number", 1)),
                        "rep_number": int(entry.get("rep_number", 1)),
                        "form_feedback": str(entry.get("form_feedback", "Correct")),
                        "tut_seconds": round(float(entry.get("tut_seconds", 0.0)), 2),
                        "concentric_sec": round(float(entry.get("concentric_sec", 0.0)), 2),
                        "isometric_sec": round(float(entry.get("isometric_sec", 0.0)), 2),
                        "eccentric_sec": round(float(entry.get("eccentric_sec", 0.0)), 2),
                        "peak_angle": (
                            round(float(entry["peak_angle"]), 1)
                            if entry.get("peak_angle") is not None
                            else None
                        ),
                    })

        existing_sid = record.get("session_id")
        return {
            "session_id": str(existing_sid) if existing_sid else secrets.token_hex(8),
            "username": str(record.get("username", "")),
            "date": str(record.get("date", datetime.now().strftime("%m/%d/%Y"))),
            "exercise": str(record.get("exercise", "")),
            "weight": str(record.get("weight", "0 lb")),
            "reps": int(record.get("reps", 1)),
            "sets": int(record.get("sets", 1)),
            "rest": int(record.get("rest", 30)),
            "correct": int(record.get("correct", 0)),
            "intermediate": int(record.get("intermediate", 0)),
            "wrong": int(record.get("wrong", 0)),
            "completed": bool(record.get("completed", True)),
            "ended_early": bool(record.get("ended_early", False)),
            "sets_skipped": int(record.get("sets_skipped", 0)),
            "duration_seconds": int(record.get("duration_seconds", 0)),
            "tut_seconds": round(float(record.get("tut_seconds", 0.0)), 2),
            "concentric_sec": round(float(record.get("concentric_sec", 0.0)), 2),
            "isometric_sec": round(float(record.get("isometric_sec", 0.0)), 2),
            "eccentric_sec": round(float(record.get("eccentric_sec", 0.0)), 2),
            "avg_peak_angle": (
                round(float(record["avg_peak_angle"]), 1)
                if record.get("avg_peak_angle") is not None
                else None
            ),
            "rep_feedback": clean_feedback,
        }

    def normalize_routine_record(self, record):
        if not isinstance(record, dict):
            record = {}
        return {
            "routine_id": str(record.get("routine_id") or secrets.token_hex(8)),
            "username": str(record.get("username", "")),
            "name": str(record.get("name", "Custom Routine")),
            "exercise": str(record.get("exercise", "Bicep Curl")),
            "weight": str(record.get("weight", "10 lb")),
            "reps": int(record.get("reps", 10)),
            "sets": int(record.get("sets", 3)),
            "rest": int(record.get("rest", 30)),
            "created_at": str(record.get("created_at", datetime.now().strftime("%m/%d/%Y"))),
        }

    # -----------------------------------------------------
    # USERS & PASSWORDS
    # -----------------------------------------------------

    def load_users(self):
        self.users_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.users_file.exists():
            with open(self.users_file, "w", encoding="utf-8") as file:
                json.dump({}, file, indent=4)
            return {}

        try:
            with open(self.users_file, "r", encoding="utf-8") as file:
                data = json.load(file)
            if not isinstance(data, dict):
                raise ValueError("Invalid users schema")

            normalized = {
                username: self.normalize_user_record(record)
                for username, record in data.items()
                if isinstance(username, str) and username.strip()
            }
            if normalized != data:
                with open(self.users_file, "w", encoding="utf-8") as file:
                    json.dump(normalized, file, indent=4)
            return normalized
        except (json.JSONDecodeError, OSError, ValueError):
            with open(self.users_file, "w", encoding="utf-8") as file:
                json.dump({}, file, indent=4)
            return {}

    def save_users(self, users):
        self.users_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.users_file, "w", encoding="utf-8") as file:
            json.dump(users, file, indent=4)

    @staticmethod
    def hash_password(password):
        salt = secrets.token_hex(16)
        digest = hashlib.sha256(f"{salt}:{password}".encode("utf-8")).hexdigest()
        return f"{salt}${digest}"

    @staticmethod
    def verify_password(stored_password, provided_password):
        if not stored_password or not provided_password:
            return False
        if "$" in stored_password:
            salt, expected_digest = stored_password.split("$", 1)
            candidate_digest = hashlib.sha256(
                f"{salt}:{provided_password}".encode("utf-8")
            ).hexdigest()
            return hmac.compare_digest(expected_digest, candidate_digest)
        return hmac.compare_digest(stored_password, provided_password)

    # -----------------------------------------------------
    # WORKOUT HISTORY
    # -----------------------------------------------------

    def load_history(self):
        self.exercise_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.exercise_file.exists():
            with open(self.exercise_file, "w", encoding="utf-8") as file:
                json.dump({"workout_history": []}, file, indent=4)
            return []

        try:
            with open(self.exercise_file, "r", encoding="utf-8") as file:
                data = json.load(file)
            raw_history = data.get("workout_history", [])
            if not isinstance(raw_history, list):
                raise ValueError("Invalid workout_history schema")

            normalized = [self.normalize_workout_record(item) for item in raw_history]
            if normalized != raw_history:
                with open(self.exercise_file, "w", encoding="utf-8") as file:
                    json.dump({"workout_history": normalized}, file, indent=4)
            return normalized
        except (json.JSONDecodeError, OSError, ValueError):
            with open(self.exercise_file, "w", encoding="utf-8") as file:
                json.dump({"workout_history": []}, file, indent=4)
            return []

    def save_history(self, history):
        self.exercise_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.exercise_file, "w", encoding="utf-8") as file:
            json.dump({"workout_history": history}, file, indent=4)

    # -----------------------------------------------------
    # SAVED ROUTINES
    # -----------------------------------------------------

    def load_routines(self):
        self.routines_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.routines_file.exists():
            with open(self.routines_file, "w", encoding="utf-8") as file:
                json.dump({"routines": []}, file, indent=4)
            return []

        try:
            with open(self.routines_file, "r", encoding="utf-8") as file:
                data = json.load(file)
            raw_routines = data.get("routines", [])
            if not isinstance(raw_routines, list):
                raise ValueError("Invalid routines schema")

            normalized = [self.normalize_routine_record(item) for item in raw_routines]
            if normalized != raw_routines:
                with open(self.routines_file, "w", encoding="utf-8") as file:
                    json.dump({"routines": normalized}, file, indent=4)
            return normalized
        except (json.JSONDecodeError, OSError, ValueError):
            with open(self.routines_file, "w", encoding="utf-8") as file:
                json.dump({"routines": []}, file, indent=4)
            return []

    def save_routines(self, routines):
        self.routines_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.routines_file, "w", encoding="utf-8") as file:
            json.dump({"routines": routines}, file, indent=4)

    # -----------------------------------------------------
    # ADMIN AUDIT LOG & BACKUPS
    # -----------------------------------------------------

    def load_admin_audit(self):
        self.audit_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.audit_file.exists():
            with open(self.audit_file, "w", encoding="utf-8") as file:
                json.dump({"audit_log": []}, file, indent=4)
            return []

        try:
            with open(self.audit_file, "r", encoding="utf-8") as file:
                data = json.load(file)
            entries = data.get("audit_log", [])
            return entries if isinstance(entries, list) else []
        except (json.JSONDecodeError, OSError):
            return []

    def log_admin_action(self, admin_user, action, target_user, details=""):
        entries = self.load_admin_audit()
        entries.append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "admin": admin_user or "system",
            "action": action,
            "target": target_user,
            "details": details
        })
        entries = entries[-250:]
        with open(self.audit_file, "w", encoding="utf-8") as file:
            json.dump({"audit_log": entries}, file, indent=4)

    def snapshot_before_restore(self):
        backup_dir = self.data_dir / "pre_restore_snapshots"
        backup_dir.mkdir(parents=True, exist_ok=True)
        snap_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        for src, prefix in (
            (self.users_file, "users"),
            (self.exercise_file, "exercise"),
            (self.routines_file, "routines"),
        ):
            if src.exists():
                shutil.copy2(src, backup_dir / f"{prefix}_{snap_tag}.json")