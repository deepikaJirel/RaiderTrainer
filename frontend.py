import customtkinter as ctk
import math
import time
from ultralytics import YOLO
import cv2
import easyocr
from PIL import Image, ImageTk
from pathlib import Path
from datetime import datetime, timedelta
import string
import csv
import json
import re
import hashlib
import hmac
import secrets
import shutil
from tkinter import filedialog
import io
import struct
import threading
import wave

try:
    import winsound
except ImportError:
    winsound = None


# =========================================================
# RAIDERTRAINER COLORS
# =========================================================

ctk.set_appearance_mode("dark")

BG = "#0B0F0E"
CARD = "#151B18"
CARD_LIGHT = "#1C2521"

GREEN = "#176B4A"
GREEN_HOVER = "#21865F"

MINT = "#9EDBC0"

WHITE = "#F7F9F8"
GRAY = "#A6B0AB"

RED = "#E66A73"
ORANGE = "#E6B566"
SUCCESS = "#76C893"

BORDER = "#2A3731"


# =========================================================
# MAIN APPLICATION
# =========================================================

class RaiderTrainerApp(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("RaiderTrainer")
        self.geometry("1200x760")
        self.minsize(1050, 680)

        self.configure(fg_color=BG)
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.current_user = None
        self.pose_model = None
        self.pose_state = "down"
        self.lowest_left_angle = 180
        self.lowest_right_angle = 180
        self.tracking_start_time = 0
        self.pose_tracking_active = False
        self.calibration_passed = False
        self.calibration_hold_start = None
        self.calibration_required_sec = 2.0
        # Used to stop old timers when switching screens
        self.screen_token = 0

        self.data_dir = (
            Path(__file__).resolve().parent
            / "data"
        )

        self.users_file = (
            self.data_dir
            / "users.json"
        )

        self.exercise_file = (
            self.data_dir
            / "exercise.json"
        )

        self.audit_file = (
            self.data_dir
            / "admin_audit.json"
        )

        self.routines_file = (
            self.data_dir
            / "routines.json"
        )

        self.users = self.load_users()
        self.history = self.load_exercise_history()
        self.routines = self.load_routines()

        self.workout = {}

        # Lazy-load EasyOCR when the dumbbell scanner is opened
        self.ocr_reader = None
        self.camera_feed = None
        self.selected_camera_index = 0
        self.available_cameras = None
        self.mirror_camera = True
        self.audio_cues_enabled = True

        self.logo = self.load_logo()

        self.show_welcome()

    # =====================================================
    # GENERAL FUNCTIONS
    # =====================================================

    def normalize_user_record(self, record):
        if not isinstance(record, dict):
            record = {}
        return {
            "password": str(record.get("password", "")),
            "role": str(record.get("role", "user")),
            "locked": bool(record.get("locked", False)),
            "attempts": int(record.get("attempts", 0)),
            "must_change_password": bool(
                record.get("must_change_password", False)
            )
        }

    def normalize_workout_record(self, record):
        if not isinstance(record, dict):
            record = {}

        correct = int(record.get("correct", 0))
        intermediate = int(record.get("intermediate", 0))
        wrong = int(record.get("wrong", 0))
        sets = max(1, int(record.get("sets", 1)))
        reps = max(1, int(record.get("reps", 1)))
        rest = max(1, int(record.get("rest", 30)))
        sets_skipped = max(0, int(record.get("sets_skipped", 0)))
        ended_early = bool(record.get("ended_early", False))
        total_done = correct + intermediate + wrong

        if "completed" in record:
            completed = bool(record["completed"])
        else:
            completed = (
                not ended_early
                and sets_skipped == 0
                and total_done >= (sets * reps)
            )

        raw_feedback = record.get("rep_feedback", [])
        rep_feedback = (
            raw_feedback if isinstance(raw_feedback, list) else []
        )

        return {
            "session_id": str(
                record.get("session_id", secrets.token_hex(8))
            ),
            "username": str(record.get("username", "unknown")),
            "date": str(
                record.get("date", datetime.now().strftime("%m/%d/%Y"))
            ),
            "exercise": str(record.get("exercise", "Bicep Curl")),
            "weight": str(record.get("weight", "0 lb")),
            "reps": reps,
            "sets": sets,
            "rest": rest,
            "correct": correct,
            "intermediate": intermediate,
            "wrong": wrong,
            "completed": completed,
            "ended_early": ended_early,
            "sets_skipped": sets_skipped,
            "duration_seconds": max(
                1, int(record.get("duration_seconds", 1))
            ),
            "rep_feedback": rep_feedback
        }

    def normalize_routine_record(self, record):
        if not isinstance(record, dict):
            record = {}

        exercise = str(record.get("exercise", "Bicep Curl"))
        if exercise not in ("Bicep Curl", "Shoulder Press", "Lateral Raise"):
            exercise = "Bicep Curl"

        return {
            "id": str(record.get("id", secrets.token_hex(8))),
            "username": str(record.get("username", "unknown")),
            "name": str(record.get("name", "Custom Preset")).strip() or "Custom Preset",
            "exercise": exercise,
            "weight": str(record.get("weight", "10 lb")),
            "reps": max(1, int(record.get("reps", 10))),
            "rest": max(1, int(record.get("rest", 30))),
            "sets": max(1, int(record.get("sets", 3))),
            "created_at": str(
                record.get("created_at", datetime.now().strftime("%m/%d/%Y"))
            )
        }

    def load_routines(self):
        self.routines_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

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

            normalized = [
                self.normalize_routine_record(item)
                for item in raw_routines
            ]
            if normalized != raw_routines:
                with open(self.routines_file, "w", encoding="utf-8") as file:
                    json.dump({"routines": normalized}, file, indent=4)
            return normalized

        except (json.JSONDecodeError, OSError, ValueError):
            with open(self.routines_file, "w", encoding="utf-8") as file:
                json.dump({"routines": []}, file, indent=4)
            return []

    def save_routines(self):
        self.routines_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(self.routines_file, "w", encoding="utf-8") as file:
            json.dump(
                {"routines": self.routines},
                file,
                indent=4
            )

    def load_users(self):
        self.users_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Create an empty users.json with no default user or admin accounts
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

    def save_users(self):
        self.users_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(self.users_file, "w", encoding="utf-8") as file:
            json.dump(self.users, file, indent=4)

    def hash_password(self, password):
        salt = secrets.token_hex(16)
        digest = hashlib.sha256(
            f"{salt}:{password}".encode("utf-8")
        ).hexdigest()
        return f"{salt}${digest}"

    def verify_password(self, stored_password, provided_password):
        if not stored_password or not provided_password:
            return False

        if "$" in stored_password:
            salt, expected_digest = stored_password.split("$", 1)
            candidate_digest = hashlib.sha256(
                f"{salt}:{provided_password}".encode("utf-8")
            ).hexdigest()
            return hmac.compare_digest(
                expected_digest,
                candidate_digest
            )

        # Fallback for any legacy plaintext account in local users.json
        return hmac.compare_digest(
            stored_password,
            provided_password
        )

    def load_admin_audit(self):
        self.audit_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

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

    def log_admin_action(self, action, target_user, details=""):
        entries = self.load_admin_audit()
        entries.append(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "admin": self.current_user or "system",
                "action": action,
                "target": target_user,
                "details": details
            }
        )
        # Keep most recent 250 audit entries
        entries = entries[-250:]

        with open(self.audit_file, "w", encoding="utf-8") as file:
            json.dump({"audit_log": entries}, file, indent=4)

    def backup_app_data(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"raidertrainer_backup_{timestamp}.json"

        save_path = filedialog.asksaveasfilename(
            title="Export RaiderTrainer Data Backup",
            defaultextension=".json",
            initialfile=default_name,
            filetypes=[("JSON Backup Files", "*.json")]
        )
        if not save_path:
            return

        payload = {
            "backup_version": 2,
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "users": self.users,
            "workout_history": self.history,
            "routines": self.routines
        }

        try:
            with open(save_path, "w", encoding="utf-8") as file:
                json.dump(payload, file, indent=4)

            self.log_admin_action(
                "BACKUP_EXPORT",
                "system",
                Path(save_path).name
            )

            if (
                getattr(self, "admin_message", None) is not None
                and self.admin_message.winfo_exists()
            ):
                self.admin_message.configure(
                    text=f"Backup exported to {Path(save_path).name}.",
                    text_color=SUCCESS
                )
        except OSError as error:
            if (
                getattr(self, "admin_message", None) is not None
                and self.admin_message.winfo_exists()
            ):
                self.admin_message.configure(
                    text=f"Backup failed: {error}",
                    text_color=RED
                )

    def restore_app_data(self):
        open_path = filedialog.askopenfilename(
            title="Select RaiderTrainer Backup JSON",
            filetypes=[("JSON Backup Files", "*.json")]
        )
        if not open_path:
            return

        try:
            with open(open_path, "r", encoding="utf-8") as file:
                payload = json.load(file)

            if (
                not isinstance(payload, dict)
                or "users" not in payload
                or "workout_history" not in payload
                or not isinstance(payload["users"], dict)
                or not isinstance(payload["workout_history"], list)
            ):
                raise ValueError("Selected file is not a valid RaiderTrainer backup.")

            # Save safety snapshot of current files before overwriting
            backup_dir = self.data_dir / "pre_restore_snapshots"
            backup_dir.mkdir(parents=True, exist_ok=True)
            snap_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
            if self.users_file.exists():
                shutil.copy2(
                    self.users_file,
                    backup_dir / f"users_{snap_tag}.json"
                )
            if self.exercise_file.exists():
                shutil.copy2(
                    self.exercise_file,
                    backup_dir / f"exercise_{snap_tag}.json"
                )
            if self.routines_file.exists():
                shutil.copy2(
                    self.routines_file,
                    backup_dir / f"routines_{snap_tag}.json"
                )

            restored_users = {
                uname: self.normalize_user_record(rec)
                for uname, rec in payload["users"].items()
                if isinstance(uname, str) and uname.strip()
            }
            restored_history = [
                self.normalize_workout_record(rec)
                for rec in payload["workout_history"]
            ]

            self.users = restored_users
            self.history = restored_history
            self.save_users()
            self.save_exercise_history()

            if isinstance(payload.get("routines"), list):
                self.routines = [
                    self.normalize_routine_record(rec)
                    for rec in payload["routines"]
                ]
                self.save_routines()

            self.log_admin_action(
                "BACKUP_RESTORE",
                "system",
                (
                    f"Restored {len(self.users)} user(s), "
                    f"{len(self.history)} workout(s), and "
                    f"{len(self.routines)} routine(s) from {Path(open_path).name}"
                )
            )

            self.show_admin()
            if (
                getattr(self, "admin_message", None) is not None
                and self.admin_message.winfo_exists()
            ):
                self.admin_message.configure(
                    text=(
                        f"Restored {len(self.users)} user(s), "
                        f"{len(self.history)} workout(s), and "
                        f"{len(self.routines)} routine(s)."
                    ),
                    text_color=SUCCESS
                )
        except Exception as error:
            if (
                getattr(self, "admin_message", None) is not None
                and self.admin_message.winfo_exists()
            ):
                self.admin_message.configure(
                    text=f"Restore failed: {error}",
                    text_color=RED
                )

    def extract_weight(self, text, default_unit="lb"):
        cleaned = text.strip().replace(",", ".")

        # Match either a bare number (e.g., "15") or number + unit (e.g., "15 LB", "7.5 kg")
        match = re.fullmatch(
            r"(\d+(?:\.\d+)?)\s*(LB|LBS|KG|KGS)?",
            cleaned,
            re.IGNORECASE
        )

        if not match:
            match = re.search(
                r"\b(\d+(?:\.\d+)?)\s*(LB|LBS|KG|KGS)?\b",
                cleaned,
                re.IGNORECASE
            )

        if match:
            value = float(match.group(1))
            if value < 0.5 or value > 1500:
                return None

            formatted_val = (
                int(value)
                if value.is_integer()
                else round(value, 2)
            )

            raw_unit = match.group(2)
            if raw_unit:
                unit = "kg" if raw_unit.upper().startswith("KG") else "lb"
            else:
                unit = default_unit

            return f"{formatted_val} {unit}"

        return None

    def preprocess_for_ocr(self, image_bgr):
        # Upscale 2x so small dumbbell markings and digits are easier to detect
        upscaled = cv2.resize(
            image_bgr,
            None,
            fx=2.0,
            fy=2.0,
            interpolation=cv2.INTER_CUBIC
        )

        gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)

        # CLAHE normalizes screen glare AND boosts embossed rubber/iron dumbbell contrast
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # Mild unsharp mask to sharpen digit edges
        blurred = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
        sharpened = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)

        # High-contrast binary fallback for shadowed/low-contrast dumbbells
        adaptive = cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            10
        )

        return [sharpened, adaptive]

    def read_weight_from_image(self, image_bgr, default_unit):
        allowlist = "0123456789.LBKGlbkg "

        for processed in self.preprocess_for_ocr(image_bgr):
            results = self.ocr_reader.readtext(
                processed,
                allowlist=allowlist,
                detail=0
            )

            # 1. Check individual detected text tokens first
            for detected_text in results:
                weight_str = self.extract_weight(
                    detected_text,
                    default_unit=default_unit
                )
                if weight_str is not None:
                    return weight_str

            # 2. Check combined text in case "15" and "LB" were split into separate boxes
            if len(results) > 1:
                combined_text = " ".join(results)
                weight_str = self.extract_weight(
                    combined_text,
                    default_unit=default_unit
                )
                if weight_str is not None:
                    return weight_str

        return None

    def scanWeight(self):
        if (
            getattr(self, "scanner_window", None) is not None
            and self.scanner_window.winfo_exists()
        ):
            self.scanner_window.focus()
            return

        if self.ocr_reader is None:
            self.setup_message.configure(
                text="Loading OCR scanner... please wait.",
                text_color=ORANGE
            )
            self.update_idletasks()

            try:
                self.ocr_reader = easyocr.Reader(["en"])
            except Exception as error:
                print("OCR initialization error:", error)
                self.setup_message.configure(
                    text="Could not initialize OCR scanner.",
                    text_color=RED
                )
                return

            if self.detected_weight is None:
                self.setup_message.configure(text="")
            else:
                self.setup_message.configure(
                    text=f"Weight set to {self.detected_weight}.",
                    text_color=SUCCESS
                )

        available_cameras = self.detect_available_cameras()
        if self.selected_camera_index not in available_cameras:
            self.selected_camera_index = available_cameras[0]
        camera_options = [f"Camera {idx}" for idx in available_cameras]

        self.scanner_feed = cv2.VideoCapture(
            self.selected_camera_index,
            cv2.CAP_DSHOW
        )

        if not self.scanner_feed.isOpened():
            self.scanner_feed.release()
            self.scanner_feed = None
            self.setup_message.configure(
                text="Could not open camera.",
                text_color=RED
            )
            return

        self.scanner_feed.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.scanner_feed.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.latest_scan_frame = None
        self.scanner_active = True

        current_unit = (
            self.weight_unit_selector.get()
            if getattr(self, "weight_unit_selector", None) is not None
            else "lb"
        )

        self.scanner_window = ctk.CTkToplevel(self)
        self.scanner_window.title("Dumbbell Weight Scanner")
        self.scanner_window.geometry("680x695")
        self.scanner_window.resizable(False, False)
        self.scanner_window.configure(fg_color=BG)
        self.scanner_window.transient(self)
        self.scanner_window.grab_set()
        self.scanner_window.protocol(
            "WM_DELETE_WINDOW",
            self.close_scanner
        )

        self.scanner_window.bind(
            "<Return>",
            lambda event: self.capture_and_scan_weight()
        )
        self.scanner_window.bind(
            "<s>",
            lambda event: self.capture_and_scan_weight()
        )
        self.scanner_window.bind(
            "<S>",
            lambda event: self.capture_and_scan_weight()
        )
        self.scanner_window.bind(
            "<Escape>",
            lambda event: self.close_scanner()
        )
        self.scanner_window.bind(
            "<q>",
            lambda event: self.close_scanner()
        )
        self.scanner_window.bind(
            "<Q>",
            lambda event: self.close_scanner()
        )

        ctk.CTkLabel(
            self.scanner_window,
            text="SCAN DUMBBELL WEIGHT",
            font=("Arial", 22, "bold"),
            text_color=WHITE
        ).pack(pady=(16, 4))

        ctk.CTkLabel(
            self.scanner_window,
            text=(
                "1. Center the weight number (e.g., 15, 15 LB, or 10 KG) inside the green box.\n"
                "2. Hold steady and click SCAN NOW."
            ),
            font=("Arial", 13),
            text_color=GRAY,
            justify="center"
        ).pack(pady=(0, 8))

        cam_controls = ctk.CTkFrame(
            self.scanner_window,
            fg_color="transparent"
        )
        cam_controls.pack(pady=(0, 8))

        ctk.CTkLabel(
            cam_controls,
            text="Camera:",
            font=("Arial", 12, "bold"),
            text_color=GRAY
        ).pack(side="left", padx=(0, 8))

        def switch_scanner_camera(choice):
            try:
                new_idx = int(str(choice).split()[-1])
            except ValueError:
                new_idx = 0

            if new_idx == self.selected_camera_index:
                return

            self.selected_camera_index = new_idx
            if self.scanner_feed is not None:
                self.scanner_feed.release()

            self.scanner_feed = cv2.VideoCapture(
                self.selected_camera_index,
                cv2.CAP_DSHOW
            )
            if self.scanner_feed.isOpened():
                self.scanner_feed.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.scanner_feed.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.scanner_status_label.configure(
                    text=f"Switched to Camera {new_idx}.",
                    text_color=MINT
                )
            else:
                self.scanner_status_label.configure(
                    text=f"Could not open Camera {new_idx}.",
                    text_color=RED
                )

        scanner_cam_menu = ctk.CTkOptionMenu(
            cam_controls,
            values=camera_options,
            command=switch_scanner_camera,
            width=140,
            height=32,
            corner_radius=8,
            fg_color=CARD_LIGHT,
            button_color=GREEN,
            button_hover_color=GREEN_HOVER,
            dropdown_fg_color=CARD,
            dropdown_hover_color=CARD_LIGHT,
            text_color=WHITE,
            font=("Arial", 12, "bold")
        )
        scanner_cam_menu.set(f"Camera {self.selected_camera_index}")
        scanner_cam_menu.pack(side="left")

        preview_card = self.card(self.scanner_window)
        preview_card.pack(padx=25, pady=(0, 8))

        self.scanner_preview_label = ctk.CTkLabel(
            preview_card,
            text="Starting camera...",
            width=560,
            height=360,
            fg_color="#060907",
            corner_radius=12,
            text_color=GRAY
        )
        self.scanner_preview_label.pack(padx=12, pady=12)

        unit_row = ctk.CTkFrame(
            self.scanner_window,
            fg_color="transparent"
        )
        unit_row.pack(pady=(2, 6))

        ctk.CTkLabel(
            unit_row,
            text="Default unit for number-only labels:",
            font=("Arial", 12),
            text_color=GRAY
        ).pack(side="left", padx=(0, 8))

        self.scanner_unit_selector = ctk.CTkSegmentedButton(
            unit_row,
            values=["lb", "kg"],
            width=90,
            height=32,
            fg_color=CARD_LIGHT,
            selected_color=GREEN,
            selected_hover_color=GREEN_HOVER,
            unselected_color=CARD_LIGHT,
            unselected_hover_color="#29342F",
            text_color=WHITE
        )
        self.scanner_unit_selector.set(current_unit)
        self.scanner_unit_selector.pack(side="left")

        self.scanner_status_label = ctk.CTkLabel(
            self.scanner_window,
            text="Ready — align the weight number and click SCAN NOW.",
            font=("Arial", 13, "bold"),
            text_color=MINT
        )
        self.scanner_status_label.pack(pady=(2, 8))

        button_row = ctk.CTkFrame(
            self.scanner_window,
            fg_color="transparent"
        )
        button_row.pack(pady=(0, 14))

        self.button(
            button_row,
            "SCAN NOW",
            self.capture_and_scan_weight,
            width=210,
            color=GREEN
        ).pack(side="left", padx=8)

        cancel_btn = ctk.CTkButton(
            button_row,
            text="CANCEL",
            command=self.close_scanner,
            width=160,
            height=48,
            corner_radius=12,
            fg_color=CARD_LIGHT,
            hover_color="#4A2528",
            text_color=RED,
            font=("Arial", 14, "bold")
        )
        cancel_btn.pack(side="left", padx=8)

        self.update_scanner_feed()

    def update_scanner_feed(self):
        if (
            not self.scanner_active
            or self.scanner_feed is None
            or not self.scanner_feed.isOpened()
        ):
            return

        if (
            self.scanner_window is None
            or not self.scanner_window.winfo_exists()
        ):
            self.close_scanner()
            return

        success, frame = self.scanner_feed.read()
        if not success:
            self.close_scanner()
            return

        self.latest_scan_frame = frame.copy()

        display_frame = frame.copy()
        height, width, _ = display_frame.shape
        box_w, box_h = int(width * 0.55), int(height * 0.45)
        x1 = (width - box_w) // 2
        y1 = (height - box_h) // 2
        x2 = x1 + box_w
        y2 = y1 + box_h

        cv2.rectangle(
            display_frame,
            (x1, y1),
            (x2, y2),
            (118, 200, 147),
            2
        )

        rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb_frame)
        photo = ctk.CTkImage(
            light_image=image,
            dark_image=image,
            size=(560, 360)
        )

        self.scanner_preview_label.configure(image=photo, text="")
        self.scanner_preview_label.image = photo

        if self.scanner_active:
            self.scanner_window.after(15, self.update_scanner_feed)

    def capture_and_scan_weight(self):
        if self.latest_scan_frame is None:
            return

        self.scanner_status_label.configure(
            text="Scanning label... hold steady.",
            text_color=ORANGE
        )
        self.scanner_window.update_idletasks()

        default_unit = self.scanner_unit_selector.get()
        frame = self.latest_scan_frame
        height, width, _ = frame.shape
        box_w, box_h = int(width * 0.55), int(height * 0.45)
        x1 = (width - box_w) // 2
        y1 = (height - box_h) // 2

        roi = frame[y1:y1 + box_h, x1:x1 + box_w]

        # 1. Scan enhanced target box first
        detected_weight = self.read_weight_from_image(
            roi,
            default_unit
        )

        # 2. Fallback to full frame if the label was slightly outside the green box
        if detected_weight is None:
            detected_weight = self.read_weight_from_image(
                frame,
                default_unit
            )

        if detected_weight is not None:
            self.detected_weight = detected_weight

            # Sync the unit toggle back to the setup screen
            scanned_unit = detected_weight.split()[-1]
            if getattr(self, "weight_unit_selector", None) is not None:
                self.weight_unit_selector.set(scanned_unit)

            self.weight_label.configure(
                text=self.detected_weight,
                text_color=SUCCESS
            )
            self.setup_message.configure(
                text=f"Weight scanned: {self.detected_weight}.",
                text_color=SUCCESS
            )
            self.close_scanner(cancelled=False)
        else:
            self.scanner_status_label.configure(
                text="No valid weight found. Center the number in the box and try again.",
                text_color=RED
            )

    def close_scanner(self, cancelled=True):
        self.scanner_active = False

        if getattr(self, "scanner_feed", None) is not None:
            self.scanner_feed.release()
            self.scanner_feed = None

        if (
            getattr(self, "scanner_window", None) is not None
            and self.scanner_window.winfo_exists()
        ):
            self.scanner_window.grab_release()
            self.scanner_window.destroy()

        self.scanner_window = None

        if (
            cancelled
            and getattr(self, "detected_weight", None) is None
            and getattr(self, "setup_message", None) is not None
            and self.setup_message.winfo_exists()
        ):
            self.setup_message.configure(
                text="Weight scan cancelled.",
                text_color=GRAY
            )

    def apply_manual_weight(self):
        raw_value = self.manual_weight_entry.get().strip()
        unit = self.weight_unit_selector.get()

        try:
            weight_value = float(raw_value)
        except ValueError:
            self.setup_message.configure(
                text="Enter a valid numeric weight.",
                text_color=RED
            )
            return

        if weight_value <= 0 or weight_value > 1500:
            self.setup_message.configure(
                text="Weight must be between 0.1 and 1500.",
                text_color=RED
            )
            return

        formatted_value = (
            int(weight_value)
            if weight_value.is_integer()
            else round(weight_value, 2)
        )

        self.detected_weight = f"{formatted_value} {unit}"

        self.weight_label.configure(
            text=self.detected_weight,
            text_color=SUCCESS
        )

        self.setup_message.configure(
            text=f"Weight set to {self.detected_weight}.",
            text_color=SUCCESS
        )

    def calculate_angle(self, point1, point2, point3):
        x1, y1 = point1
        x2, y2 = point2
        x3, y3 = point3

        angle = math.degrees(
            math.atan2(y3 - y2, x3 - x2)
            - math.atan2(y1 - y2, x1 - x2)
        )

        angle = abs(angle)

        if angle > 180:
            angle = 360 - angle

        return angle

    def detect_available_cameras(self, max_indices=4, probe_hardware=False):
        if not probe_hardware:
            if getattr(self, "available_cameras", None) is not None:
                return list(self.available_cameras)
            return list(range(max_indices))

        available = []
        for idx in range(max_indices):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap is not None and cap.isOpened():
                available.append(idx)
            if cap is not None:
                cap.release()

        self.available_cameras = available if available else [0]
        return list(self.available_cameras)

    def on_camera_selected(self, choice):
        try:
            new_index = int(str(choice).split()[-1])
        except ValueError:
            new_index = 0

        if new_index == self.selected_camera_index:
            return

        self.selected_camera_index = new_index

        if self.pose_tracking_active:
            self.stop_pose_tracking(update_ui=False)
            self.start_pose_tracking()

    def toggle_mirror_camera(self):
        self.mirror_camera = not self.mirror_camera
        if (
            getattr(self, "mirror_toggle_btn", None) is not None
            and self.mirror_toggle_btn.winfo_exists()
        ):
            self.mirror_toggle_btn.configure(
                text=f"MIRROR: {'ON' if self.mirror_camera else 'OFF'}",
                fg_color="#183A2D" if self.mirror_camera else CARD_LIGHT,
                text_color=MINT if self.mirror_camera else GRAY
            )

    def toggle_audio_cues(self):
        self.audio_cues_enabled = not self.audio_cues_enabled
        if (
            getattr(self, "audio_toggle_btn", None) is not None
            and self.audio_toggle_btn.winfo_exists()
        ):
            self.audio_toggle_btn.configure(
                text=f"AUDIO: {'ON' if self.audio_cues_enabled else 'OFF'}",
                fg_color="#183A2D" if self.audio_cues_enabled else CARD_LIGHT,
                text_color=MINT if self.audio_cues_enabled else GRAY
            )
        if self.audio_cues_enabled:
            self.play_audio_cue("calibration")

    def play_audio_cue(self, cue_type):
        if not getattr(self, "audio_cues_enabled", True) or winsound is None:
            return

        # Pleasant musical note sequences: (frequency_hz, duration_sec, volume)
        sequences = {
            "calibration": [
                (523.25, 0.09, 0.22),  # C5
                (783.99, 0.14, 0.24)   # G5
            ],
            "correct": [
                (523.25, 0.08, 0.24),  # C5
                (659.25, 0.08, 0.25),  # E5
                (783.99, 0.16, 0.28)   # G5
            ],
            "intermediate": [
                (440.00, 0.10, 0.22),  # A4
                (587.33, 0.14, 0.22)   # D5
            ],
            "wrong": [
                (392.00, 0.11, 0.20),  # G4
                (329.63, 0.16, 0.20)   # E4 (soft low reminder)
            ],
            "complete": [
                (523.25, 0.08, 0.24),  # C5
                (659.25, 0.08, 0.25),  # E5
                (783.99, 0.08, 0.26),  # G5
                (1046.50, 0.22, 0.28)  # C6
            ]
        }

        notes = sequences.get(cue_type)
        if not notes:
            return

        def _render_and_play():
            try:
                sample_rate = 22050
                pcm_frames = bytearray()

                for freq, dur, amp in notes:
                    total_samples = int(sample_rate * dur)
                    fade_samples = max(1, int(sample_rate * 0.018))

                    for i in range(total_samples):
                        t = i / sample_rate
                        # Warm fundamental + subtle octave harmonic
                        wave_val = (
                            0.85 * math.sin(2.0 * math.pi * freq * t)
                            + 0.15 * math.sin(2.0 * math.pi * (freq * 2.0) * t)
                        )

                        # Smooth attack and release envelope (prevents clicks)
                        if i < fade_samples:
                            env = i / fade_samples
                        elif i > total_samples - fade_samples:
                            env = (total_samples - i) / fade_samples
                        else:
                            env = 1.0

                        sample = int(32767 * amp * env * wave_val)
                        pcm_frames.extend(struct.pack("<h", sample))

                wav_buffer = io.BytesIO()
                with wave.open(wav_buffer, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sample_rate)
                    wf.writeframes(bytes(pcm_frames))

                winsound.PlaySound(
                    wav_buffer.getvalue(),
                    winsound.SND_MEMORY
                )
            except Exception:
                pass

        threading.Thread(
            target=_render_and_play,
            daemon=True
        ).start()

    def evaluate_live_form_cue(
        self,
        exercise,
        points,
        left_angle,
        right_angle
    ):
        angle_diff = abs(left_angle - right_angle)

        if exercise == "Bicep Curl":
            # Check upper-arm / elbow drift relative to shoulder-hip vertical line
            shoulder_span = max(
                1.0,
                math.hypot(
                    float(points[5][0] - points[6][0]),
                    float(points[5][1] - points[6][1])
                )
            )
            left_elbow_drift = abs(float(points[7][0] - points[5][0])) / shoulder_span
            right_elbow_drift = abs(float(points[8][0] - points[6][0])) / shoulder_span

            if left_elbow_drift > 0.42 or right_elbow_drift > 0.42:
                return (
                    "Keep elbows tucked close to your sides — avoid swinging.",
                    ORANGE
                )
            if angle_diff > 24:
                return (
                    f"Even out both arms (L: {int(left_angle)}° vs R: {int(right_angle)}°).",
                    ORANGE
                )
            if self.pose_state == "up":
                return (
                    f"Curling up — squeeze at top (≤30°) • L: {int(left_angle)}° | R: {int(right_angle)}°",
                    MINT
                )
            return (
                f"Good posture • L: {int(left_angle)}° | R: {int(right_angle)}°",
                MINT
            )

        elif exercise == "Shoulder Press":
            if angle_diff > 24:
                return (
                    f"Press both dumbbells evenly (L: {int(left_angle)}° vs R: {int(right_angle)}°).",
                    ORANGE
                )
            if self.pose_state == "up":
                return (
                    f"Pressing overhead — extend to ≥160° • L: {int(left_angle)}° | R: {int(right_angle)}°",
                    MINT
                )
            return (
                f"Set at shoulder level • L: {int(left_angle)}° | R: {int(right_angle)}°",
                MINT
            )

        elif exercise == "Lateral Raise":
            if angle_diff > 22:
                return (
                    f"Raise both arms evenly (L: {int(left_angle)}° vs R: {int(right_angle)}°).",
                    ORANGE
                )
            if self.pose_state == "up":
                return (
                    f"Raising — reach parallel (≥75°) • L: {int(left_angle)}° | R: {int(right_angle)}°",
                    MINT
                )
            return (
                f"Controlled stance • L: {int(left_angle)}° | R: {int(right_angle)}°",
                MINT
            )

        return (
            f"Arms tracked • L: {int(left_angle)}° | R: {int(right_angle)}°",
            MINT
        )


    def toggle_pose_tracking(self):
        if self.pose_tracking_active:
            self.stop_pose_tracking(update_ui=True)
        else:
            self.start_pose_tracking()

    def evaluate_framing_calibration(self, result, exercise):
        if result is None or result.keypoints is None:
            return False, "No person detected — step into camera view."

        keypoints_xy = result.keypoints.xy
        if keypoints_xy.shape[0] == 0:
            return False, "No person detected — step into camera view."

        points = keypoints_xy[0].cpu().numpy()

        # Check confidence scores when provided by YOLOv8-pose
        confs = None
        if getattr(result.keypoints, "conf", None) is not None:
            if result.keypoints.conf.shape[0] > 0:
                confs = result.keypoints.conf[0].cpu().numpy()

        if exercise == "Lateral Raise":
            req_indices = [5, 6, 9, 10, 11, 12]
            joint_desc = "hips, shoulders & wrists"
        else:
            req_indices = [5, 6, 7, 8, 9, 10]
            joint_desc = "shoulders, elbows & wrists"

        for idx in req_indices:
            x_val, y_val = points[idx]
            if x_val <= 0 or y_val <= 0:
                return (
                    False,
                    f"Framing check: keep {joint_desc} fully in frame."
                )
            if confs is not None and confs[idx] < 0.50:
                return (
                    False,
                    f"Low keypoint confidence — improve lighting or step back ({joint_desc})."
                )

        # Verify user isn't standing too close or too far based on shoulder width
        shoulder_span = math.hypot(
            float(points[5][0] - points[6][0]),
            float(points[5][1] - points[6][1])
        )
        if shoulder_span < 45:
            return (
                False,
                "Too far from camera — step closer so joints track accurately."
            )
        if shoulder_span > 460:
            return (
                False,
                "Too close to camera — step back so full arm range fits in frame."
            )

        return True, "Framing locked — hold steady..."

    def start_pose_tracking(self):
        if self.workout["exercise"] not in (
            "Bicep Curl",
            "Shoulder Press",
            "Lateral Raise"
        ):
            self.form_status.configure(
                text="POSE TRACKING NOT CONFIGURED",
                fg_color="#4C3D22",
                text_color=ORANGE
            )
            return

        if getattr(self, "track_toggle_btn", None) is not None:
            self.track_toggle_btn.configure(
                text="STARTING CAMERA...",
                state="disabled"
            )
            self.update_idletasks()

        try:
            if self.pose_model is None:
                self.pose_model = YOLO("yolov8n-pose.pt")

            self.camera_feed = cv2.VideoCapture(
                self.selected_camera_index,
                cv2.CAP_DSHOW
            )

            if not self.camera_feed.isOpened():
                self.stop_pose_tracking(update_ui=False)

                self.form_status.configure(
                    text="CAMERA NOT AVAILABLE",
                    fg_color="#4B252A",
                    text_color=RED
                )
                if getattr(self, "track_toggle_btn", None) is not None:
                    self.track_toggle_btn.configure(
                        text="START POSE TRACKING",
                        state="normal",
                        fg_color=GREEN,
                        hover_color=GREEN_HOVER,
                        text_color=WHITE
                    )
                return

            self.camera_feed.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera_feed.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            if self.available_cameras is None:
                self.available_cameras = [self.selected_camera_index]
            elif self.selected_camera_index not in self.available_cameras:
                self.available_cameras.append(self.selected_camera_index)

            self.pose_state = "down"
            self.lowest_left_angle = 180
            self.lowest_right_angle = 180
            self.tracking_start_time = 0
            self.pose_tracking_active = True

            # Require calibration before Set 1; skip recalibration between sets
            is_first_set = (
                self.workout.get("current_set", 1) == 1
                and self.workout.get("current_rep", 0) == 0
            )
            if is_first_set:
                self.calibration_passed = False
                self.calibration_hold_start = None
                initial_badge = "CALIBRATING FRAMING"
                initial_hint = (
                    "Step back so hips, shoulders & wrists are visible."
                    if self.workout["exercise"] == "Lateral Raise"
                    else "Step back so shoulders, elbows & wrists are visible."
                )
            else:
                self.calibration_passed = True
                self.calibration_hold_start = None
                self.tracking_start_time = time.time()
                initial_badge = "GET READY (5s)"
                initial_hint = "Get into starting position for your next set."

            if getattr(self, "track_toggle_btn", None) is not None:
                self.track_toggle_btn.configure(
                    text="STOP POSE TRACKING",
                    state="normal",
                    fg_color="#4A2528",
                    hover_color="#633034",
                    text_color=RED
                )

            if getattr(self, "camera_badge", None) is not None:
                self.camera_badge.configure(
                    text="● LIVE",
                    text_color=SUCCESS
                )

            self.form_status.configure(
                text=initial_badge,
                fg_color="#4C3D22",
                text_color=ORANGE
            )

            if getattr(self, "pose_feedback_label", None) is not None:
                self.pose_feedback_label.configure(
                    text=initial_hint,
                    text_color=MINT
                )

            self.update_pose_tracking()

        except Exception as error:
            print("Pose tracking error:", error)
            self.stop_pose_tracking(update_ui=False)

            if getattr(self, "camera_badge", None) is not None:
                self.camera_badge.configure(
                    text="● INACTIVE",
                    text_color=GRAY
                )

            self.form_status.configure(
                text="COULD NOT START TRACKING",
                fg_color="#4B252A",
                text_color=RED
            )
            if getattr(self, "track_toggle_btn", None) is not None:
                self.track_toggle_btn.configure(
                    text="START POSE TRACKING",
                    state="normal",
                    fg_color=GREEN,
                    hover_color=GREEN_HOVER,
                    text_color=WHITE
                )

    def stop_pose_tracking(self, update_ui=False):
        self.pose_tracking_active = False

        if self.camera_feed is not None:
            self.camera_feed.release()
            self.camera_feed = None

        if not update_ui:
            return

        if (
            getattr(self, "track_toggle_btn", None) is not None
            and self.track_toggle_btn.winfo_exists()
        ):
            self.track_toggle_btn.configure(
                text="START POSE TRACKING",
                state="normal",
                fg_color=GREEN,
                hover_color=GREEN_HOVER,
                text_color=WHITE
            )

        if (
            getattr(self, "camera_badge", None) is not None
            and self.camera_badge.winfo_exists()
        ):
            self.camera_badge.configure(
                text="● INACTIVE",
                text_color=GRAY
            )

        if (
            getattr(self, "form_status", None) is not None
            and self.form_status.winfo_exists()
        ):
            self.form_status.configure(
                text="TRACKING PAUSED",
                fg_color=CARD_LIGHT,
                text_color=GRAY
            )

        if (
            getattr(self, "pose_feedback_label", None) is not None
            and self.pose_feedback_label.winfo_exists()
        ):
            self.pose_feedback_label.configure(
                text="Tracking paused. Click START POSE TRACKING to resume.",
                text_color=GRAY
            )

        if (
            getattr(self, "camera_label", None) is not None
            and self.camera_label.winfo_exists()
        ):
            blank_img = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
            blank_photo = ctk.CTkImage(
                light_image=blank_img,
                dark_image=blank_img,
                size=(1, 1)
            )
            self.camera_label.configure(
                image=blank_photo,
                text="Camera Paused\n\nClick START POSE TRACKING to resume.",
                compound="center"
            )
            self.camera_label.image = blank_photo

    def update_pose_tracking(self):
        if not self.pose_tracking_active:
            return

        if self.camera_feed is None or not self.camera_feed.isOpened():
            self.stop_pose_tracking(update_ui=True)
            return

        success, frame = self.camera_feed.read()

        if not success:
            self.stop_pose_tracking(update_ui=True)
            return

        if self.mirror_camera:
            frame = cv2.flip(frame, 1)

        # Run YOLO pose detection
        results = self.pose_model(frame, verbose=False)
        result = results[0] if results else None
        exercise = self.workout.get("exercise", "")

        # Phase 1: Pre-set keypoint & framing calibration check
        if not self.calibration_passed:
            is_framed, cal_msg = self.evaluate_framing_calibration(
                result,
                exercise
            )

            if result is not None:
                frame = result.plot()

            if is_framed:
                if self.calibration_hold_start is None:
                    self.calibration_hold_start = time.time()

                held_sec = time.time() - self.calibration_hold_start
                pct = min(
                    100,
                    int((held_sec / self.calibration_required_sec) * 100)
                )

                self.form_status.configure(
                    text=f"CALIBRATING ({pct}%)",
                    fg_color="#183A2D",
                    text_color=SUCCESS
                )
                if getattr(self, "pose_feedback_label", None) is not None:
                    self.pose_feedback_label.configure(
                        text=f"Framing locked — hold steady ({pct}%)...",
                        text_color=SUCCESS
                    )

                if held_sec >= self.calibration_required_sec:
                    self.calibration_passed = True
                    self.tracking_start_time = time.time()
                    self.play_audio_cue("calibration")
                    self.form_status.configure(
                        text="GET READY (5s)",
                        fg_color="#4C3D22",
                        text_color=ORANGE
                    )
                    if getattr(self, "pose_feedback_label", None) is not None:
                        self.pose_feedback_label.configure(
                            text="Calibration complete! Get into starting position.",
                            text_color=MINT
                        )
            else:
                self.calibration_hold_start = None
                self.form_status.configure(
                    text="CALIBRATING FRAMING",
                    fg_color="#4C3D22",
                    text_color=ORANGE
                )
                if getattr(self, "pose_feedback_label", None) is not None:
                    self.pose_feedback_label.configure(
                        text=cal_msg,
                        text_color=ORANGE
                    )

        # Phase 2: Active rep angle tracking
        else:
            body_visible = False

            if result is not None and result.keypoints is not None:
                keypoints = result.keypoints.xy

                if keypoints.shape[0] > 0:
                    points = keypoints[0].cpu().numpy()

                    # COCO keypoint indexes
                    left_shoulder = points[5]
                    left_elbow = points[7]
                    left_wrist = points[9]
                    left_hip = points[11]

                    right_shoulder = points[6]
                    right_elbow = points[8]
                    right_wrist = points[10]
                    right_hip = points[12]

                    if exercise == "Lateral Raise":
                        required = points[[5, 6, 9, 10, 11, 12]]
                    else:
                        required = points[[5, 6, 7, 8, 9, 10]]

                    if (required > 0).all():
                        body_visible = True

                        if exercise == "Lateral Raise":
                            left_angle = self.calculate_angle(
                                left_hip, left_shoulder, left_wrist
                            )
                            right_angle = self.calculate_angle(
                                right_hip, right_shoulder, right_wrist
                            )
                        else:
                            left_angle = self.calculate_angle(
                                left_shoulder, left_elbow, left_wrist
                            )
                            right_angle = self.calculate_angle(
                                right_shoulder, right_elbow, right_wrist
                            )

                        cue_text, cue_color = self.evaluate_live_form_cue(
                            exercise,
                            points,
                            left_angle,
                            right_angle
                        )
                        if getattr(self, "pose_feedback_label", None) is not None:
                            self.pose_feedback_label.configure(
                                text=cue_text,
                                text_color=cue_color
                            )

                        try:
                            self.count_pose_rep(left_angle, right_angle)
                        except Exception as rep_error:
                            print("Rep tracking error:", rep_error)
                        if not self.pose_tracking_active:
                            return

                frame = result.plot()

            if (
                not body_visible
                and getattr(self, "pose_feedback_label", None) is not None
            ):
                missing_msg = (
                    "Hips or wrists out of frame — step back so waist-to-head shows."
                    if exercise == "Lateral Raise"
                    else "Arms out of frame — step back so elbows & wrists show."
                )
                self.pose_feedback_label.configure(
                    text=missing_msg,
                    text_color=ORANGE
                )

        # Show the camera inside the existing GUI
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame)

        photo = ctk.CTkImage(
            light_image=image,
            dark_image=image,
            size=image.size
        )

        if (
            self.camera_label is None
            or not self.camera_label.winfo_exists()
        ):
            return

        self.camera_label.configure(image=photo, text="")
        self.camera_label.image = photo

        # Schedule the next frame without creating another loop
        if self.pose_tracking_active:
            self.after(10, self.update_pose_tracking)

    def count_pose_rep(self, left_angle, right_angle):
        # Five-second preparation period with live countdown
        elapsed = time.time() - self.tracking_start_time
        if elapsed < 5:
            remaining = math.ceil(5 - elapsed)
            self.form_status.configure(
                text=f"GET READY ({remaining}s)",
                fg_color="#4C3D22",
                text_color=ORANGE
            )
            return

        if self.form_status.cget("text").startswith("GET READY"):
            self.form_status.configure(
                text="TRACKING ACTIVE",
                fg_color="#183A2D",
                text_color=MINT
            )

        if self.workout["exercise"] == "Bicep Curl":

            if self.pose_state == "down":
                if left_angle < 140 and right_angle < 140:
                    self.pose_state = "up"
                    self.lowest_left_angle = left_angle
                    self.lowest_right_angle = right_angle

            elif self.pose_state == "up":
                self.lowest_left_angle = min(
                    self.lowest_left_angle, left_angle
                )
                self.lowest_right_angle = min(
                    self.lowest_right_angle, right_angle
                )

                if left_angle > 150 and right_angle > 150:
                    if (
                        self.lowest_left_angle <= 30
                        and self.lowest_right_angle <= 30
                    ):
                        status = "correct"

                    elif (
                        self.lowest_left_angle <= 50
                        and self.lowest_right_angle <= 50
                    ):
                        status = "intermediate"

                    else:
                        status = "wrong"

                    self.pose_state = "down"

                    self.lowest_left_angle = 180
                    self.lowest_right_angle = 180

                    self.rep_completed(status)

        elif self.workout["exercise"] == "Shoulder Press":
            if self.pose_state == "down":

                if left_angle > 150 and right_angle > 150:
                    self.pose_state = "up"
                    self.lowest_left_angle = left_angle
                    self.lowest_right_angle = right_angle

            elif self.pose_state == "up":
                self.lowest_left_angle = max(
                    self.lowest_left_angle, left_angle
                )
                self.lowest_right_angle = max(
                    self.lowest_right_angle, right_angle
                )

                if left_angle < 125 and right_angle < 125:
                    if (
                        self.lowest_left_angle >= 160
                        and self.lowest_right_angle >= 160
                    ):
                        status = "correct"

                    elif (
                        self.lowest_left_angle >= 145
                        and self.lowest_right_angle >= 145
                    ):
                        status = "intermediate"

                    else:
                        status = "wrong"

                    self.pose_state = "down"

                    self.lowest_left_angle = 0
                    self.lowest_right_angle = 0

                    self.rep_completed(status)

        elif self.workout["exercise"] == "Lateral Raise":
            if self.pose_state == "down":
                if left_angle > 35 and right_angle > 35:
                    self.pose_state = "up"
                    self.lowest_left_angle = left_angle
                    self.lowest_right_angle = right_angle

            elif self.pose_state == "up":
                self.lowest_left_angle = max(
                    self.lowest_left_angle, left_angle
                )
                self.lowest_right_angle = max(
                    self.lowest_right_angle, right_angle
                )

                if left_angle < 25 and right_angle < 25:
                    if (
                        self.lowest_left_angle >= 75
                        and self.lowest_right_angle >= 75
                    ):
                        status = "correct"

                    elif (
                        self.lowest_left_angle >= 55
                        and self.lowest_right_angle >= 55
                    ):
                        status = "intermediate"

                    else:
                        status = "wrong"

                    self.pose_state = "down"

                    self.lowest_left_angle = 0
                    self.lowest_right_angle = 0

                    self.rep_completed(status)

    def load_exercise_history(self):
        self.exercise_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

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

            normalized = [
                self.normalize_workout_record(item)
                for item in raw_history
            ]
            if normalized != raw_history:
                with open(self.exercise_file, "w", encoding="utf-8") as file:
                    json.dump(
                        {"workout_history": normalized},
                        file,
                        indent=4
                    )
            return normalized

        except (json.JSONDecodeError, OSError, ValueError):
            with open(self.exercise_file, "w", encoding="utf-8") as file:
                json.dump({"workout_history": []}, file, indent=4)
            return []
        
    def save_exercise_history(self):
        self.exercise_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(self.exercise_file, "w", encoding="utf-8") as file:
            json.dump(
                {"workout_history": self.history},
                file,
                indent=4
            )


    def save_current_rep(self, status=None):
        if status is not None:
            if status == "correct":
                feedback_label = "Correct"
            elif status == "intermediate":
                feedback_label = "Intermediate"
            else:
                feedback_label = "Incorrect"

            self.workout.setdefault("rep_feedback", []).append({
                "set_number": self.workout.get("current_set", 1),
                "rep_number": self.workout.get("current_rep", 1),
                "form_feedback": feedback_label
            })

        # Find or create the record for this active workout using a stable session_id
        if not self.workout.get("session_id"):
            session_id = secrets.token_hex(8)
            record = {
                "session_id": session_id,
                "username": self.current_user,
                "date": datetime.now().strftime("%m/%d/%Y"),
                "exercise": self.workout["exercise"],
                "weight": self.workout["weight"],
                "reps": self.workout["reps"],
                "sets": self.workout["sets"],
                "rest": self.workout["rest"],
                "correct": 0,
                "intermediate": 0,
                "wrong": 0,
                "completed": False,
                "rep_feedback": []
            }

            self.history.append(record)
            self.workout["session_id"] = session_id

        record = next(
            (
                item for item in self.history
                if item.get("session_id") == self.workout.get("session_id")
            ),
            None
        )

        if record is None:
            return

        record["rep_feedback"] = list(
            self.workout.get("rep_feedback", [])
        )
        record["correct"] = self.workout["correct"]
        record["intermediate"] = self.workout["intermediate"]
        record["wrong"] = self.workout["wrong"]

        self.save_exercise_history()

    def show_workout_completed(self, back_command=None):
        self.clear_screen()

        self.top_bar(
            "Workout Analytics",
            back_command if back_command is not None else self.show_dashboard
        )

        exercise = self.workout.get("exercise", "Workout")
        weight_str = self.workout.get("weight", "0 lb")
        target_sets = max(1, int(self.workout.get("sets", 1)))
        target_reps_per_set = max(1, int(self.workout.get("reps", 1)))
        planned_reps = target_sets * target_reps_per_set

        correct = self.workout.get("correct", 0)
        intermediate = self.workout.get("intermediate", 0)
        wrong = self.workout.get("wrong", 0)
        total_done = correct + intermediate + wrong

        sets_skipped = self.workout.get("sets_skipped", 0)
        ended_early = self.workout.get("ended_early", False)
        duration_sec = max(1, int(self.workout.get("duration_seconds", 1)))
        rep_feedback = self.workout.get("rep_feedback", [])

        # Parse numeric weight and unit for total volume calculation
        weight_parts = str(weight_str).split()
        try:
            unit_weight = float(weight_parts[0])
        except (ValueError, IndexError):
            unit_weight = 0.0
        unit_label = weight_parts[1] if len(weight_parts) > 1 else "lb"

        total_volume = unit_weight * total_done
        formatted_volume = (
            int(total_volume)
            if total_volume.is_integer()
            else round(total_volume, 2)
        )

        # Completion & weighted form accuracy metrics
        completion_pct = min(
            100,
            round((total_done / planned_reps) * 100)
        )
        if total_done > 0:
            form_score = round(
                ((correct + 0.5 * intermediate) / total_done) * 100
            )
            form_score_text = f"{form_score}%"
            avg_sec_per_rep = round(duration_sec / total_done, 1)
            pace_text = f"{avg_sec_per_rep}s / rep"
        else:
            form_score = 0
            form_score_text = "N/A"
            pace_text = "No reps logged"

        mins, secs = divmod(duration_sec, 60)
        duration_text = f"{mins}m {secs:02d}s" if mins > 0 else f"{secs}s"

        # Group rep feedback by set number
        reps_by_set = {s: [] for s in range(1, target_sets + 1)}
        for entry in rep_feedback:
            s_num = entry.get("set_number", 1)
            reps_by_set.setdefault(s_num, []).append(entry)

        completed_sets_count = sum(
            1 for s_num in range(1, target_sets + 1)
            if len(reps_by_set.get(s_num, [])) >= target_reps_per_set
        )

        # Accurate status classification
        if ended_early:
            badge_text = "ENDED EARLY"
            badge_bg = "#4B252A"
            badge_color = RED
            headline_text = "WORKOUT ENDED EARLY"
            subtitle_text = (
                f"Session stopped early after completing {total_done} of "
                f"{planned_reps} planned reps ({completion_pct}%)."
            )
        elif sets_skipped > 0 or total_done < planned_reps:
            badge_text = (
                f"{sets_skipped} SET{'S' if sets_skipped != 1 else ''} SKIPPED"
                if sets_skipped > 0
                else "PARTIAL SESSION"
            )
            badge_bg = "#4C3D22"
            badge_color = ORANGE
            headline_text = "WORKOUT SUMMARY"
            subtitle_text = (
                f"Finished {completed_sets_count} of {target_sets} full sets "
                f"({total_done}/{planned_reps} reps, {completion_pct}% completion)."
            )
        else:
            badge_text = "FULL WORKOUT COMPLETED"
            badge_bg = "#183A2D"
            badge_color = SUCCESS
            headline_text = "WORKOUT COMPLETE"
            subtitle_text = (
                f"Great job! All {target_sets} sets and {planned_reps} reps "
                f"were completed."
            )

        scroll = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent"
        )
        scroll.pack(
            fill="both",
            expand=True,
            padx=45,
            pady=(5, 25)
        )

        # -------------------------------------------------
        # 1. HEADER & STATUS BANNER
        # -------------------------------------------------
        header_card = self.card(scroll)
        header_card.pack(fill="x", pady=(0, 14))

        header_top = ctk.CTkFrame(header_card, fg_color="transparent")
        header_top.pack(fill="x", padx=25, pady=(20, 6))

        ctk.CTkLabel(
            header_top,
            text=headline_text,
            font=("Arial", 26, "bold"),
            text_color=WHITE
        ).pack(side="left")

        ctk.CTkLabel(
            header_top,
            text=f"  {badge_text}  ",
            height=30,
            corner_radius=8,
            fg_color=badge_bg,
            text_color=badge_color,
            font=("Arial", 11, "bold")
        ).pack(side="right")

        ctk.CTkLabel(
            header_card,
            text=(
                f"{exercise.upper()}  •  {weight_str}  •  "
                f"Target: {target_sets} sets × {target_reps_per_set} reps"
            ),
            font=("Arial", 13, "bold"),
            text_color=MINT
        ).pack(anchor="w", padx=25, pady=(0, 4))

        ctk.CTkLabel(
            header_card,
            text=subtitle_text,
            font=("Arial", 14),
            text_color=GRAY
        ).pack(anchor="w", padx=25, pady=(0, 20))

        # -------------------------------------------------
        # 2. TOP KPI METRIC CARDS (4-COLUMN ROW)
        # -------------------------------------------------
        kpi_row = ctk.CTkFrame(scroll, fg_color="transparent")
        kpi_row.pack(fill="x", pady=(0, 14))

        score_color = (
            SUCCESS if form_score >= 80
            else (ORANGE if form_score >= 50 else RED)
        ) if total_done > 0 else GRAY

        comp_color = (
            SUCCESS if completion_pct == 100
            else (ORANGE if completion_pct >= 50 else RED)
        )

        kpis = [
            (
                "FORM SCORE",
                form_score_text,
                "Weighted accuracy",
                score_color
            ),
            (
                "COMPLETION",
                f"{completion_pct}%",
                f"{total_done} / {planned_reps} reps",
                comp_color
            ),
            (
                "TOTAL VOLUME",
                f"{formatted_volume} {unit_label}",
                f"@ {weight_str} per rep",
                MINT
            ),
            (
                "ACTIVE DURATION",
                duration_text,
                pace_text,
                WHITE
            )
        ]

        for idx, (title_txt, main_val, sub_txt, val_color) in enumerate(kpis):
            kpi_card = self.card(kpi_row)
            kpi_card.pack(
                side="left",
                fill="both",
                expand=True,
                padx=(0 if idx == 0 else 6, 0 if idx == len(kpis) - 1 else 6)
            )

            ctk.CTkLabel(
                kpi_card,
                text=title_txt,
                font=("Arial", 11, "bold"),
                text_color=GRAY
            ).pack(anchor="w", padx=18, pady=(16, 4))

            ctk.CTkLabel(
                kpi_card,
                text=main_val,
                font=("Arial", 26, "bold"),
                text_color=val_color
            ).pack(anchor="w", padx=18)

            ctk.CTkLabel(
                kpi_card,
                text=sub_txt,
                font=("Arial", 12),
                text_color=GRAY
            ).pack(anchor="w", padx=18, pady=(2, 16))

        # -------------------------------------------------
        # 3. FORM QUALITY BREAKDOWN
        # -------------------------------------------------
        breakdown_card = self.card(scroll)
        breakdown_card.pack(fill="x", pady=(0, 14))

        ctk.CTkLabel(
            breakdown_card,
            text="REP QUALITY BREAKDOWN",
            font=("Arial", 14, "bold"),
            text_color=WHITE
        ).pack(anchor="w", padx=25, pady=(18, 10))

        quality_row = ctk.CTkFrame(breakdown_card, fg_color="transparent")
        quality_row.pack(fill="x", padx=25, pady=(0, 18))

        quality_items = [
            ("CORRECT (100%)", correct, SUCCESS, "#183A2D"),
            ("INTERMEDIATE (50%)", intermediate, ORANGE, "#3D311C"),
            ("WRONG (0%)", wrong, RED, "#3D1F23")
        ]

        for idx, (q_label, q_count, q_color, q_bg) in enumerate(quality_items):
            q_pct = (
                round((q_count / total_done) * 100)
                if total_done > 0
                else 0
            )
            q_box = ctk.CTkFrame(
                quality_row,
                fg_color=q_bg,
                corner_radius=12,
                border_width=1,
                border_color=BORDER
            )
            q_box.pack(
                side="left",
                fill="x",
                expand=True,
                padx=(0 if idx == 0 else 6, 0 if idx == 2 else 6)
            )

            ctk.CTkLabel(
                q_box,
                text=f"{q_count}  ({q_pct}%)",
                font=("Arial", 20, "bold"),
                text_color=q_color
            ).pack(anchor="w", padx=18, pady=(12, 2))

            ctk.CTkLabel(
                q_box,
                text=q_label,
                font=("Arial", 11, "bold"),
                text_color=WHITE
            ).pack(anchor="w", padx=18, pady=(0, 12))

        # -------------------------------------------------
        # 4. SET-BY-SET & REP-BY-REP BREAKDOWN
        # -------------------------------------------------
        sets_card = self.card(scroll)
        sets_card.pack(fill="x", pady=(0, 14))

        ctk.CTkLabel(
            sets_card,
            text="SET-BY-SET PERFORMANCE",
            font=("Arial", 14, "bold"),
            text_color=WHITE
        ).pack(anchor="w", padx=25, pady=(18, 10))

        for s_num in range(1, target_sets + 1):
            s_reps = reps_by_set.get(s_num, [])
            s_done = len(s_reps)
            s_corr = sum(
                1 for r in s_reps if r.get("form_feedback") == "Correct"
            )
            s_inter = sum(
                1 for r in s_reps if r.get("form_feedback") == "Intermediate"
            )
            s_wrong = sum(
                1 for r in s_reps if r.get("form_feedback") == "Incorrect"
            )

            if s_done >= target_reps_per_set:
                s_status = "COMPLETED"
                s_status_color = SUCCESS
            elif s_done > 0:
                s_status = (
                    "ENDED EARLY" if ended_early else "SKIPPED PARTIAL"
                )
                s_status_color = ORANGE
            else:
                s_status = (
                    "NOT REACHED" if ended_early else "SKIPPED"
                )
                s_status_color = RED

            s_score_txt = (
                f"{round(((s_corr + 0.5 * s_inter) / s_done) * 100)}%"
                if s_done > 0
                else "--"
            )

            row_frame = ctk.CTkFrame(
                sets_card,
                fg_color=CARD_LIGHT,
                corner_radius=10
            )
            row_frame.pack(fill="x", padx=25, pady=5)

            top_line = ctk.CTkFrame(row_frame, fg_color="transparent")
            top_line.pack(fill="x", padx=16, pady=(10, 4))

            ctk.CTkLabel(
                top_line,
                text=(
                    f"Set {s_num}  •  "
                    f"{s_done} / {target_reps_per_set} reps  •  "
                    f"Form Score: {s_score_txt}"
                ),
                font=("Arial", 13, "bold"),
                text_color=WHITE
            ).pack(side="left")

            ctk.CTkLabel(
                top_line,
                text=s_status,
                font=("Arial", 11, "bold"),
                text_color=s_status_color
            ).pack(side="right")

            if s_done > 0:
                rep_tokens = [
                    f"Rep {r.get('rep_number')}: {r.get('form_feedback')}"
                    for r in s_reps
                ]
                detail_str = (
                    f"Correct: {s_corr} | Mid: {s_inter} | Wrong: {s_wrong}   —   "
                    + ", ".join(rep_tokens)
                )
            else:
                detail_str = "No repetitions recorded in this set."

            ctk.CTkLabel(
                row_frame,
                text=detail_str,
                font=("Arial", 12),
                text_color=GRAY,
                wraplength=920,
                justify="left"
            ).pack(anchor="w", padx=16, pady=(0, 10))

        ctk.CTkFrame(sets_card, height=12, fg_color="transparent").pack()

        # -------------------------------------------------
        # 5. COACHING TAKEAWAY
        # -------------------------------------------------
        insight_card = self.card(scroll)
        insight_card.pack(fill="x", pady=(0, 18))

        if total_done == 0:
            coaching_tip = (
                "No reps were tracked during this session. Make sure to click "
                "START POSE TRACKING and keep your shoulders, elbows, and wrists "
                "inside the camera frame before starting your first rep."
            )
        elif ended_early or sets_skipped > 0:
            coaching_tip = (
                f"You completed {completion_pct}% of your planned volume with a "
                f"{form_score}% form score. If fatigue cut the session short, "
                f"try reducing your target sets or lowering the weight slightly "
                f"next time to finish every set with clean form."
            )
        elif wrong > correct:
            if exercise == "Bicep Curl":
                coaching_tip = (
                    "Several reps did not reach full range of motion. Lower the "
                    "dumbbells until your arms are nearly straight (>150°) and curl "
                    "all the way up (≤30°) without swinging your elbows."
                )
            elif exercise == "Lateral Raise":
                coaching_tip = (
                    "Several reps stopped below shoulder height. Raise both arms "
                    "smoothly out to your sides until they reach parallel (≥75° "
                    "abduction) and lower with control back to your sides (<25°)."
                )
            else:
                coaching_tip = (
                    "Several reps stopped short of full overhead extension. Press "
                    "the dumbbells smoothly until your elbows reach ≥160° at the top "
                    "and lower under control below 125°."
                )
        elif intermediate >= correct:
            coaching_tip = (
                "Most of your reps landed in the Intermediate zone—you are close "
                "to full range of motion. Pause briefly at peak contraction on "
                "each rep to convert Intermediate reps into Correct reps."
            )
        else:
            coaching_tip = (
                f"Strong consistency across all {target_sets} sets ({form_score}% "
                f"form score, {formatted_volume} {unit_label} total volume). You "
                f"are ready to maintain this weight or progress by 2.5–5 {unit_label}."
            )

        ctk.CTkLabel(
            insight_card,
            text="SESSION TAKEAWAY",
            font=("Arial", 12, "bold"),
            text_color=MINT
        ).pack(anchor="w", padx=25, pady=(16, 4))

        ctk.CTkLabel(
            insight_card,
            text=coaching_tip,
            font=("Arial", 13),
            text_color=WHITE,
            wraplength=940,
            justify="left"
        ).pack(anchor="w", padx=25, pady=(0, 18))

        # -------------------------------------------------
        # 6. NAVIGATION BUTTONS
        # -------------------------------------------------
        nav_row = ctk.CTkFrame(scroll, fg_color="transparent")
        nav_row.pack(pady=(4, 15))

        self.button(
            nav_row,
            "BACK TO DASHBOARD",
            self.show_dashboard,
            width=230,
            color=GREEN
        ).pack(side="left", padx=10)

        history_btn = ctk.CTkButton(
            nav_row,
            text="WORKOUT HISTORY",
            command=self.show_history,
            width=230,
            height=48,
            corner_radius=12,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            border_width=1,
            border_color=GREEN,
            text_color=MINT,
            font=("Arial", 14, "bold")
        )
        history_btn.pack(side="left", padx=10)


    def clear_screen(self):
        self.stop_pose_tracking()
        self.screen_token += 1

        self.unbind("<Return>")
        self.unbind("<Escape>")

        for widget in self.winfo_children():
            widget.destroy()

    def on_closing(self):
        self.close_scanner(cancelled=False)
        self.stop_pose_tracking()
        self.destroy()

    def load_logo(self):

        logo_path = (
    Path(__file__).resolve().parent
    / "assets"
    / "raider_trainer_logo.png"
        )

        if logo_path.exists():

            try:

                image = Image.open(logo_path)

                return ctk.CTkImage(
                    light_image=image,
                    dark_image=image,
                    size=(380, 290)
                )

            except Exception:

                return None

        return None


    def button(
        self,
        parent,
        text,
        command,
        width=220,
        color=GREEN
    ):

        return ctk.CTkButton(

            parent,

            text=text,

            command=command,

            width=width,
            height=48,

            corner_radius=12,

            fg_color=color,
            hover_color=GREEN_HOVER,

            text_color=WHITE,

            font=("Arial", 14, "bold")
        )

    def password_field(
        self,
        parent,
        placeholder,
        width=330,
        height=46,
        pady=8,
        on_submit=None
    ):
        row = ctk.CTkFrame(
            parent,
            width=width,
            height=height,
            fg_color=CARD_LIGHT,
            corner_radius=10,
            border_width=1,
            border_color=BORDER
        )
        row.pack(pady=pady)
        row.pack_propagate(False)

        entry = ctk.CTkEntry(
            row,
            placeholder_text=placeholder,
            show="*",
            height=height - 4,
            fg_color="transparent",
            border_width=0,
            text_color=WHITE
        )
        entry.pack(
            side="left",
            fill="both",
            expand=True,
            padx=(10, 4)
        )

        if on_submit is not None:
            entry.bind(
                "<Return>",
                lambda event: on_submit()
            )

        state = {"visible": False}

        def toggle_visibility():
            state["visible"] = not state["visible"]
            entry.configure(
                show="" if state["visible"] else "*"
            )
            toggle_btn.configure(
                text="HIDE" if state["visible"] else "SHOW",
                text_color=MINT if state["visible"] else GRAY
            )

        toggle_btn = ctk.CTkButton(
            row,
            text="SHOW",
            command=toggle_visibility,
            width=58,
            height=height - 12,
            corner_radius=8,
            fg_color=CARD,
            hover_color="#29342F",
            text_color=GRAY,
            font=("Arial", 11, "bold")
        )
        toggle_btn.pack(
            side="right",
            padx=(0, 6)
        )

        return entry

    def card(self, parent):

        return ctk.CTkFrame(

            parent,

            fg_color=CARD,

            corner_radius=18,

            border_width=1,

            border_color=BORDER
        )


    def top_bar(
        self,
        title,
        back_function=None
    ):

        bar = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        bar.pack(
            fill="x",
            padx=35,
            pady=(22, 5)
        )

        if back_function:

            back = ctk.CTkButton(

                bar,

                text="Back",

                command=back_function,

                width=100,
                height=38,

                fg_color=CARD_LIGHT,

                hover_color="#29342F",

                corner_radius=10
            )

            back.pack(side="left")


        title_label = ctk.CTkLabel(

            bar,

            text=title,

            font=("Arial", 25, "bold"),

            text_color=WHITE
        )

        title_label.pack(
            side="left",
            padx=20
        )


    # =====================================================
    # WELCOME PAGE
    # =====================================================

    def show_welcome(self):

        self.clear_screen()

        self.bind(
            "<Return>",
            lambda event: self.show_login()
        )

        main = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        main.pack(
            fill="both",
            expand=True,
            padx=65,
            pady=45
        )


        # LEFT SIDE

        left = ctk.CTkFrame(
            main,
            fg_color="transparent"
        )

        left.pack(
            side="left",
            fill="both",
            expand=True
        )


        ctk.CTkLabel(

            left,

            text="TRAIN SMARTER.",

            font=("Arial", 46, "bold"),

            text_color=WHITE

        ).pack(
            anchor="w",
            pady=(150, 0)
        )


        ctk.CTkLabel(

            left,

            text="MOVE BETTER.",

            font=("Arial", 46, "bold"),

            text_color=MINT

        ).pack(anchor="w")


        ctk.CTkLabel(

            left,

            text=(
                "Track your workouts, monitor your form,\n"
                "and improve every repetition."
            ),

            font=("Arial", 17),

            text_color=GRAY,

            justify="left"

        ).pack(
            anchor="w",
            pady=(20, 30)
        )


        self.button(

            left,

            "GET STARTED",

            self.show_login,

            width=230

        ).pack(anchor="w")


        # RIGHT SIDE

        right = ctk.CTkFrame(
            main,
            fg_color="transparent"
        )

        right.pack(
            side="right",
            fill="both",
            expand=True
        )


        if self.logo:

            logo_label = ctk.CTkLabel(

                right,

                image=self.logo,

                text=""
            )

        else:

            logo_label = ctk.CTkLabel(

                right,

                text="RAIDER\nTRAINER",

                font=("Arial", 50, "bold"),

                text_color=MINT
            )


        logo_label.pack(expand=True)


    # =====================================================
    # LOGIN PAGE
    # =====================================================

    def show_login(self):

        self.clear_screen()

        self.top_bar(
            "Sign In",
            self.show_welcome
        )

        self.bind(
            "<Escape>",
            lambda event: self.show_welcome()
        )


        container = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        container.pack(
            fill="both",
            expand=True
        )


        login_card = self.card(container)

        login_card.configure(
            width=460,
            height=450
        )

        login_card.pack(expand=True)

        login_card.pack_propagate(False)


        ctk.CTkLabel(

            login_card,

            text="WELCOME BACK",

            font=("Arial", 28, "bold"),

            text_color=WHITE

        ).pack(
            pady=(45, 8)
        )


        ctk.CTkLabel(

            login_card,

            text="Sign in to continue your training.",

            font=("Arial", 14),

            text_color=GRAY

        ).pack(
            pady=(0, 25)
        )


        self.username_entry = ctk.CTkEntry(

            login_card,

            placeholder_text="Username",

            width=330,
            height=46,

            fg_color=CARD_LIGHT,

            border_color=BORDER
        )

        self.username_entry.pack(pady=8)
        self.username_entry.bind(
            "<Return>",
            lambda event: self.password_entry.focus_set()
        )


        self.password_entry = self.password_field(
            login_card,
            placeholder="Password",
            width=330,
            height=46,
            pady=8,
            on_submit=self.login
        )


        self.login_message = ctk.CTkLabel(

            login_card,

            text="",

            text_color=RED,

            font=("Arial", 12)
        )

        self.login_message.pack(pady=5)


        self.button(

            login_card,

            "SIGN IN",

            self.login,

            width=330

        ).pack(pady=8)


        create_button = ctk.CTkButton(

            login_card,

            text="CREATE ACCOUNT",

            command=self.show_create_account,

            width=330,
            height=44,

            corner_radius=12,

            fg_color="transparent",

            hover_color=CARD_LIGHT,

            border_width=1,

            border_color=GREEN,

            text_color=MINT
        )

        create_button.pack(pady=5)

        self.after(50, self.username_entry.focus_set)




    # =====================================================
    # LOGIN LOGIC
    # =====================================================

    def login(self):

        username = (
            self.username_entry
            .get()
            .strip()
        )

        password = (
            self.password_entry
            .get()
        )


        if (
            not username
            or not password
        ):
            self.login_message.configure(
                text="Enter both username and password.",
                text_color=RED
            )
            return


        if username not in self.users:
            self.login_message.configure(
                text="Account not found.",
                text_color=RED
            )
            return


        user = self.users[username]


        if user.get("locked", False):
            self.login_message.configure(
                text="Account locked. Contact an admin.",
                text_color=RED
            )
            return


        if not self.verify_password(
            user.get("password", ""),
            password
        ):
            user["attempts"] = (
                user.get("attempts", 0) + 1
            )

            remaining = 3 - user["attempts"]

            if remaining <= 0:
                user["locked"] = True
                self.save_users()
                self.login_message.configure(
                    text="Account locked after 3 failed attempts.",
                    text_color=RED
                )
            else:
                self.save_users()
                self.login_message.configure(
                    text=f"Incorrect password. {remaining} attempt(s) remaining.",
                    text_color=RED
                )
            return


        user["attempts"] = 0

        if "$" not in user.get("password", ""):
            user["password"] = self.hash_password(password)

        self.save_users()
        self.current_user = username


        if user.get("role") == "admin":
            self.show_admin()
        elif user.get("must_change_password", False):
            self.show_change_password(forced=True)
        else:
            self.show_dashboard()


    # =====================================================
    # CREATE ACCOUNT
    # =====================================================

    def show_create_account(self):

        self.clear_screen()

        self.top_bar(
            "Create Account",
            self.show_login
        )

        self.bind(
            "<Escape>",
            lambda event: self.show_login()
        )


        container = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        container.pack(
            fill="both",
            expand=True
        )


        create_card = self.card(container)

        create_card.configure(
            width=520,
            height=540
        )

        create_card.pack(expand=True)

        create_card.pack_propagate(False)


        ctk.CTkLabel(

            create_card,

            text="CREATE YOUR ACCOUNT",

            font=("Arial", 26, "bold"),

            text_color=WHITE

        ).pack(
            pady=(40, 10)
        )


        ctk.CTkLabel(

            create_card,

            text=(
                "Username: exactly 8 lowercase letters\n"
                "Password: exactly 12 characters\n"
                "Must include uppercase, lowercase, number and symbol"
            ),

            font=("Arial", 12),

            text_color=GRAY,

            justify="center"

        ).pack(pady=(0, 20))


        self.new_username = ctk.CTkEntry(

            create_card,

            placeholder_text="Username",

            width=350,
            height=45,

            fg_color=CARD_LIGHT,

            border_color=BORDER
        )

        self.new_username.pack(pady=7)
        self.new_username.bind(
            "<Return>",
            lambda event: self.new_password.focus_set()
        )


        self.new_password = self.password_field(
            create_card,
            placeholder="Password",
            width=350,
            height=45,
            pady=7,
            on_submit=lambda: self.confirm_password.focus_set()
        )


        self.confirm_password = self.password_field(
            create_card,
            placeholder="Confirm Password",
            width=350,
            height=45,
            pady=7,
            on_submit=self.create_account
        )


        self.create_message = ctk.CTkLabel(

            create_card,

            text="",

            text_color=RED,

            font=("Arial", 12)
        )

        self.create_message.pack(pady=5)


        self.button(

            create_card,

            "CREATE ACCOUNT",

            self.create_account,

            width=350

        ).pack(pady=10)

        self.after(50, self.new_username.focus_set)


    def password_valid(self, password):

        return (

            len(password) == 12

            and re.search(
                r"[A-Z]",
                password
            )

            and re.search(
                r"[a-z]",
                password
            )

            and re.search(
                r"\d",
                password
            )

            and re.search(
                r"[^A-Za-z0-9]",
                password
            )
        )


    def create_account(self):

        username = self.new_username.get().strip()

        password = self.new_password.get()

        confirm = self.confirm_password.get()


        if not re.fullmatch(
            r"[a-z]{8}",
            username
        ):

            self.create_message.configure(
                text="Username must be exactly 8 lowercase letters."
            )

            return


        if username in self.users:

            self.create_message.configure(
                text="Username already exists."
            )

            return


        if not self.password_valid(password):

            self.create_message.configure(
                text="Password does not meet the requirements."
            )

            return


        if password != confirm:

            self.create_message.configure(
                text="Passwords do not match."
            )

            return


        self.users[username] = {
            "password": self.hash_password(password),
            "role": "user",
            "locked": False,
            "attempts": 0
        }
        self.save_users()

        self.current_user = username

        self.show_dashboard()


    # =====================================================
    # DASHBOARD
    # =====================================================

    def show_change_password(self, forced=False):
        self.clear_screen()

        if forced:
            self.top_bar(
                "Password Reset Required",
                self.show_login
            )
            self.bind(
                "<Escape>",
                lambda event: self.show_login()
            )
        else:
            self.top_bar(
                "Change Password",
                self.show_dashboard
            )
            self.bind(
                "<Escape>",
                lambda event: self.show_dashboard()
            )

        card = self.card(self)
        card.configure(
            width=520,
            height=500
        )
        card.pack(
            expand=True,
            pady=(10, 30)
        )
        card.pack_propagate(False)

        title_text = (
            "SET YOUR NEW PASSWORD"
            if forced
            else "CHANGE ACCOUNT PASSWORD"
        )
        subtitle_text = (
            "An administrator reset your password. Enter your temporary\n"
            "password and choose a new 12-character password to continue."
            if forced
            else "Enter your current password and choose a new 12-character password."
        )

        ctk.CTkLabel(
            card,
            text=title_text,
            font=("Arial", 22, "bold"),
            text_color=WHITE
        ).pack(pady=(28, 6))

        ctk.CTkLabel(
            card,
            text=subtitle_text,
            font=("Arial", 13),
            text_color=ORANGE if forced else GRAY,
            justify="center"
        ).pack(pady=(0, 20))

        self.current_pw_entry = self.password_field(
            card,
            placeholder="Current / Temporary Password",
            width=360,
            height=44,
            pady=8,
            on_submit=lambda: self.new_pw_entry.focus_set()
        )

        self.new_pw_entry = self.password_field(
            card,
            placeholder="New Password (12 chars: upper, lower, number, symbol)",
            width=360,
            height=44,
            pady=8,
            on_submit=lambda: self.confirm_pw_entry.focus_set()
        )

        self.confirm_pw_entry = self.password_field(
            card,
            placeholder="Confirm New Password",
            width=360,
            height=44,
            pady=8,
            on_submit=self.update_user_password
        )

        self.change_pw_message = ctk.CTkLabel(
            card,
            text="",
            font=("Arial", 12, "bold"),
            text_color=RED,
            wraplength=380,
            justify="center"
        )
        self.change_pw_entry_forced = forced
        self.change_pw_message.pack(pady=(10, 12))

        self.button(
            card,
            "UPDATE PASSWORD",
            self.update_user_password,
            width=260,
            color=GREEN
        ).pack(pady=(4, 16))

        self.after(50, self.current_pw_entry.focus_set)

    def update_user_password(self):
        username = self.current_user
        if not username or username not in self.users:
            self.show_login()
            return

        current_pw = self.current_pw_entry.get()
        new_pw = self.new_pw_entry.get()
        confirm_pw = self.confirm_pw_entry.get()

        if not current_pw or not new_pw or not confirm_pw:
            self.change_pw_message.configure(
                text="Please fill in all password fields.",
                text_color=RED
            )
            return

        user = self.users[username]

        if not self.verify_password(
            user.get("password", ""),
            current_pw
        ):
            self.change_pw_message.configure(
                text="Current password is incorrect.",
                text_color=RED
            )
            return

        if new_pw != confirm_pw:
            self.change_pw_message.configure(
                text="New passwords do not match.",
                text_color=RED
            )
            return

        if self.verify_password(
            user.get("password", ""),
            new_pw
        ):
            self.change_pw_message.configure(
                text="New password must be different from your current password.",
                text_color=RED
            )
            return

        if not self.password_valid(new_pw):
            self.change_pw_message.configure(
                text=(
                    "Password must be exactly 12 characters with uppercase, "
                    "lowercase, a number, and a special symbol."
                ),
                text_color=RED
            )
            return

        user["password"] = self.hash_password(new_pw)
        user["must_change_password"] = False
        user["attempts"] = 0
        self.save_users()

        self.show_dashboard()


    def compute_user_streak(self, user_history):
        valid_dates = set()
        for record in user_history:
            raw_date = str(record.get("date", "")).strip()
            for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%m-%d-%Y"):
                try:
                    parsed = datetime.strptime(raw_date, fmt).date()
                    valid_dates.add(parsed)
                    break
                except ValueError:
                    continue

        if not valid_dates:
            return 0, 0

        sorted_dates = sorted(valid_dates)

        # Longest historical consecutive-day streak
        longest = 1
        run = 1
        for idx in range(1, len(sorted_dates)):
            if (sorted_dates[idx] - sorted_dates[idx - 1]).days == 1:
                run += 1
                longest = max(longest, run)
            else:
                run = 1

        # Current active streak (must include today or yesterday)
        today = datetime.now().date()
        latest = sorted_dates[-1]
        if (today - latest).days > 1:
            current = 0
        else:
            current = 1
            cursor = latest
            while (cursor - timedelta(days=1)) in valid_dates:
                current += 1
                cursor -= timedelta(days=1)

        return current, longest

    def compute_user_personal_records(self, user_history):
        exercises = ["Bicep Curl", "Shoulder Press", "Lateral Raise"]
        prs = {}

        for ex in exercises:
            ex_records = [
                r for r in user_history
                if r.get("exercise") == ex
            ]

            best_weight_lb = 0.0
            best_weight_label = "--"
            best_volume_lb = 0.0
            best_volume_label = "--"
            best_score = -1
            best_score_label = "--"

            for r in ex_records:
                c = int(r.get("correct", 0))
                i = int(r.get("intermediate", 0))
                w = int(r.get("wrong", 0))
                total_reps = c + i + w

                weight_str = str(r.get("weight", "0 lb")).strip()
                parts = weight_str.split()
                try:
                    raw_val = float(parts[0])
                except (ValueError, IndexError):
                    raw_val = 0.0
                unit = parts[1].lower() if len(parts) > 1 else "lb"
                weight_in_lb = raw_val * 2.20462 if unit == "kg" else raw_val

                if total_reps > 0 and weight_in_lb > best_weight_lb:
                    best_weight_lb = weight_in_lb
                    best_weight_label = weight_str

                session_vol_lb = weight_in_lb * total_reps
                if session_vol_lb > best_volume_lb:
                    best_volume_lb = session_vol_lb
                    raw_vol = raw_val * total_reps
                    fmt_vol = (
                        int(raw_vol)
                        if raw_vol.is_integer()
                        else round(raw_vol, 1)
                    )
                    best_volume_label = f"{fmt_vol} {unit}"

                if total_reps >= 3:
                    score = round(((c + 0.5 * i) / total_reps) * 100)
                    if score > best_score:
                        best_score = score
                        best_score_label = f"{score}%"

            prs[ex] = {
                "sessions": len(ex_records),
                "max_weight": best_weight_label,
                "max_volume": best_volume_label,
                "best_score": best_score_label
            }

        return prs

    def show_dashboard(self):

        self.clear_screen()


        header = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        header.pack(
            fill="x",
            padx=50,
            pady=(24, 10)
        )


        left_header = ctk.CTkFrame(
            header,
            fg_color="transparent"
        )

        left_header.pack(
            side="left"
        )


        ctk.CTkLabel(
            left_header,
            text=f"Welcome back, {self.current_user}",
            font=("Arial", 28, "bold"),
            text_color=WHITE
        ).pack(
            anchor="w"
        )


        ctk.CTkLabel(
            left_header,
            text="Track your exercises, personal records, streak, and workout history.",
            font=("Arial", 14),
            text_color=GRAY
        ).pack(
            anchor="w",
            pady=(4, 0)
        )


        right_header = ctk.CTkFrame(
            header,
            fg_color="transparent"
        )

        right_header.pack(
            side="right"
        )

        trends_header_btn = ctk.CTkButton(
            right_header,
            text="Progress & Trends",
            command=self.show_progress_trends,
            width=160,
            height=42,
            corner_radius=10,
            fg_color=GREEN,
            hover_color=GREEN_HOVER,
            text_color=WHITE,
            font=("Arial", 13, "bold")
        )

        trends_header_btn.pack(
            side="left",
            padx=(0, 10)
        )

        routines_header_btn = ctk.CTkButton(
            right_header,
            text="Saved Routines",
            command=self.show_routines,
            width=150,
            height=42,
            corner_radius=10,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            border_width=1,
            border_color=BORDER,
            text_color=MINT,
            font=("Arial", 13, "bold")
        )

        routines_header_btn.pack(
            side="left",
            padx=(0, 10)
        )


        history_header_btn = ctk.CTkButton(
            right_header,
            text="Workout History",
            command=self.show_history,
            width=155,
            height=42,
            corner_radius=10,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            border_width=1,
            border_color=BORDER,
            text_color=WHITE,
            font=("Arial", 13, "bold")
        )

        history_header_btn.pack(
            side="left",
            padx=(0, 10)
        )


        change_pw_btn = ctk.CTkButton(
            right_header,
            text="Change Password",
            command=self.show_change_password,
            width=165,
            height=42,
            corner_radius=10,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            border_width=1,
            border_color=BORDER,
            text_color=MINT,
            font=("Arial", 13, "bold")
        )

        change_pw_btn.pack(
            side="left",
            padx=(0, 10)
        )


        logout_btn = ctk.CTkButton(
            right_header,
            text="Log Out",
            command=self.logout,
            width=120,
            height=42,
            corner_radius=10,
            fg_color="#3D1F23",
            hover_color="#542A30",
            border_width=1,
            border_color="#5E2D33",
            text_color=RED,
            font=("Arial", 13, "bold")
        )

        logout_btn.pack(
            side="left"
        )


        # USER METRICS, STREAK & PERSONAL RECORDS

        user_history = [
            workout for workout in self.history
            if workout.get("username") == self.current_user
        ]

        total_workouts = len(user_history)

        total_correct = sum(
            workout.get("correct", 0)
            for workout in user_history
        )

        total_intermediate = sum(
            workout.get("intermediate", 0)
            for workout in user_history
        )

        total_reps = sum(
            workout.get("correct", 0)
            + workout.get("intermediate", 0)
            + workout.get("wrong", 0)
            for workout in user_history
        )

        if total_reps > 0:
            form_score_text = (
                f"{round(((total_correct + 0.5 * total_intermediate) / total_reps) * 100)}%"
            )
        else:
            form_score_text = "--"

        current_streak, longest_streak = self.compute_user_streak(
            user_history
        )
        streak_value_txt = (
            f"{current_streak} day{'s' if current_streak != 1 else ''}"
        )
        streak_sub_txt = (
            f"Best: {longest_streak} day{'s' if longest_streak != 1 else ''}"
        )

        stats_row = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        stats_row.pack(
            fill="x",
            padx=50,
            pady=(6, 12)
        )


        metrics = [
            ("WORKOUTS LOGGED", str(total_workouts), "All sessions", MINT),
            ("TOTAL REPS TRACKED", str(total_reps), "Cumulative volume", WHITE),
            ("OVERALL FORM SCORE", form_score_text, "Weighted accuracy", SUCCESS),
            (
                "ACTIVE STREAK",
                streak_value_txt,
                streak_sub_txt,
                ORANGE if current_streak > 0 else GRAY
            )
        ]


        for idx, (label_txt, value_txt, sub_txt, accent_color) in enumerate(metrics):
            metric_card = self.card(stats_row)
            metric_card.pack(
                side="left",
                fill="both",
                expand=True,
                padx=(0 if idx == 0 else 6, 0 if idx == len(metrics) - 1 else 6)
            )

            ctk.CTkLabel(
                metric_card,
                text=label_txt,
                font=("Arial", 10, "bold"),
                text_color=GRAY
            ).pack(
                anchor="w",
                padx=20,
                pady=(14, 2)
            )

            ctk.CTkLabel(
                metric_card,
                text=value_txt,
                font=("Arial", 26, "bold"),
                text_color=accent_color
            ).pack(
                anchor="w",
                padx=20
            )

            ctk.CTkLabel(
                metric_card,
                text=sub_txt,
                font=("Arial", 11),
                text_color=GRAY
            ).pack(
                anchor="w",
                padx=20,
                pady=(1, 12)
            )


        # PERSONAL RECORDS (PRs) STRIP

        prs = self.compute_user_personal_records(user_history)

        pr_row = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        pr_row.pack(
            fill="x",
            padx=50,
            pady=(0, 12)
        )

        pr_exercises = ["Bicep Curl", "Shoulder Press", "Lateral Raise"]
        for idx, ex_name in enumerate(pr_exercises):
            ex_pr = prs[ex_name]
            pr_card = self.card(pr_row)
            pr_card.pack(
                side="left",
                fill="x",
                expand=True,
                padx=(0 if idx == 0 else 8, 0 if idx == 2 else 8)
            )

            pr_top = ctk.CTkFrame(pr_card, fg_color="transparent")
            pr_top.pack(fill="x", padx=20, pady=(12, 4))

            ctk.CTkLabel(
                pr_top,
                text=f"{ex_name.upper()} PRs",
                font=("Arial", 11, "bold"),
                text_color=MINT
            ).pack(side="left")

            ctk.CTkLabel(
                pr_top,
                text=f"{ex_pr['sessions']} session(s)",
                font=("Arial", 11),
                text_color=GRAY
            ).pack(side="right")

            ctk.CTkLabel(
                pr_card,
                text=(
                    f"Max Weight: {ex_pr['max_weight']}   •   "
                    f"Best Vol: {ex_pr['max_volume']}   •   "
                    f"Top Form: {ex_pr['best_score']}"
                ),
                font=("Arial", 12, "bold"),
                text_color=WHITE
            ).pack(anchor="w", padx=20, pady=(0, 12))


        # PRIMARY ACTION CARDS

        cards_row = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        cards_row.pack(
            fill="both",
            expand=True,
            padx=50,
            pady=(4, 28)
        )


        actions = [
            (
                "BICEP CURL",
                "Configure weight, sets, and reps, then launch live AI bicep curl form tracking.",
                "START BICEP CURL",
                lambda: self.show_workout_setup("Bicep Curl"),
                GREEN
            ),
            (
                "SHOULDER PRESS",
                "Configure weight, sets, and reps, then launch live AI shoulder press form tracking.",
                "START SHOULDER PRESS",
                lambda: self.show_workout_setup("Shoulder Press"),
                GREEN
            ),
            (
                "LATERAL RAISE",
                "Configure weight, sets, and reps, then launch live AI shoulder abduction tracking.",
                "START LATERAL RAISE",
                lambda: self.show_workout_setup("Lateral Raise"),
                GREEN
            )
        ]


        for idx, (title_txt, desc_txt, btn_txt, cmd, btn_color) in enumerate(actions):
            action_card = self.card(cards_row)
            action_card.pack(
                side="left",
                fill="both",
                expand=True,
                padx=(0 if idx == 0 else 8, 0 if idx == 2 else 8)
            )

            ctk.CTkLabel(
                action_card,
                text=title_txt,
                font=("Arial", 20, "bold"),
                text_color=WHITE
            ).pack(
                anchor="w",
                padx=24,
                pady=(20, 6)
            )

            ctk.CTkLabel(
                action_card,
                text=desc_txt,
                font=("Arial", 13),
                text_color=GRAY,
                wraplength=260,
                justify="left"
            ).pack(
                anchor="w",
                padx=24,
                pady=(0, 16)
            )

            btn = ctk.CTkButton(
                action_card,
                text=btn_txt,
                command=cmd,
                height=44,
                corner_radius=12,
                fg_color=btn_color,
                hover_color=GREEN_HOVER if btn_color == GREEN else "#29342F",
                border_width=0 if btn_color == GREEN else 1,
                border_color=BORDER,
                text_color=WHITE if btn_color == GREEN else MINT,
                font=("Arial", 13, "bold")
            )

            btn.pack(
                side="bottom",
                fill="x",
                padx=24,
                pady=18
            )


    # =====================================================
    # WORKOUT SETUP
    # =====================================================

    def show_workout_setup(
        self,
        exercise,
        preset=None
    ):

        self.clear_screen()

        self.top_bar(
            "Workout Setup",
            self.show_dashboard
        )


        setup_card = self.card(self)

        setup_card.configure(
            width=700,
            height=705
        )

        setup_card.pack(
            expand=True,
            pady=6
        )

        setup_card.pack_propagate(False)


        ctk.CTkLabel(

            setup_card,

            text=exercise.upper(),

            font=("Arial", 28, "bold"),

            text_color=WHITE

        ).pack(
            pady=(14, 2)
        )


        ctk.CTkLabel(

            setup_card,

            text="Configure your workout or save a reusable preset",

            text_color=GRAY,

            font=("Arial", 13)

        ).pack(
            pady=(0, 8)
        )


        ctk.CTkLabel(

            setup_card,

            text="Detected Weight",

            text_color=GRAY

        ).pack()

        self.detected_weight = (
            preset.get("weight") if isinstance(preset, dict) else None
        )


        self.weight_label = ctk.CTkLabel(

            setup_card,

            text=(
                self.detected_weight
                if self.detected_weight
                else "No weight Detected"
            ),

            width=320,
            height=42,

            fg_color=CARD_LIGHT,

            corner_radius=10,

            text_color=SUCCESS if self.detected_weight else GRAY,

            font=("Arial", 14, "bold")
        )

        self.weight_label.pack(
            pady=(3, 5)
        )

        self.button(

            setup_card,

            "SCAN DUMBBELL WEIGHT",

            self.scanWeight,

            width=320
        ).pack(
            pady=(0, 6)
        )


        manual_row = ctk.CTkFrame(
            setup_card,
            fg_color="transparent"
        )
        manual_row.pack(pady=(2, 8))

        self.manual_weight_entry = ctk.CTkEntry(
            manual_row,
            placeholder_text="Or enter weight",
            width=135,
            height=38,
            fg_color=CARD_LIGHT,
            border_color=BORDER
        )
        self.manual_weight_entry.pack(side="left", padx=(0, 6))
        self.manual_weight_entry.bind(
            "<Return>",
            lambda event: self.apply_manual_weight()
        )

        self.weight_unit_selector = ctk.CTkSegmentedButton(
            manual_row,
            values=["lb", "kg"],
            width=95,
            height=38,
            fg_color=CARD_LIGHT,
            selected_color=GREEN,
            selected_hover_color=GREEN_HOVER,
            unselected_color=CARD_LIGHT,
            unselected_hover_color="#29342F",
            text_color=WHITE
        )
        default_unit = (
            self.detected_weight.split()[-1]
            if self.detected_weight and len(self.detected_weight.split()) > 1
            else "lb"
        )
        self.weight_unit_selector.set(default_unit)
        self.weight_unit_selector.pack(side="left", padx=(0, 6))

        set_weight_btn = ctk.CTkButton(
            manual_row,
            text="SET",
            command=self.apply_manual_weight,
            width=78,
            height=38,
            corner_radius=10,
            fg_color=GREEN,
            hover_color=GREEN_HOVER,
            text_color=WHITE,
            font=("Arial", 13, "bold")
        )
        set_weight_btn.pack(side="left")


        self.reps = self.number_entry(
            setup_card,
            "Repetitions",
            str(preset.get("reps", 10)) if isinstance(preset, dict) else "10"
        )


        self.rest = self.number_entry(
            setup_card,
            "Rest Time (seconds)",
            str(preset.get("rest", 30)) if isinstance(preset, dict) else "30"
        )


        self.sets = self.number_entry(
            setup_card,
            "Sets",
            str(preset.get("sets", 3)) if isinstance(preset, dict) else "3"
        )


        # Save Routine Preset Row
        preset_row = ctk.CTkFrame(
            setup_card,
            fg_color="transparent"
        )
        preset_row.pack(pady=(2, 6))

        self.preset_name_entry = ctk.CTkEntry(
            preset_row,
            placeholder_text="Preset name (e.g., Heavy Curl Day)",
            width=210,
            height=38,
            fg_color=CARD_LIGHT,
            border_color=BORDER
        )
        if isinstance(preset, dict) and preset.get("name"):
            self.preset_name_entry.insert(0, preset["name"])
        self.preset_name_entry.pack(side="left", padx=(0, 6))
        self.preset_name_entry.bind(
            "<Return>",
            lambda _event: self.save_routine_preset(exercise)
        )

        save_preset_btn = ctk.CTkButton(
            preset_row,
            text="SAVE PRESET",
            command=lambda: self.save_routine_preset(exercise),
            width=104,
            height=38,
            corner_radius=10,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            border_width=1,
            border_color=GREEN,
            text_color=MINT,
            font=("Arial", 12, "bold")
        )
        save_preset_btn.pack(side="left")


        self.setup_message = ctk.CTkLabel(

            setup_card,

            text=(
                f"Loaded preset: {preset['name']}"
                if isinstance(preset, dict) and preset.get("name")
                else ""
            ),

            text_color=MINT if isinstance(preset, dict) else RED
        )

        self.setup_message.pack(pady=(2, 2))


        self.button(

            setup_card,

            "CONTINUE",

            lambda:
                self.save_setup(exercise),

            width=320

        ).pack(
            pady=6
        )


    def number_entry(
        self,
        parent,
        label,
        default
    ):

        ctk.CTkLabel(

            parent,

            text=label,

            text_color=GRAY,

            font=("Arial", 12, "bold")

        ).pack()


        entry = ctk.CTkEntry(

            parent,

            width=320,
            height=40,

            fg_color=CARD_LIGHT
        )


        entry.insert(
            0,
            default
        )


        entry.pack(
            pady=(4, 12)
        )


        return entry

    def save_routine_preset(self, exercise):
        preset_name = self.preset_name_entry.get().strip()
        if not preset_name:
            self.setup_message.configure(
                text="Enter a name for your routine preset first.",
                text_color=RED
            )
            return

        if len(preset_name) > 40:
            self.setup_message.configure(
                text="Preset name must be 40 characters or fewer.",
                text_color=RED
            )
            return

        try:
            reps = int(self.reps.get())
            rest = int(self.rest.get())
            sets = int(self.sets.get())
            if reps < 1 or rest < 1 or sets < 1:
                raise ValueError
        except ValueError:
            self.setup_message.configure(
                text="Enter valid workout numbers before saving preset.",
                text_color=RED
            )
            return

        if self.detected_weight is None:
            self.setup_message.configure(
                text="Scan or enter a weight before saving preset.",
                text_color=RED
            )
            return

        # Overwrite if user already has a preset with the same name
        existing = next(
            (
                item for item in self.routines
                if item.get("username") == self.current_user
                and item.get("name", "").lower() == preset_name.lower()
            ),
            None
        )

        if existing is not None:
            existing["exercise"] = exercise
            existing["weight"] = self.detected_weight
            existing["reps"] = reps
            existing["rest"] = rest
            existing["sets"] = sets
            existing["created_at"] = datetime.now().strftime("%m/%d/%Y")
        else:
            self.routines.append({
                "id": secrets.token_hex(8),
                "username": self.current_user,
                "name": preset_name,
                "exercise": exercise,
                "weight": self.detected_weight,
                "reps": reps,
                "rest": rest,
                "sets": sets,
                "created_at": datetime.now().strftime("%m/%d/%Y")
            })

        self.save_routines()
        self.setup_message.configure(
            text=f"Saved preset '{preset_name}' to routines.",
            text_color=SUCCESS
        )


    def save_setup(
        self,
        exercise
    ):

        try:

            reps = int(
                self.reps.get()
            )

            rest = int(
                self.rest.get()
            )

            sets = int(
                self.sets.get()
            )

            if reps < 1:
                raise ValueError

            if rest < 1:
                raise ValueError

            if sets < 1:
                raise ValueError

        except ValueError:
            self.setup_message.configure(
                text="Please enter valid workout numbers.",
                text_color=RED
            )
            return

        if self.detected_weight is None:
            self.setup_message.configure(
                text="Please scan or enter a weight.",
                text_color=RED
            )
            return

        self.workout = {
            "exercise": exercise,
            "weight": self.detected_weight,
            "reps": reps,
            "rest": rest,
            "sets": sets,
            "current_rep": 0,
            "current_set": 1,
            "correct": 0,
            "intermediate": 0,
            "wrong": 0,
            "set_correct": 0,
            "set_intermediate": 0,
            "set_wrong": 0,
            "rep_feedback": [],
            "completed": False,
            "sets_skipped": 0,
            "ended_early": False,
            "start_time": time.time()
        }

        self.show_correct_form()


    # =====================================================
    # CORRECT FORM PAGE
    # =====================================================

    # =====================================================
    # CORRECT FORM PAGE
    # =====================================================

    def show_correct_form(self):

        self.clear_screen()

        self.top_bar(
            "Exercise Guide",
            self.show_dashboard
        )


        form_card = self.card(self)

        form_card.configure(
            width=800,
            height=620
        )

        form_card.pack(
            expand=True
        )

        form_card.pack_propagate(False)

        exercise = self.workout["exercise"]

        if exercise == "Shoulder Press":

            title = "SHOULDER PRESS"

            instructions = (
                "BEFORE YOU BEGIN\n\n"
                "1. Stand with a stable stance.\n\n"
                "2. Keep your torso controlled.\n\n"
                "3. Avoid excessive backward leaning.\n\n"
                "4. Press in a comfortable range.\n\n"
                "5. Keep your wrists reasonably aligned "
                "over your elbows.\n\n"
                "6. Do not force your elbows or shoulders "
                "into a locked position.\n\n"
                "7. Stop if you experience pain or "
                "unusual discomfort."
            )

        elif exercise == "Bicep Curl":

            title = "BICEP CURL"

            instructions = (
                "BEFORE YOU BEGIN\n\n"
                "1. Stand in a stable position.\n\n"
                "2. Keep your torso controlled.\n\n"
                "3. Keep your upper arms reasonably steady.\n\n"
                "4. Curl the weights in a controlled way.\n\n"
                "5. Lower the weights slowly.\n\n"
                "6. Avoid swinging your body.\n\n"
                "7. Stop if you experience pain or "
                "unusual discomfort."
            )

        elif exercise == "Lateral Raise":

            title = "LATERAL RAISE"

            instructions = (
                "BEFORE YOU BEGIN\n\n"
                "1. Stand tall facing the camera with feet shoulder-width apart.\n\n"
                "2. Keep your hips, shoulders, and wrists visible in frame.\n\n"
                "3. Maintain a slight, comfortable bend in your elbows.\n\n"
                "4. Raise both arms out to your sides until parallel with the floor.\n\n"
                "5. Avoid shrugging your shoulders or swinging your torso.\n\n"
                "6. Lower the weights slowly back to your sides with control.\n\n"
                "7. Stop if you experience shoulder pinching or discomfort."
            )

        else:
            title = exercise.upper()

            instructions = (
                "Review your exercise technique before "
                "starting your workout."
            )


        ctk.CTkLabel(

            form_card,

            text=title,

            font=("Arial", 28, "bold"),

            text_color=WHITE

        ).pack(
            pady=(25, 8)
        )


        ctk.CTkLabel(

            form_card,

            text="Exercise Technique Guide",

            font=("Arial", 15),

            text_color=GRAY,

        ).pack(
            pady=(0, 12)
        )

        ctk.CTkLabel(
            form_card,
            text=instructions,
            font=("Arial", 15),
            text_color=GRAY,
            justify="left",
            wraplength=680
        ).pack(pady=8)

        ctk.CTkLabel(
            form_card,
            text=(
                "This guide provides general exercise "
                "information. Camera tracking cannot "
                "guarantee safe form."
            ),
            font=("Arial", 11),
            text_color=GRAY,
            wraplength=680
        ).pack(pady=(8, 4))


        self.button(

            form_card,

            "START WORKOUT",

            self.show_active_workout,

            width=260

        ).pack(
            pady=18
        )


    # =====================================================
    # ACTIVE WORKOUT
    # =====================================================

    def show_active_workout(self):

        self.clear_screen()

        self.top_bar(
            "Active Workout",
            self.show_dashboard
        )

        available_cameras = self.detect_available_cameras()
        if self.selected_camera_index not in available_cameras:
            self.selected_camera_index = available_cameras[0]
        camera_options = [f"Camera {idx}" for idx in available_cameras]


        main = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        main.pack(
            fill="both",
            expand=True,
            padx=40,
            pady=(10, 35)
        )


        # CAMERA

        camera = self.card(main)

        camera.pack(
            side="left",
            fill="both",
            expand=True,
            padx=(0, 12)
        )

        camera_header = ctk.CTkFrame(
            camera,
            fg_color="transparent"
        )
        camera_header.pack(
            fill="x",
            padx=25,
            pady=(18, 10)
        )

        ctk.CTkLabel(
            camera_header,
            text="CAMERA / POSE TRACKER",
            font=("Arial", 16, "bold"),
            text_color=GRAY
        ).pack(side="left")

        self.camera_badge = ctk.CTkLabel(
            camera_header,
            text="● INACTIVE",
            font=("Arial", 12, "bold"),
            text_color=GRAY
        )
        self.camera_badge.pack(side="right")

        self.mirror_toggle_btn = ctk.CTkButton(
            camera_header,
            text=f"MIRROR: {'ON' if self.mirror_camera else 'OFF'}",
            command=self.toggle_mirror_camera,
            width=105,
            height=32,
            corner_radius=8,
            fg_color="#183A2D" if self.mirror_camera else CARD_LIGHT,
            hover_color="#29342F",
            border_width=1,
            border_color=BORDER,
            text_color=MINT if self.mirror_camera else GRAY,
            font=("Arial", 11, "bold")
        )
        self.mirror_toggle_btn.pack(side="right", padx=(0, 12))

        self.audio_toggle_btn = ctk.CTkButton(
            camera_header,
            text=f"AUDIO: {'ON' if self.audio_cues_enabled else 'OFF'}",
            command=self.toggle_audio_cues,
            width=98,
            height=32,
            corner_radius=8,
            fg_color="#183A2D" if self.audio_cues_enabled else CARD_LIGHT,
            hover_color="#29342F",
            border_width=1,
            border_color=BORDER,
            text_color=MINT if self.audio_cues_enabled else GRAY,
            font=("Arial", 11, "bold")
        )
        self.audio_toggle_btn.pack(side="right", padx=(0, 8))

        self.camera_selector = ctk.CTkOptionMenu(
            camera_header,
            values=camera_options,
            command=self.on_camera_selected,
            width=125,
            height=32,
            corner_radius=8,
            fg_color=CARD_LIGHT,
            button_color=GREEN,
            button_hover_color=GREEN_HOVER,
            dropdown_fg_color=CARD,
            dropdown_hover_color=CARD_LIGHT,
            text_color=WHITE,
            font=("Arial", 11, "bold")
        )
        self.camera_selector.set(f"Camera {self.selected_camera_index}")
        self.camera_selector.pack(side="right", padx=(0, 8))


        camera_box = ctk.CTkFrame(
            camera,
            fg_color="#060907",
            corner_radius=14
        )

        camera_box.pack(
            fill="both",
            expand=True,
            padx=25,
            pady=(0, 25)
        )


        self.camera_label = ctk.CTkLabel(
            camera_box,
            text=(
                "Camera Inactive\n\n"
                "Click START POSE TRACKING on the right\n"
                "to begin live form detection."
            ),
            font=("Arial", 17, "bold"),
            text_color="#5B6E66"
        )

        self.camera_label.pack(
            expand=True,
            fill="both",
            padx=20,
            pady=20
        )


        # RIGHT PANEL

        panel = self.card(main)

        panel.configure(
            width=360
        )

        panel.pack(
            side="right",
            fill="y",
            padx=(12, 0)
        )

        panel.pack_propagate(False)


        ctk.CTkLabel(
            panel,
            text=self.workout["exercise"].upper(),
            font=("Arial", 22, "bold"),
            text_color=WHITE
        ).pack(
            pady=(22, 4)
        )


        self.set_label = ctk.CTkLabel(
            panel,
            text="",
            font=("Arial", 14, "bold"),
            text_color=MINT
        )

        self.set_label.pack(
            pady=4
        )


        self.rep_label = ctk.CTkLabel(
            panel,
            text="",
            font=("Arial", 44, "bold"),
            text_color=WHITE
        )

        self.rep_label.pack(
            pady=(12, 4)
        )


        ctk.CTkLabel(
            panel,
            text="Weight: " + self.workout["weight"],
            font=("Arial", 13),
            text_color=GRAY
        ).pack(
            pady=(0, 14)
        )


        self.form_status = ctk.CTkLabel(
            panel,
            text="WAITING TO START",
            width=270,
            height=44,
            corner_radius=10,
            fg_color=CARD_LIGHT,
            font=("Arial", 13, "bold"),
            text_color=GRAY
        )

        self.form_status.pack(
            pady=(0, 10)
        )


        self.pose_feedback_label = ctk.CTkLabel(
            panel,
            text="Position your shoulders, elbows & wrists in view.",
            font=("Arial", 12),
            text_color=GRAY,
            wraplength=280,
            justify="center"
        )

        self.pose_feedback_label.pack(
            pady=(0, 14)
        )


        self.track_toggle_btn = ctk.CTkButton(
            panel,
            text="START POSE TRACKING",
            command=self.toggle_pose_tracking,
            width=270,
            height=48,
            corner_radius=12,
            fg_color=GREEN,
            hover_color=GREEN_HOVER,
            text_color=WHITE,
            font=("Arial", 14, "bold")
        )
        self.track_toggle_btn.pack(pady=(0, 14))


        stats_box = ctk.CTkFrame(
            panel,
            fg_color=CARD_LIGHT,
            corner_radius=12
        )
        stats_box.pack(
            fill="x",
            padx=28,
            pady=(0, 14)
        )

        ctk.CTkLabel(
            stats_box,
            text="CURRENT SET FORM",
            font=("Arial", 11, "bold"),
            text_color=GRAY
        ).pack(pady=(10, 4))

        self.set_stats_label = ctk.CTkLabel(
            stats_box,
            text="",
            font=("Arial", 13, "bold"),
            text_color=WHITE
        )
        self.set_stats_label.pack(pady=(0, 10))


        # Workout Flow Controls (Skip Set / End Workout)
        self.end_confirm_pending = False

        workout_actions_row = ctk.CTkFrame(
            panel,
            fg_color="transparent"
        )
        workout_actions_row.pack(
            fill="x",
            padx=28,
            pady=(0, 16)
        )

        self.skip_set_btn = ctk.CTkButton(
            workout_actions_row,
            text="SKIP SET",
            command=self.skip_current_set,
            width=146,
            height=42,
            corner_radius=10,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            border_width=1,
            border_color=BORDER,
            text_color=MINT,
            font=("Arial", 12, "bold")
        )
        self.skip_set_btn.pack(side="left", padx=(0, 6))

        self.end_workout_btn = ctk.CTkButton(
            workout_actions_row,
            text="END WORKOUT",
            command=self.confirm_end_workout,
            width=146,
            height=42,
            corner_radius=10,
            fg_color="#3D1F23",
            hover_color="#542A30",
            border_width=1,
            border_color="#5E2D33",
            text_color=RED,
            font=("Arial", 12, "bold")
        )
        self.end_workout_btn.pack(side="right", padx=(6, 0))


        self.update_workout_labels()


    def update_workout_labels(self):

        self.set_label.configure(
            text=(
                f"SET "
                f"{self.workout['current_set']} "
                f"OF "
                f"{self.workout['sets']}"
            )
        )

        self.rep_label.configure(
            text=(
                f"{self.workout['current_rep']} "
                f"/ "
                f"{self.workout['reps']}"
            )
        )

        if (
            getattr(self, "set_stats_label", None) is not None
            and self.set_stats_label.winfo_exists()
        ):
            self.set_stats_label.configure(
                text=(
                    f"Correct: {self.workout['set_correct']}   |   "
                    f"Mid: {self.workout['set_intermediate']}   |   "
                    f"Wrong: {self.workout['set_wrong']}"
                )
            )
    def skip_current_set(self):
        self.stop_pose_tracking(update_ui=False)
        self.workout["sets_skipped"] = (
            self.workout.get("sets_skipped", 0) + 1
        )

        if self.workout["current_set"] < self.workout["sets"]:
            previous = (
                self.workout["set_correct"],
                self.workout["set_intermediate"],
                self.workout["set_wrong"]
            )

            self.workout["current_set"] += 1
            self.workout["current_rep"] = 0
            self.workout["set_correct"] = 0
            self.workout["set_intermediate"] = 0
            self.workout["set_wrong"] = 0

            self.show_rest(previous)
        else:
            self.finish_workout(ended_early=False)

    def confirm_end_workout(self):
        if not getattr(self, "end_confirm_pending", False):
            self.end_confirm_pending = True
            token = self.screen_token

            if (
                getattr(self, "end_workout_btn", None) is not None
                and self.end_workout_btn.winfo_exists()
            ):
                self.end_workout_btn.configure(
                    text="CONFIRM END?",
                    fg_color=RED,
                    hover_color="#C95760",
                    text_color=BG
                )

            def reset_end_button():
                if token != self.screen_token:
                    return
                self.end_confirm_pending = False
                if (
                    getattr(self, "end_workout_btn", None) is not None
                    and self.end_workout_btn.winfo_exists()
                ):
                    self.end_workout_btn.configure(
                        text="END WORKOUT",
                        fg_color="#3D1F23",
                        hover_color="#542A30",
                        text_color=RED
                    )

            self.after(3000, reset_end_button)
            return

        self.end_confirm_pending = False
        self.finish_workout(ended_early=True)

    def rep_completed(self, status):
        if status == "correct":
            self.workout["correct"] = int(self.workout.get("correct", 0)) + 1
            self.workout["set_correct"] = int(self.workout.get("set_correct", 0)) + 1
            self.form_status.configure(
                text="CORRECT",
                fg_color="#183A2D",
                text_color=SUCCESS
            )
        elif status == "intermediate":
            self.workout["intermediate"] = int(self.workout.get("intermediate", 0)) + 1
            self.workout["set_intermediate"] = int(self.workout.get("set_intermediate", 0)) + 1
            self.form_status.configure(
                text="INTERMEDIATE",
                fg_color="#4C3D22",
                text_color=ORANGE
            )
        else:
            self.workout["wrong"] = int(self.workout.get("wrong", 0)) + 1
            self.workout["set_wrong"] = int(self.workout.get("set_wrong", 0)) + 1
            self.form_status.configure(
                text="WRONG",
                fg_color="#4B252A",
                text_color=RED
            )

        self.play_audio_cue(status)

        self.workout["current_rep"] = int(self.workout.get("current_rep", 0)) + 1
        self.save_current_rep(status)
        self.update_workout_labels()

        target_reps = int(self.workout.get("reps", 1))
        target_sets = int(self.workout.get("sets", 1))
        current_rep = int(self.workout["current_rep"])
        current_set = int(self.workout.get("current_set", 1))

        # SET FINISHED
        if current_rep >= target_reps:
            self.stop_pose_tracking(update_ui=False)
            self.play_audio_cue("complete")

            if current_set >= target_sets:
                self.finish_workout(ended_early=False)
            else:
                previous = (
                    self.workout.get("set_correct", 0),
                    self.workout.get("set_intermediate", 0),
                    self.workout.get("set_wrong", 0)
                )
                self.workout["current_set"] = current_set + 1
                self.workout["current_rep"] = 0
                self.workout["set_correct"] = 0
                self.workout["set_intermediate"] = 0
                self.workout["set_wrong"] = 0
                self.show_rest(previous)

    # =====================================================
    # REST PAGE
    # =====================================================

    def show_rest(
        self,
        previous=(0, 0, 0)
    ):

        self.clear_screen()

        self.top_bar(
            "Rest Period",
            self.show_dashboard
        )

        token = self.screen_token

        # Previous set stats
        correct, intermediate, wrong = previous
        set_total = correct + intermediate + wrong
        set_score = (
            round(((correct + 0.5 * intermediate) / set_total) * 100)
            if set_total > 0
            else 0
        )

        # Cumulative workout stats so far
        workout_correct = self.workout.get("correct", 0)
        workout_intermediate = self.workout.get("intermediate", 0)
        workout_wrong = self.workout.get("wrong", 0)
        workout_reps_done = (
            workout_correct
            + workout_intermediate
            + workout_wrong
        )
        workout_target_reps = (
            int(self.workout["sets"]) * int(self.workout["reps"])
        )
        workout_score = (
            round(
                ((workout_correct + 0.5 * workout_intermediate) / workout_reps_done)
                * 100
            )
            if workout_reps_done > 0
            else 0
        )

        initial_rest = max(1, int(self.workout["rest"]))
        timer_state = {
            "remaining": initial_rest,
            "total": initial_rest
        }

        rest_card = self.card(self)
        rest_card.configure(
            width=760,
            height=610
        )
        rest_card.pack(
            expand=True,
            pady=(0, 15)
        )
        rest_card.pack_propagate(False)

        ctk.CTkLabel(
            rest_card,
            text="REST & RECOVER",
            font=("Arial", 26, "bold"),
            text_color=MINT
        ).pack(
            pady=(22, 4)
        )

        up_next_text = (
            f"Up Next: Set {self.workout['current_set']} of {self.workout['sets']}  •  "
            f"{self.workout['exercise']} ({self.workout['weight']} × {self.workout['reps']} reps)"
        )
        ctk.CTkLabel(
            rest_card,
            text=up_next_text,
            text_color=WHITE,
            font=("Arial", 14, "bold")
        ).pack(
            pady=(0, 10)
        )

        timer_label = ctk.CTkLabel(
            rest_card,
            text=str(timer_state["remaining"]),
            font=("Arial", 60, "bold"),
            text_color=WHITE
        )
        timer_label.pack(
            pady=(2, 0)
        )

        subtitle_label = ctk.CTkLabel(
            rest_card,
            text="seconds remaining",
            font=("Arial", 13),
            text_color=GRAY
        )
        subtitle_label.pack(
            pady=(0, 10)
        )

        progress_bar = ctk.CTkProgressBar(
            rest_card,
            width=440,
            height=12,
            corner_radius=6,
            fg_color=CARD_LIGHT,
            progress_color=GREEN
        )
        progress_bar.set(1.0)
        progress_bar.pack(
            pady=(0, 18)
        )

        # Previous Set Color-Coded Breakdown
        ctk.CTkLabel(
            rest_card,
            text=f"PREVIOUS SET SUMMARY  •  SET FORM SCORE: {set_score}%",
            font=("Arial", 11, "bold"),
            text_color=GRAY
        ).pack(
            pady=(0, 6)
        )

        stats_row = ctk.CTkFrame(
            rest_card,
            fg_color="transparent"
        )
        stats_row.pack(
            pady=(0, 14)
        )

        stat_items = [
            ("CORRECT", correct, SUCCESS, "#183A2D"),
            ("INTERMEDIATE", intermediate, ORANGE, "#3D311C"),
            ("WRONG", wrong, RED, "#3D1F23")
        ]

        for label_text, count_val, accent_color, box_bg in stat_items:
            stat_box = ctk.CTkFrame(
                stats_row,
                width=145,
                height=68,
                corner_radius=12,
                fg_color=box_bg,
                border_width=1,
                border_color=BORDER
            )
            stat_box.pack(side="left", padx=8)
            stat_box.pack_propagate(False)

            ctk.CTkLabel(
                stat_box,
                text=str(count_val),
                font=("Arial", 21, "bold"),
                text_color=accent_color
            ).pack(pady=(9, 0))

            ctk.CTkLabel(
                stat_box,
                text=label_text,
                font=("Arial", 10, "bold"),
                text_color=WHITE
            ).pack(pady=(0, 7))

        # Total Workout Progress Banner
        workout_banner = ctk.CTkFrame(
            rest_card,
            width=468,
            height=64,
            corner_radius=12,
            fg_color=CARD_LIGHT,
            border_width=1,
            border_color=BORDER
        )
        workout_banner.pack(
            pady=(0, 18)
        )
        workout_banner.pack_propagate(False)

        ctk.CTkLabel(
            workout_banner,
            text=(
                f"TOTAL WORKOUT SO FAR  •  "
                f"REPS: {workout_reps_done} / {workout_target_reps}  •  "
                f"OVERALL SCORE: {workout_score}%"
            ),
            font=("Arial", 12, "bold"),
            text_color=MINT
        ).pack(pady=(10, 2))

        ctk.CTkLabel(
            workout_banner,
            text=(
                f"Total Correct: {workout_correct}   |   "
                f"Total Intermediate: {workout_intermediate}   |   "
                f"Total Wrong: {workout_wrong}"
            ),
            font=("Arial", 11),
            text_color=GRAY
        ).pack(pady=(0, 8))

        # Action Controls (-15s, Skip Rest, +15s)
        controls_row = ctk.CTkFrame(
            rest_card,
            fg_color="transparent"
        )
        controls_row.pack()

        def render_timer():
            if (
                not timer_label.winfo_exists()
                or not subtitle_label.winfo_exists()
                or not progress_bar.winfo_exists()
            ):
                return

            rem = timer_state["remaining"]
            tot = max(1, timer_state["total"])
            timer_label.configure(text=str(rem))
            progress_bar.set(max(0.0, min(1.0, rem / tot)))

            if rem <= 5:
                timer_label.configure(text_color=ORANGE)
                subtitle_label.configure(
                    text="Get ready for your next set!",
                    text_color=ORANGE
                )
                progress_bar.configure(progress_color=ORANGE)
            else:
                timer_label.configure(text_color=WHITE)
                subtitle_label.configure(
                    text="seconds remaining",
                    text_color=GRAY
                )
                progress_bar.configure(progress_color=GREEN)

        def adjust_time(delta):
            if token != self.screen_token:
                return

            timer_state["remaining"] += delta
            if timer_state["remaining"] > timer_state["total"]:
                timer_state["total"] = timer_state["remaining"]

            if timer_state["remaining"] <= 0:
                self.show_active_workout()
                return

            render_timer()

        minus_btn = ctk.CTkButton(
            controls_row,
            text="-15s",
            command=lambda: adjust_time(-15),
            width=95,
            height=46,
            corner_radius=12,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            text_color=MINT,
            font=("Arial", 14, "bold")
        )
        minus_btn.pack(side="left", padx=8)

        self.button(
            controls_row,
            "SKIP REST",
            self.show_active_workout,
            width=210
        ).pack(side="left", padx=8)

        plus_btn = ctk.CTkButton(
            controls_row,
            text="+15s",
            command=lambda: adjust_time(15),
            width=95,
            height=46,
            corner_radius=12,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            text_color=MINT,
            font=("Arial", 14, "bold")
        )
        plus_btn.pack(side="left", padx=8)

        def tick():
            if token != self.screen_token:
                return

            if timer_state["remaining"] <= 0:
                self.show_active_workout()
                return

            render_timer()
            timer_state["remaining"] -= 1

            self.after(1000, tick)

        tick()


    # =====================================================
    # WORKOUT FINISHED
    # =====================================================

    def finish_workout(self, ended_early=False):
        self.stop_pose_tracking(update_ui=False)

        correct = self.workout.get("correct", 0)
        intermediate = self.workout.get("intermediate", 0)
        wrong = self.workout.get("wrong", 0)
        total_done = correct + intermediate + wrong
        planned_reps = self.workout["sets"] * self.workout["reps"]
        sets_skipped = self.workout.get("sets_skipped", 0)
        duration_seconds = max(
            1,
            int(time.time() - self.workout.get("start_time", time.time()))
        )

        is_full_completion = (
            not ended_early
            and sets_skipped == 0
            and total_done >= planned_reps
        )

        self.workout["ended_early"] = ended_early
        self.workout["sets_skipped"] = sets_skipped
        self.workout["duration_seconds"] = duration_seconds
        self.workout["completed"] = is_full_completion

        self.save_current_rep()

        record = next(
            (
                item for item in self.history
                if item.get("session_id") == self.workout.get("session_id")
            ),
            None
        )

        if record is not None:
            record["completed"] = is_full_completion
            record["ended_early"] = ended_early
            record["sets_skipped"] = sets_skipped
            record["duration_seconds"] = duration_seconds
            self.save_exercise_history()

        self.show_workout_completed()

    # =====================================================
    # PROGRESS & TRENDS CHARTS
    # =====================================================

    def show_progress_trends(self):
        self.clear_screen()

        self.top_bar(
            "Progress & Trends",
            self.show_dashboard
        )

        # Filter & Metric Controls Bar
        controls = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        controls.pack(
            fill="x",
            padx=50,
            pady=(6, 10)
        )

        ctk.CTkLabel(
            controls,
            text="Exercise:",
            font=("Arial", 12, "bold"),
            text_color=GRAY
        ).pack(side="left", padx=(0, 8))

        self.trends_exercise_menu = ctk.CTkOptionMenu(
            controls,
            values=[
                "All Exercises",
                "Bicep Curl",
                "Shoulder Press",
                "Lateral Raise"
            ],
            command=lambda _: self.render_progress_chart(),
            width=165,
            height=38,
            corner_radius=8,
            fg_color=CARD_LIGHT,
            button_color=GREEN,
            button_hover_color=GREEN_HOVER,
            dropdown_fg_color=CARD,
            dropdown_hover_color=CARD_LIGHT,
            text_color=WHITE,
            font=("Arial", 12, "bold")
        )
        self.trends_exercise_menu.set("All Exercises")
        self.trends_exercise_menu.pack(side="left", padx=(0, 18))

        ctk.CTkLabel(
            controls,
            text="Chart Metric:",
            font=("Arial", 12, "bold"),
            text_color=GRAY
        ).pack(side="left", padx=(0, 8))

        self.trends_metric_selector = ctk.CTkSegmentedButton(
            controls,
            values=[
                "Form Score (%)",
                "Session Volume (lb)",
                "Rep Breakdown"
            ],
            command=lambda _: self.render_progress_chart(),
            height=38,
            fg_color=CARD_LIGHT,
            selected_color=GREEN,
            selected_hover_color=GREEN_HOVER,
            unselected_color=CARD_LIGHT,
            unselected_hover_color="#29342F",
            text_color=WHITE,
            font=("Arial", 12, "bold")
        )
        self.trends_metric_selector.set("Form Score (%)")
        self.trends_metric_selector.pack(side="left")

        # Summary KPI Strip for Selected Exercise
        self.trends_summary_row = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        self.trends_summary_row.pack(
            fill="x",
            padx=50,
            pady=(0, 12)
        )

        # Chart Card
        chart_card = self.card(self)
        chart_card.pack(
            fill="both",
            expand=True,
            padx=50,
            pady=(0, 26)
        )

        chart_header = ctk.CTkFrame(
            chart_card,
            fg_color="transparent"
        )
        chart_header.pack(
            fill="x",
            padx=24,
            pady=(16, 4)
        )

        self.trends_chart_title = ctk.CTkLabel(
            chart_header,
            text="FORM SCORE PROGRESSION",
            font=("Arial", 15, "bold"),
            text_color=WHITE
        )
        self.trends_chart_title.pack(side="left")

        self.trends_hover_label = ctk.CTkLabel(
            chart_header,
            text="Hover over any point or bar to inspect session details.",
            font=("Arial", 12, "bold"),
            text_color=MINT
        )
        self.trends_hover_label.pack(side="right")

        self.trends_canvas = ctk.CTkCanvas(
            chart_card,
            bg=CARD,
            highlightthickness=0
        )
        self.trends_canvas.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=(4, 18)
        )

        self.trends_canvas.bind(
            "<Configure>",
            lambda _event: self.render_progress_chart()
        )

        self.after(30, self.render_progress_chart)

    def render_progress_chart(self):
        if (
            getattr(self, "trends_canvas", None) is None
            or not self.trends_canvas.winfo_exists()
        ):
            return

        exercise_filter = (
            self.trends_exercise_menu.get()
            if getattr(self, "trends_exercise_menu", None) is not None
            else "All Exercises"
        )
        metric_mode = (
            self.trends_metric_selector.get()
            if getattr(self, "trends_metric_selector", None) is not None
            else "Form Score (%)"
        )

        records = [
            w for w in self.history
            if w.get("username") == self.current_user
            and (
                exercise_filter == "All Exercises"
                or w.get("exercise") == exercise_filter
            )
        ]

        # Build normalized session series (chronological order, up to last 20 sessions)
        series = []
        for idx, w in enumerate(records[-20:], start=1):
            c = int(w.get("correct", 0))
            i = int(w.get("intermediate", 0))
            wr = int(w.get("wrong", 0))
            tot = c + i + wr

            score = (
                round(((c + 0.5 * i) / tot) * 100, 1)
                if tot > 0
                else 0.0
            )

            parts = str(w.get("weight", "0 lb")).split()
            try:
                raw_wt = float(parts[0])
            except (ValueError, IndexError):
                raw_wt = 0.0
            unit = parts[1].lower() if len(parts) > 1 else "lb"
            wt_lb = raw_wt * 2.20462 if unit == "kg" else raw_wt
            vol_lb = round(wt_lb * tot, 1)

            series.append({
                "index": idx,
                "date": str(w.get("date", "")),
                "exercise": str(w.get("exercise", "")),
                "weight": str(w.get("weight", "0 lb")),
                "correct": c,
                "intermediate": i,
                "wrong": wr,
                "total_reps": tot,
                "score": score,
                "volume_lb": vol_lb
            })

        # Update top KPI summary cards
        for child in self.trends_summary_row.winfo_children():
            child.destroy()

        if series:
            avg_score = round(
                sum(s["score"] for s in series) / len(series),
                1
            )
            total_vol = round(sum(s["volume_lb"] for s in series))
            total_logged_reps = sum(s["total_reps"] for s in series)
            delta_score = (
                round(series[-1]["score"] - series[0]["score"], 1)
                if len(series) >= 2
                else 0.0
            )
            delta_prefix = "+" if delta_score > 0 else ""
            delta_color = (
                SUCCESS if delta_score > 0
                else (RED if delta_score < 0 else GRAY)
            )
        else:
            avg_score = 0
            total_vol = 0
            total_logged_reps = 0
            delta_score = 0.0
            delta_prefix = ""
            delta_color = GRAY

        summary_items = [
            (
                "SESSIONS ANALYZED",
                str(len(series)),
                exercise_filter,
                WHITE
            ),
            (
                "AVG FORM SCORE",
                f"{avg_score}%" if series else "--",
                f"Trend: {delta_prefix}{delta_score}%" if len(series) >= 2 else "Need 2+ sessions for trend",
                delta_color if len(series) >= 2 else MINT
            ),
            (
                "CUMULATIVE VOLUME",
                f"{total_vol:,} lb" if series else "--",
                f"{total_logged_reps} total reps",
                SUCCESS
            )
        ]

        for idx, (s_title, s_val, s_sub, s_color) in enumerate(summary_items):
            s_card = self.card(self.trends_summary_row)
            s_card.pack(
                side="left",
                fill="x",
                expand=True,
                padx=(0 if idx == 0 else 8, 0 if idx == 2 else 8)
            )
            ctk.CTkLabel(
                s_card,
                text=s_title,
                font=("Arial", 10, "bold"),
                text_color=GRAY
            ).pack(anchor="w", padx=18, pady=(10, 2))
            ctk.CTkLabel(
                s_card,
                text=s_val,
                font=("Arial", 22, "bold"),
                text_color=s_color
            ).pack(anchor="w", padx=18)
            ctk.CTkLabel(
                s_card,
                text=s_sub,
                font=("Arial", 11),
                text_color=GRAY
            ).pack(anchor="w", padx=18, pady=(1, 10))

        # Render Chart on CTkCanvas
        canvas = self.trends_canvas
        canvas.delete("all")
        self.update_idletasks()

        w_px = max(400, canvas.winfo_width())
        h_px = max(260, canvas.winfo_height())

        if not series:
            self.trends_chart_title.configure(
                text=f"{metric_mode.upper()}  •  NO DATA"
            )
            canvas.create_text(
                w_px // 2,
                h_px // 2,
                text=(
                    f"No workouts logged for {exercise_filter} yet.\n"
                    "Complete a workout to visualize your progress trends!"
                ),
                fill=GRAY,
                font=("Arial", 14, "bold"),
                justify="center"
            )
            return

        pad_left = 68
        pad_right = 34
        pad_top = 28
        pad_bottom = 48
        plot_w = max(100, w_px - pad_left - pad_right)
        plot_h = max(100, h_px - pad_top - pad_bottom)

        # Determine Y-axis scale and title
        if metric_mode == "Form Score (%)":
            self.trends_chart_title.configure(
                text=f"FORM SCORE TREND (%)  •  {exercise_filter.upper()}"
            )
            y_max = 100.0
            y_ticks = [0, 25, 50, 75, 100]
            y_suffix = "%"
        elif metric_mode == "Session Volume (lb)":
            self.trends_chart_title.configure(
                text=f"SESSION VOLUME (LB)  •  {exercise_filter.upper()}"
            )
            raw_max = max((s["volume_lb"] for s in series), default=10.0)
            y_max = max(10.0, math.ceil(raw_max * 1.15 / 10.0) * 10.0)
            step = y_max / 4.0
            y_ticks = [round(step * k) for k in range(5)]
            y_suffix = ""
        else:
            self.trends_chart_title.configure(
                text=f"REP QUALITY BREAKDOWN  •  {exercise_filter.upper()}"
            )
            raw_max = max((s["total_reps"] for s in series), default=5)
            y_max = max(5.0, float(math.ceil(raw_max * 1.15)))
            step = y_max / 4.0
            y_ticks = [round(step * k) for k in range(5)]
            y_suffix = ""

        # Draw Horizontal Gridlines & Y-Axis Labels
        for tick_val in y_ticks:
            ratio = tick_val / y_max if y_max > 0 else 0
            y_pos = pad_top + plot_h - (ratio * plot_h)

            canvas.create_line(
                pad_left,
                y_pos,
                pad_left + plot_w,
                y_pos,
                fill=BORDER,
                dash=(3, 3)
            )
            canvas.create_text(
                pad_left - 10,
                y_pos,
                text=f"{int(tick_val)}{y_suffix}",
                fill=GRAY,
                font=("Arial", 10, "bold"),
                anchor="e"
            )

        # Draw Axes
        canvas.create_line(
            pad_left,
            pad_top,
            pad_left,
            pad_top + plot_h,
            fill="#3B4D45",
            width=2
        )
        canvas.create_line(
            pad_left,
            pad_top + plot_h,
            pad_left + plot_w,
            pad_top + plot_h,
            fill="#3B4D45",
            width=2
        )

        n = len(series)

        def get_x(i_idx):
            if n == 1:
                return pad_left + plot_w / 2.0
            return pad_left + (i_idx / (n - 1)) * plot_w

        def bind_hover(tag_name, info_text):
            canvas.tag_bind(
                tag_name,
                "<Enter>",
                lambda _e, msg=info_text: self.trends_hover_label.configure(
                    text=msg,
                    text_color=SUCCESS
                )
            )
            canvas.tag_bind(
                tag_name,
                "<Leave>",
                lambda _e: self.trends_hover_label.configure(
                    text="Hover over any point or bar to inspect session details.",
                    text_color=MINT
                )
            )

        # Mode A: Stacked Bar Chart for Rep Breakdown
        if metric_mode == "Rep Breakdown":
            slot_w = plot_w / max(1, n)
            bar_w = max(14, min(46, slot_w * 0.56))

            # Legend at top right of plot
            legend_items = [
                ("Correct", SUCCESS),
                ("Intermediate", ORANGE),
                ("Wrong", RED)
            ]
            lx = pad_left + plot_w - 255
            for lbl, col in legend_items:
                canvas.create_rectangle(
                    lx,
                    pad_top - 18,
                    lx + 12,
                    pad_top - 6,
                    fill=col,
                    outline=""
                )
                canvas.create_text(
                    lx + 18,
                    pad_top - 12,
                    text=lbl,
                    fill=WHITE,
                    font=("Arial", 10, "bold"),
                    anchor="w"
                )
                lx += 88

            for idx, s in enumerate(series):
                cx = pad_left + (idx + 0.5) * slot_w
                x1 = cx - bar_w / 2.0
                x2 = cx + bar_w / 2.0
                y_cursor = pad_top + plot_h
                tag = f"bar_{idx}"

                segments = [
                    (s["correct"], SUCCESS),
                    (s["intermediate"], ORANGE),
                    (s["wrong"], RED)
                ]
                for count_val, seg_color in segments:
                    if count_val <= 0:
                        continue
                    seg_h = (count_val / y_max) * plot_h
                    canvas.create_rectangle(
                        x1,
                        y_cursor - seg_h,
                        x2,
                        y_cursor,
                        fill=seg_color,
                        outline=BG,
                        width=1,
                        tags=(tag,)
                    )
                    y_cursor -= seg_h

                # Invisible full-column hit target so hovering anywhere on the bar triggers tooltip
                canvas.create_rectangle(
                    x1,
                    pad_top,
                    x2,
                    pad_top + plot_h,
                    fill="",
                    outline="",
                    tags=(tag,)
                )

                short_date = s["date"][:5] if len(s["date"]) >= 5 else f"#{s['index']}"
                canvas.create_text(
                    cx,
                    pad_top + plot_h + 18,
                    text=short_date,
                    fill=GRAY,
                    font=("Arial", 10)
                )

                hover_txt = (
                    f"{s['date']} • {s['exercise']} ({s['weight']}): "
                    f"{s['correct']} Correct, {s['intermediate']} Mid, {s['wrong']} Wrong "
                    f"({s['score']}%)"
                )
                bind_hover(tag, hover_txt)

        # Mode B: Line + Area Trend Chart for Form Score or Session Volume
        else:
            coords = []
            for idx, s in enumerate(series):
                val = (
                    s["score"]
                    if metric_mode == "Form Score (%)"
                    else s["volume_lb"]
                )
                x_pos = get_x(idx)
                y_pos = pad_top + plot_h - ((val / y_max) * plot_h)
                coords.append((x_pos, y_pos, s, val))

            # Shaded area under curve
            if len(coords) >= 2:
                poly_pts = [pad_left, pad_top + plot_h]
                for x_p, y_p, _, _ in coords:
                    poly_pts.extend([x_p, y_p])
                poly_pts.extend([coords[-1][0], pad_top + plot_h])
                canvas.create_polygon(
                    poly_pts,
                    fill="#162922",
                    outline=""
                )

                line_pts = []
                for x_p, y_p, _, _ in coords:
                    line_pts.extend([x_p, y_p])
                canvas.create_line(
                    line_pts,
                    fill=SUCCESS,
                    width=3,
                    smooth=False
                )

            # Data point markers + X-axis date labels + Hover targets
            label_step = max(1, n // 8)
            for idx, (x_p, y_p, s, val) in enumerate(coords):
                tag = f"pt_{idx}"

                canvas.create_oval(
                    x_p - 6,
                    y_p - 6,
                    x_p + 6,
                    y_p + 6,
                    fill=MINT,
                    outline=BG,
                    width=2,
                    tags=(tag,)
                )
                # Larger transparent hit circle for easy hovering
                canvas.create_oval(
                    x_p - 14,
                    y_p - 14,
                    x_p + 14,
                    y_p + 14,
                    fill="",
                    outline="",
                    tags=(tag,)
                )

                if idx % label_step == 0 or idx == n - 1:
                    short_date = (
                        s["date"][:5]
                        if len(s["date"]) >= 5
                        else f"#{s['index']}"
                    )
                    canvas.create_text(
                        x_p,
                        pad_top + plot_h + 18,
                        text=short_date,
                        fill=GRAY,
                        font=("Arial", 10)
                    )

                metric_str = (
                    f"{val}% Form Score"
                    if metric_mode == "Form Score (%)"
                    else f"{val} lb Volume"
                )
                hover_txt = (
                    f"{s['date']} • {s['exercise']} ({s['weight']}): "
                    f"{metric_str} ({s['total_reps']} reps)"
                )
                bind_hover(tag, hover_txt)

    # =====================================================
    # SAVED ROUTINES / PRESETS
    # =====================================================

    def show_routines(self):
        self.clear_screen()

        self.top_bar(
            "Saved Workout Routines",
            self.show_dashboard
        )

        self.routines_message = ctk.CTkLabel(
            self,
            text="",
            font=("Arial", 13, "bold"),
            text_color=MINT
        )
        self.routines_message.pack(pady=(2, 4))

        scroll = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent"
        )
        scroll.pack(
            fill="both",
            expand=True,
            padx=50,
            pady=(6, 25)
        )

        user_routines = [
            routine for routine in self.routines
            if routine.get("username") == self.current_user
        ]

        if not user_routines:
            empty_card = self.card(scroll)
            empty_card.pack(fill="x", pady=20)

            ctk.CTkLabel(
                empty_card,
                text="NO SAVED ROUTINES YET",
                font=("Arial", 18, "bold"),
                text_color=WHITE
            ).pack(pady=(28, 6))

            ctk.CTkLabel(
                empty_card,
                text=(
                    "Configure any exercise on the Dashboard and click SAVE PRESET\n"
                    "to store reusable weight, set, rep, and rest templates here."
                ),
                font=("Arial", 13),
                text_color=GRAY,
                justify="center"
            ).pack(pady=(0, 20))

            self.button(
                empty_card,
                "GO TO DASHBOARD",
                self.show_dashboard,
                width=220,
                color=GREEN
            ).pack(pady=(0, 28))
            return

        for routine in reversed(user_routines):
            r_card = self.card(scroll)
            r_card.pack(
                fill="x",
                pady=8
            )

            left = ctk.CTkFrame(
                r_card,
                fg_color="transparent"
            )
            left.pack(
                side="left",
                padx=22,
                pady=16
            )

            title_row = ctk.CTkFrame(
                left,
                fg_color="transparent"
            )
            title_row.pack(anchor="w")

            ctk.CTkLabel(
                title_row,
                text=routine["name"],
                font=("Arial", 18, "bold"),
                text_color=WHITE
            ).pack(side="left")

            ctk.CTkLabel(
                title_row,
                text=f"  {routine['exercise'].upper()}  ",
                height=24,
                corner_radius=6,
                fg_color="#183A2D",
                text_color=MINT,
                font=("Arial", 10, "bold")
            ).pack(side="left", padx=(10, 0))

            summary = (
                f"{routine['weight']}  •  "
                f"{routine['sets']} sets × {routine['reps']} reps  •  "
                f"{routine['rest']}s rest  •  "
                f"Saved {routine.get('created_at', '')}"
            )
            ctk.CTkLabel(
                left,
                text=summary,
                font=("Arial", 13),
                text_color=GRAY
            ).pack(anchor="w", pady=(5, 0))

            actions = ctk.CTkFrame(
                r_card,
                fg_color="transparent"
            )
            actions.pack(
                side="right",
                padx=20,
                pady=16
            )

            ctk.CTkButton(
                actions,
                text="EDIT",
                command=lambda r=routine: self.show_workout_setup(
                    r["exercise"],
                    preset=r
                ),
                width=82,
                height=38,
                corner_radius=10,
                fg_color=CARD_LIGHT,
                hover_color="#29342F",
                border_width=1,
                border_color=BORDER,
                text_color=WHITE,
                font=("Arial", 12, "bold")
            ).pack(side="left", padx=5)

            ctk.CTkButton(
                actions,
                text="DELETE",
                command=lambda rid=routine["id"]: self.delete_routine_preset(rid),
                width=88,
                height=38,
                corner_radius=10,
                fg_color="#3D1F23",
                hover_color="#542A30",
                text_color=RED,
                font=("Arial", 12, "bold")
            ).pack(side="left", padx=5)

            ctk.CTkButton(
                actions,
                text="START",
                command=lambda r=routine: self.launch_routine_preset(r),
                width=115,
                height=38,
                corner_radius=10,
                fg_color=GREEN,
                hover_color=GREEN_HOVER,
                text_color=WHITE,
                font=("Arial", 12, "bold")
            ).pack(side="left", padx=(5, 0))

    def launch_routine_preset(self, routine):
        self.detected_weight = routine["weight"]
        self.workout = {
            "exercise": routine["exercise"],
            "weight": routine["weight"],
            "reps": int(routine["reps"]),
            "rest": int(routine["rest"]),
            "sets": int(routine["sets"]),
            "current_rep": 0,
            "current_set": 1,
            "correct": 0,
            "intermediate": 0,
            "wrong": 0,
            "set_correct": 0,
            "set_intermediate": 0,
            "set_wrong": 0,
            "rep_feedback": [],
            "completed": False,
            "sets_skipped": 0,
            "ended_early": False,
            "start_time": time.time()
        }
        self.show_correct_form()

    def delete_routine_preset(self, routine_id):
        self.routines = [
            r for r in self.routines
            if r.get("id") != routine_id
        ]
        self.save_routines()
        self.show_routines()
        if (
            getattr(self, "routines_message", None) is not None
            and self.routines_message.winfo_exists()
        ):
            self.routines_message.configure(
                text="Deleted routine preset.",
                text_color=RED
            )
    
    # =====================================================
    # HISTORY
    # =====================================================

    def show_history(self):

        self.clear_screen()

        self.top_bar(
            "Workout History",
            self.show_dashboard
        )

        # Filter, Sort & CSV Export Toolbar
        toolbar = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        toolbar.pack(
            fill="x",
            padx=50,
            pady=(6, 4)
        )

        ctk.CTkLabel(
            toolbar,
            text="Exercise:",
            font=("Arial", 12, "bold"),
            text_color=GRAY
        ).pack(side="left", padx=(0, 6))

        self.history_exercise_menu = ctk.CTkOptionMenu(
            toolbar,
            values=[
                "All Exercises",
                "Bicep Curl",
                "Shoulder Press",
                "Lateral Raise"
            ],
            command=lambda _: self.render_history_list(),
            width=155,
            height=36,
            corner_radius=8,
            fg_color=CARD_LIGHT,
            button_color=GREEN,
            button_hover_color=GREEN_HOVER,
            dropdown_fg_color=CARD,
            dropdown_hover_color=CARD_LIGHT,
            text_color=WHITE,
            font=("Arial", 12, "bold")
        )
        self.history_exercise_menu.set(
            getattr(self, "_saved_hist_exercise", "All Exercises")
        )
        self.history_exercise_menu.pack(side="left", padx=(0, 14))

        ctk.CTkLabel(
            toolbar,
            text="Status:",
            font=("Arial", 12, "bold"),
            text_color=GRAY
        ).pack(side="left", padx=(0, 6))

        self.history_status_menu = ctk.CTkOptionMenu(
            toolbar,
            values=[
                "All Statuses",
                "Completed",
                "Ended Early",
                "Skipped / Partial"
            ],
            command=lambda _: self.render_history_list(),
            width=155,
            height=36,
            corner_radius=8,
            fg_color=CARD_LIGHT,
            button_color=GREEN,
            button_hover_color=GREEN_HOVER,
            dropdown_fg_color=CARD,
            dropdown_hover_color=CARD_LIGHT,
            text_color=WHITE,
            font=("Arial", 12, "bold")
        )
        self.history_status_menu.set(
            getattr(self, "_saved_hist_status", "All Statuses")
        )
        self.history_status_menu.pack(side="left", padx=(0, 14))

        ctk.CTkLabel(
            toolbar,
            text="Sort:",
            font=("Arial", 12, "bold"),
            text_color=GRAY
        ).pack(side="left", padx=(0, 6))

        self.history_sort_menu = ctk.CTkOptionMenu(
            toolbar,
            values=[
                "Newest First",
                "Oldest First",
                "Highest Form Score",
                "Highest Volume"
            ],
            command=lambda _: self.render_history_list(),
            width=165,
            height=36,
            corner_radius=8,
            fg_color=CARD_LIGHT,
            button_color=GREEN,
            button_hover_color=GREEN_HOVER,
            dropdown_fg_color=CARD,
            dropdown_hover_color=CARD_LIGHT,
            text_color=WHITE,
            font=("Arial", 12, "bold")
        )
        self.history_sort_menu.set(
            getattr(self, "_saved_hist_sort", "Newest First")
        )
        self.history_sort_menu.pack(side="left")

        export_csv_btn = ctk.CTkButton(
            toolbar,
            text="EXPORT CSV",
            command=self.export_history_csv,
            width=130,
            height=36,
            corner_radius=8,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            border_width=1,
            border_color=GREEN,
            text_color=MINT,
            font=("Arial", 12, "bold")
        )
        export_csv_btn.pack(side="right")

        self.history_message = ctk.CTkLabel(
            self,
            text="",
            font=("Arial", 12, "bold"),
            text_color=MINT
        )
        self.history_message.pack(pady=(2, 2))

        self.history_scroll = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent"
        )
        self.history_scroll.pack(
            fill="both",
            expand=True,
            padx=50,
            pady=(4, 25)
        )

        self.render_history_list()

    def get_filtered_sorted_history(self):
        exercise_filter = (
            self.history_exercise_menu.get()
            if getattr(self, "history_exercise_menu", None) is not None
            else "All Exercises"
        )
        status_filter = (
            self.history_status_menu.get()
            if getattr(self, "history_status_menu", None) is not None
            else "All Statuses"
        )
        sort_mode = (
            self.history_sort_menu.get()
            if getattr(self, "history_sort_menu", None) is not None
            else "Newest First"
        )

        self._saved_hist_exercise = exercise_filter
        self._saved_hist_status = status_filter
        self._saved_hist_sort = sort_mode

        user_records = [
            w for w in self.history
            if w.get("username") == self.current_user
        ]

        filtered = []
        for w in user_records:
            if (
                exercise_filter != "All Exercises"
                and w.get("exercise") != exercise_filter
            ):
                continue

            is_early = bool(w.get("ended_early", False))
            skipped = int(w.get("sets_skipped", 0))
            is_comp = bool(w.get("completed", True))

            if status_filter == "Completed" and (
                is_early or skipped > 0 or not is_comp
            ):
                continue
            elif status_filter == "Ended Early" and not is_early:
                continue
            elif status_filter == "Skipped / Partial" and (
                is_early or (skipped == 0 and is_comp)
            ):
                continue

            filtered.append(w)

        def calc_score(rec):
            c = int(rec.get("correct", 0))
            i = int(rec.get("intermediate", 0))
            wr = int(rec.get("wrong", 0))
            tot = c + i + wr
            return ((c + 0.5 * i) / tot) * 100 if tot > 0 else 0.0

        def calc_volume_lb(rec):
            c = int(rec.get("correct", 0))
            i = int(rec.get("intermediate", 0))
            wr = int(rec.get("wrong", 0))
            tot = c + i + wr
            parts = str(rec.get("weight", "0 lb")).split()
            try:
                val = float(parts[0])
            except (ValueError, IndexError):
                val = 0.0
            unit = parts[1].lower() if len(parts) > 1 else "lb"
            if unit == "kg":
                val *= 2.20462
            return val * tot

        if sort_mode == "Newest First":
            filtered = list(reversed(filtered))
        elif sort_mode == "Highest Form Score":
            filtered = sorted(
                filtered,
                key=calc_score,
                reverse=True
            )
        elif sort_mode == "Highest Volume":
            filtered = sorted(
                filtered,
                key=calc_volume_lb,
                reverse=True
            )

        return filtered

    def render_history_list(self):
        if (
            getattr(self, "history_scroll", None) is None
            or not self.history_scroll.winfo_exists()
        ):
            return

        for child in self.history_scroll.winfo_children():
            child.destroy()

        all_user_workouts = [
            w for w in self.history
            if w.get("username") == self.current_user
        ]

        if not all_user_workouts:
            ctk.CTkLabel(
                self.history_scroll,
                text="No workouts yet. Complete a workout to see your history.",
                font=("Arial", 15),
                text_color=GRAY
            ).pack(pady=40)
            return

        records = self.get_filtered_sorted_history()

        if not records:
            ctk.CTkLabel(
                self.history_scroll,
                text="No workouts match the selected filter criteria.",
                font=("Arial", 14),
                text_color=GRAY
            ).pack(pady=40)
            return

        ctk.CTkLabel(
            self.history_scroll,
            text=(
                f"Showing {len(records)} of {len(all_user_workouts)} workout(s)  •  "
                "Click any card or VIEW DETAILS for full analytics."
            ),
            font=("Arial", 12),
            text_color=GRAY
        ).pack(anchor="w", pady=(0, 8))

        for workout in records:
            history_card = self.card(self.history_scroll)
            history_card.pack(
                fill="x",
                pady=8
            )

            correct = workout.get("correct", 0)
            intermediate = workout.get("intermediate", 0)
            wrong = workout.get("wrong", 0)
            total = correct + intermediate + wrong

            if total:
                score = round(
                    ((correct + 0.5 * intermediate) / total) * 100
                )
            else:
                score = 0

            if workout.get("ended_early"):
                hist_badge = "ENDED EARLY"
                hist_badge_color = RED
            elif workout.get("sets_skipped", 0) > 0:
                hist_badge = f"{workout['sets_skipped']} SET(S) SKIPPED"
                hist_badge_color = ORANGE
            elif workout.get("completed", True):
                hist_badge = "COMPLETED"
                hist_badge_color = SUCCESS
            else:
                hist_badge = "INCOMPLETE"
                hist_badge_color = ORANGE

            hist_top = ctk.CTkFrame(
                history_card,
                fg_color="transparent"
            )
            hist_top.pack(
                fill="x",
                padx=20,
                pady=(16, 4)
            )

            title_lbl = ctk.CTkLabel(
                hist_top,
                text=workout["exercise"],
                font=("Arial", 18, "bold"),
                text_color=WHITE
            )
            title_lbl.pack(side="left")

            details_btn = ctk.CTkButton(
                hist_top,
                text="VIEW DETAILS  →",
                command=lambda w=workout: self.open_history_workout_detail(w),
                width=135,
                height=30,
                corner_radius=8,
                fg_color=CARD_LIGHT,
                hover_color="#29342F",
                border_width=1,
                border_color=BORDER,
                text_color=MINT,
                font=("Arial", 11, "bold")
            )
            details_btn.pack(side="right", padx=(12, 0))

            badge_lbl = ctk.CTkLabel(
                hist_top,
                text=hist_badge,
                font=("Arial", 11, "bold"),
                text_color=hist_badge_color
            )
            badge_lbl.pack(side="right")

            planned_reps = workout.get("sets", 1) * workout.get("reps", 1)

            details = (
                f"{workout['date']} • "
                f"{workout['weight']} • "
                f"{total}/{planned_reps} reps "
                f"({workout['sets']} sets × {workout['reps']} reps) • "
                f"{workout['rest']} sec rest • "
                f"Form Score: {score}%"
            )

            details_lbl = ctk.CTkLabel(
                history_card,
                text=details,
                text_color=GRAY,
                font=("Arial", 13)
            )
            details_lbl.pack(
                anchor="w",
                padx=20,
                pady=(0, 16)
            )

            def bind_card_click(card_widget, widgets, record):
                def on_enter(_event):
                    card_widget.configure(border_color=GREEN)

                def on_leave(_event):
                    card_widget.configure(border_color=BORDER)

                def on_click(_event):
                    self.open_history_workout_detail(record)

                for w in [card_widget] + widgets:
                    w.configure(cursor="hand2")
                    w.bind("<Enter>", on_enter)
                    w.bind("<Leave>", on_leave)
                    w.bind("<Button-1>", on_click)

            bind_card_click(
                history_card,
                [hist_top, title_lbl, badge_lbl, details_lbl],
                workout
            )

    def export_history_csv(self):
        records = self.get_filtered_sorted_history()
        if not records:
            if (
                getattr(self, "history_message", None) is not None
                and self.history_message.winfo_exists()
            ):
                self.history_message.configure(
                    text="No workout records available to export.",
                    text_color=RED
                )
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"raidertrainer_{self.current_user}_{timestamp}.csv"

        save_path = filedialog.asksaveasfilename(
            title="Export Workout History as CSV",
            defaultextension=".csv",
            initialfile=default_name,
            filetypes=[("CSV Files", "*.csv")]
        )
        if not save_path:
            return

        try:
            with open(save_path, "w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow([
                    "Date",
                    "Username",
                    "Exercise",
                    "Weight",
                    "Sets",
                    "Target Reps / Set",
                    "Rest (s)",
                    "Correct Reps",
                    "Intermediate Reps",
                    "Wrong Reps",
                    "Total Reps Completed",
                    "Form Score (%)",
                    "Duration (s)",
                    "Status"
                ])

                for w in records:
                    c = int(w.get("correct", 0))
                    i = int(w.get("intermediate", 0))
                    wr = int(w.get("wrong", 0))
                    tot = c + i + wr
                    score = (
                        round(((c + 0.5 * i) / tot) * 100)
                        if tot > 0
                        else 0
                    )

                    if w.get("ended_early"):
                        status_txt = "Ended Early"
                    elif int(w.get("sets_skipped", 0)) > 0:
                        status_txt = f"{w['sets_skipped']} Set(s) Skipped"
                    elif w.get("completed", True):
                        status_txt = "Completed"
                    else:
                        status_txt = "Incomplete"

                    writer.writerow([
                        w.get("date", ""),
                        w.get("username", ""),
                        w.get("exercise", ""),
                        w.get("weight", ""),
                        w.get("sets", 1),
                        w.get("reps", 1),
                        w.get("rest", 30),
                        c,
                        i,
                        wr,
                        tot,
                        score,
                        w.get("duration_seconds", 0),
                        status_txt
                    ])

            if (
                getattr(self, "history_message", None) is not None
                and self.history_message.winfo_exists()
            ):
                self.history_message.configure(
                    text=f"Exported {len(records)} workout(s) to {Path(save_path).name}.",
                    text_color=SUCCESS
                )
        except OSError as error:
            if (
                getattr(self, "history_message", None) is not None
                and self.history_message.winfo_exists()
            ):
                self.history_message.configure(
                    text=f"CSV export failed: {error}",
                    text_color=RED
                )

    def open_history_workout_detail(self, workout_record):
        self.workout = self.normalize_workout_record(workout_record)
        self.show_workout_completed(back_command=self.show_history)


    # =====================================================
    # ADMIN DASHBOARD
    # =====================================================

    def show_admin(self):

        self.clear_screen()

        self.delete_confirm_target = None

        top = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        top.pack(
            fill="x",
            padx=45,
            pady=(26, 12)
        )

        title_col = ctk.CTkFrame(
            top,
            fg_color="transparent"
        )
        title_col.pack(side="left")

        ctk.CTkLabel(
            title_col,
            text="ADMIN DASHBOARD",
            font=("Arial", 28, "bold"),
            text_color=WHITE
        ).pack(anchor="w")

        ctk.CTkLabel(
            title_col,
            text=f"Signed in as {self.current_user}  •  Manage users, roles, security & backups",
            font=("Arial", 13),
            text_color=GRAY
        ).pack(anchor="w", pady=(2, 0))

        ctk.CTkButton(
            top,
            text="Log Out",
            command=self.logout,
            width=100,
            height=38,
            corner_radius=10,
            fg_color="#3D1F23",
            hover_color="#542A30",
            text_color=RED,
            font=("Arial", 12, "bold")
        ).pack(side="right")

        ctk.CTkButton(
            top,
            text="Audit Log",
            command=self.open_audit_log_modal,
            width=115,
            height=38,
            corner_radius=10,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            border_width=1,
            border_color=BORDER,
            text_color=WHITE,
            font=("Arial", 12, "bold")
        ).pack(side="right", padx=(0, 8))

        ctk.CTkButton(
            top,
            text="Restore Backup",
            command=self.restore_app_data,
            width=130,
            height=38,
            corner_radius=10,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            border_width=1,
            border_color=BORDER,
            text_color=ORANGE,
            font=("Arial", 12, "bold")
        ).pack(side="right", padx=(0, 8))

        ctk.CTkButton(
            top,
            text="Export Backup",
            command=self.backup_app_data,
            width=130,
            height=38,
            corner_radius=10,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            border_width=1,
            border_color=BORDER,
            text_color=MINT,
            font=("Arial", 12, "bold")
        ).pack(side="right", padx=(0, 8))

        ctk.CTkButton(
            top,
            text="+ New User",
            command=self.open_create_user_modal,
            width=120,
            height=38,
            corner_radius=10,
            fg_color=GREEN,
            hover_color=GREEN_HOVER,
            text_color=WHITE,
            font=("Arial", 12, "bold")
        ).pack(side="right", padx=(0, 8))

        # Summary KPI Strip
        total_accounts = len(self.users)
        admin_count = sum(
            1 for u in self.users.values() if u.get("role") == "admin"
        )
        locked_count = sum(
            1 for u in self.users.values() if u.get("locked", False)
        )
        reset_pending_count = sum(
            1 for u in self.users.values() if u.get("must_change_password", False)
        )

        kpi_bar = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        kpi_bar.pack(
            fill="x",
            padx=45,
            pady=(0, 12)
        )

        admin_kpis = [
            ("TOTAL ACCOUNTS", str(total_accounts), WHITE),
            ("ADMINISTRATORS", str(admin_count), MINT),
            ("LOCKED ACCOUNTS", str(locked_count), RED if locked_count else GRAY),
            ("RESET PENDING", str(reset_pending_count), ORANGE if reset_pending_count else GRAY)
        ]

        for idx, (k_title, k_val, k_color) in enumerate(admin_kpis):
            k_card = self.card(kpi_bar)
            k_card.pack(
                side="left",
                fill="x",
                expand=True,
                padx=(0 if idx == 0 else 6, 0 if idx == 3 else 6)
            )
            ctk.CTkLabel(
                k_card,
                text=k_title,
                font=("Arial", 10, "bold"),
                text_color=GRAY
            ).pack(anchor="w", padx=16, pady=(10, 2))
            ctk.CTkLabel(
                k_card,
                text=k_val,
                font=("Arial", 22, "bold"),
                text_color=k_color
            ).pack(anchor="w", padx=16, pady=(0, 10))

        # Search & Filter Controls
        filter_bar = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        filter_bar.pack(
            fill="x",
            padx=45,
            pady=(0, 8)
        )

        self.admin_search_var = ctk.StringVar(
            value=getattr(self, "_saved_admin_search", "")
        )
        search_entry = ctk.CTkEntry(
            filter_bar,
            textvariable=self.admin_search_var,
            placeholder_text="Search username...",
            width=280,
            height=38,
            corner_radius=10,
            fg_color=CARD_LIGHT,
            border_color=BORDER,
            text_color=WHITE
        )
        search_entry.pack(side="left", padx=(0, 12))

        self.admin_filter_selector = ctk.CTkSegmentedButton(
            filter_bar,
            values=["All", "Active", "Locked", "Reset Pending", "Admins"],
            height=38,
            fg_color=CARD_LIGHT,
            selected_color=GREEN,
            selected_hover_color=GREEN_HOVER,
            unselected_color=CARD_LIGHT,
            unselected_hover_color="#29342F",
            text_color=WHITE,
            command=lambda _: self.render_admin_user_list()
        )
        self.admin_filter_selector.set(
            getattr(self, "_saved_admin_filter", "All")
        )
        self.admin_filter_selector.pack(side="left")

        self.admin_message = ctk.CTkLabel(
            self,
            text="",
            font=("Arial", 13, "bold"),
            text_color=MINT
        )
        self.admin_message.pack(pady=(2, 4))

        self.admin_scroll = ctk.CTkScrollableFrame(
            self,
            fg_color="transparent"
        )
        self.admin_scroll.pack(
            fill="both",
            expand=True,
            padx=45,
            pady=(4, 20)
        )

        self.admin_search_var.trace_add(
            "write",
            lambda *_: self.render_admin_user_list()
        )

        self.render_admin_user_list()

    def render_admin_user_list(self):
        if (
            getattr(self, "admin_scroll", None) is None
            or not self.admin_scroll.winfo_exists()
        ):
            return

        for child in self.admin_scroll.winfo_children():
            child.destroy()

        query = self.admin_search_var.get().strip().lower()
        active_filter = self.admin_filter_selector.get()
        self._saved_admin_search = query
        self._saved_admin_filter = active_filter

        # Count workouts per user
        workout_counts = {}
        for item in self.history:
            uname = item.get("username")
            workout_counts[uname] = workout_counts.get(uname, 0) + 1

        matched = 0
        for username in sorted(self.users.keys()):
            user = self.users[username]
            role = user.get("role", "user")
            is_locked = user.get("locked", False)
            must_change = user.get("must_change_password", False)

            if query and query not in username.lower():
                continue

            if active_filter == "Active" and (is_locked or role == "admin"):
                continue
            elif active_filter == "Locked" and not is_locked:
                continue
            elif active_filter == "Reset Pending" and not must_change:
                continue
            elif active_filter == "Admins" and role != "admin":
                continue

            matched += 1

            user_card = self.card(self.admin_scroll)
            user_card.pack(
                fill="x",
                pady=6
            )

            left = ctk.CTkFrame(
                user_card,
                fg_color="transparent"
            )
            left.pack(
                side="left",
                padx=20,
                pady=14
            )

            name_row = ctk.CTkFrame(left, fg_color="transparent")
            name_row.pack(anchor="w")

            ctk.CTkLabel(
                name_row,
                text=username,
                font=("Arial", 17, "bold"),
                text_color=WHITE
            ).pack(side="left")

            role_bg = "#183A2D" if role == "admin" else CARD_LIGHT
            role_fg = MINT if role == "admin" else GRAY
            ctk.CTkLabel(
                name_row,
                text=f"  {role.upper()}  ",
                height=22,
                corner_radius=6,
                fg_color=role_bg,
                text_color=role_fg,
                font=("Arial", 10, "bold")
            ).pack(side="left", padx=(10, 0))

            if username == self.current_user:
                ctk.CTkLabel(
                    name_row,
                    text="  YOU  ",
                    height=22,
                    corner_radius=6,
                    fg_color="#29342F",
                    text_color=SUCCESS,
                    font=("Arial", 10, "bold")
                ).pack(side="left", padx=(6, 0))

            if is_locked:
                status_txt = "LOCKED"
                status_color = RED
            elif must_change:
                status_txt = "PASSWORD RESET REQUIRED"
                status_color = ORANGE
            else:
                status_txt = "ACTIVE"
                status_color = SUCCESS

            w_count = workout_counts.get(username, 0)
            ctk.CTkLabel(
                left,
                text=f"{status_txt}  •  {w_count} workout(s) logged",
                font=("Arial", 12, "bold"),
                text_color=status_color
            ).pack(anchor="w", pady=(4, 0))

            buttons = ctk.CTkFrame(
                user_card,
                fg_color="transparent"
            )
            buttons.pack(
                side="right",
                padx=18,
                pady=14
            )

            if is_locked:
                ctk.CTkButton(
                    buttons,
                    text="UNLOCK",
                    command=lambda u=username: self.unlock_user(u),
                    width=92,
                    height=36,
                    corner_radius=8,
                    fg_color=GREEN,
                    hover_color=GREEN_HOVER,
                    text_color=WHITE,
                    font=("Arial", 11, "bold")
                ).pack(side="left", padx=4)

            if username != self.current_user:
                role_btn_text = "DEMOTE" if role == "admin" else "MAKE ADMIN"
                ctk.CTkButton(
                    buttons,
                    text=role_btn_text,
                    command=lambda u=username: self.toggle_user_role(u),
                    width=108,
                    height=36,
                    corner_radius=8,
                    fg_color=CARD_LIGHT,
                    hover_color="#29342F",
                    border_width=1,
                    border_color=BORDER,
                    text_color=WHITE,
                    font=("Arial", 11, "bold")
                ).pack(side="left", padx=4)

                ctk.CTkButton(
                    buttons,
                    text="RESET PW",
                    command=lambda u=username: self.new_admin_password(u),
                    width=96,
                    height=36,
                    corner_radius=8,
                    fg_color=CARD_LIGHT,
                    hover_color="#29342F",
                    border_width=1,
                    border_color=BORDER,
                    text_color=MINT,
                    font=("Arial", 11, "bold")
                ).pack(side="left", padx=4)

                is_confirming = (
                    getattr(self, "delete_confirm_target", None) == username
                )
                ctk.CTkButton(
                    buttons,
                    text="CONFIRM?" if is_confirming else "DELETE",
                    command=lambda u=username: self.delete_user_account(u),
                    width=92,
                    height=36,
                    corner_radius=8,
                    fg_color=RED if is_confirming else "#3D1F23",
                    hover_color="#C95760" if is_confirming else "#542A30",
                    text_color=BG if is_confirming else RED,
                    font=("Arial", 11, "bold")
                ).pack(side="left", padx=4)

        if matched == 0:
            ctk.CTkLabel(
                self.admin_scroll,
                text="No accounts match the current search or filter.",
                font=("Arial", 14),
                text_color=GRAY
            ).pack(pady=40)

    def unlock_user(self, username):
        if username not in self.users:
            return

        self.users[username]["locked"] = False
        self.users[username]["attempts"] = 0
        self.save_users()
        self.log_admin_action("UNLOCK_ACCOUNT", username, "Cleared lockout counter")

        self.render_admin_user_list()
        self.admin_message.configure(
            text=f"{username} has been unlocked.",
            text_color=SUCCESS
        )

    def toggle_user_role(self, username):
        if username not in self.users or username == self.current_user:
            return

        current_role = self.users[username].get("role", "user")
        new_role = "user" if current_role == "admin" else "admin"
        self.users[username]["role"] = new_role
        self.save_users()
        self.log_admin_action(
            "ROLE_CHANGE",
            username,
            f"{current_role} -> {new_role}"
        )

        self.render_admin_user_list()
        self.admin_message.configure(
            text=f"Updated {username} role to {new_role.upper()}.",
            text_color=MINT
        )

    def delete_user_account(self, username):
        if username not in self.users or username == self.current_user:
            return

        if getattr(self, "delete_confirm_target", None) != username:
            self.delete_confirm_target = username
            self.render_admin_user_list()
            self.admin_message.configure(
                text=f"Click CONFIRM? next to {username} to permanently delete this account.",
                text_color=ORANGE
            )
            return

        self.delete_confirm_target = None
        del self.users[username]
        self.save_users()

        self.routines = [
            r for r in self.routines
            if r.get("username") != username
        ]
        self.save_routines()

        self.history = [
            w for w in self.history
            if w.get("username") != username
        ]
        self.save_exercise_history()

        self.log_admin_action(
            "DELETE_ACCOUNT",
            username,
            "Account, routines, and workout history deleted by admin"
        )

        self.show_admin()
        if (
            getattr(self, "admin_message", None) is not None
            and self.admin_message.winfo_exists()
        ):
            self.admin_message.configure(
                text=f"Deleted account and associated data: {username}.",
                text_color=RED
            )

    def new_admin_password(self, username):
        if username not in self.users:
            return

        alphabet = (
            string.ascii_letters
            + string.digits
            + "!@#$%"
        )

        while True:
            new_password = "".join(
                secrets.choice(alphabet)
                for _ in range(12)
            )
            if (
                any(c.islower() for c in new_password)
                and any(c.isupper() for c in new_password)
                and any(c.isdigit() for c in new_password)
                and any(c in "!@#$%" for c in new_password)
            ):
                break

        self.users[username]["password"] = (
            self.hash_password(new_password)
        )
        self.users[username]["attempts"] = 0
        self.users[username]["locked"] = False
        self.users[username]["must_change_password"] = True
        self.save_users()
        self.log_admin_action(
            "PASSWORD_RESET",
            username,
            "Issued temporary password & flagged must_change_password"
        )

        self.render_admin_user_list()
        self.admin_message.configure(
            text=f"New temporary password for {username}: {new_password}",
            text_color=SUCCESS
        )

    def open_create_user_modal(self):
        modal = ctk.CTkToplevel(self)
        modal.title("Create Account (Admin)")
        modal.geometry("460x470")
        modal.resizable(False, False)
        modal.configure(fg_color=BG)
        modal.transient(self)
        modal.grab_set()

        ctk.CTkLabel(
            modal,
            text="PROVISION NEW ACCOUNT",
            font=("Arial", 20, "bold"),
            text_color=WHITE
        ).pack(pady=(24, 6))

        ctk.CTkLabel(
            modal,
            text="Username: 8 lowercase letters  •  Password: 12 chars (upper, lower, num, symbol)",
            font=("Arial", 11),
            text_color=GRAY,
            wraplength=400,
            justify="center"
        ).pack(pady=(0, 16))

        u_entry = ctk.CTkEntry(
            modal,
            placeholder_text="Username (8 lowercase letters)",
            width=340,
            height=42,
            fg_color=CARD_LIGHT,
            border_color=BORDER
        )
        u_entry.pack(pady=6)

        p_entry = self.password_field(
            modal,
            placeholder="Password (12 chars)",
            width=340,
            height=42,
            pady=6
        )

        role_row = ctk.CTkFrame(modal, fg_color="transparent")
        role_row.pack(pady=8)

        ctk.CTkLabel(
            role_row,
            text="Account Role:",
            font=("Arial", 12, "bold"),
            text_color=GRAY
        ).pack(side="left", padx=(0, 10))

        role_selector = ctk.CTkSegmentedButton(
            role_row,
            values=["user", "admin"],
            width=160,
            height=34,
            fg_color=CARD_LIGHT,
            selected_color=GREEN,
            selected_hover_color=GREEN_HOVER,
            unselected_color=CARD_LIGHT,
            text_color=WHITE
        )
        role_selector.set("user")
        role_selector.pack(side="left")

        force_reset_var = ctk.BooleanVar(value=True)
        force_cb = ctk.CTkCheckBox(
            modal,
            text="Require password change on first sign-in",
            variable=force_reset_var,
            fg_color=GREEN,
            hover_color=GREEN_HOVER,
            text_color=WHITE,
            font=("Arial", 12)
        )
        force_cb.pack(pady=8)

        modal_msg = ctk.CTkLabel(
            modal,
            text="",
            font=("Arial", 12),
            text_color=RED,
            wraplength=380
        )
        modal_msg.pack(pady=6)

        def submit_new_user():
            uname = u_entry.get().strip()
            pwd = p_entry.get()
            selected_role = role_selector.get()

            if not re.fullmatch(r"[a-z]{8}", uname):
                modal_msg.configure(
                    text="Username must be exactly 8 lowercase letters."
                )
                return

            if uname in self.users:
                modal_msg.configure(text="Username already exists.")
                return

            if not self.password_valid(pwd):
                modal_msg.configure(
                    text="Password must be 12 chars with upper, lower, number & symbol."
                )
                return

            self.users[uname] = {
                "password": self.hash_password(pwd),
                "role": selected_role,
                "locked": False,
                "attempts": 0,
                "must_change_password": bool(force_reset_var.get())
            }
            self.save_users()
            self.log_admin_action(
                "CREATE_ACCOUNT",
                uname,
                f"Role: {selected_role}, force_reset: {force_reset_var.get()}"
            )

            modal.grab_release()
            modal.destroy()
            self.show_admin()
            if (
                getattr(self, "admin_message", None) is not None
                and self.admin_message.winfo_exists()
            ):
                self.admin_message.configure(
                    text=f"Created {selected_role} account: {uname}.",
                    text_color=SUCCESS
                )

        self.button(
            modal,
            "CREATE ACCOUNT",
            submit_new_user,
            width=260,
            color=GREEN
        ).pack(pady=(10, 16))

        u_entry.focus_set()

    def open_audit_log_modal(self):
        modal = ctk.CTkToplevel(self)
        modal.title("Admin Security & Audit Log")
        modal.geometry("760x520")
        modal.configure(fg_color=BG)
        modal.transient(self)
        modal.grab_set()

        header = ctk.CTkFrame(modal, fg_color="transparent")
        header.pack(fill="x", padx=25, pady=(20, 10))

        ctk.CTkLabel(
            header,
            text="ADMIN AUDIT LOG",
            font=("Arial", 20, "bold"),
            text_color=WHITE
        ).pack(side="left")

        ctk.CTkButton(
            header,
            text="Close",
            command=lambda: (modal.grab_release(), modal.destroy()),
            width=90,
            height=34,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            text_color=MINT
        ).pack(side="right")

        scroll = ctk.CTkScrollableFrame(modal, fg_color="transparent")
        scroll.pack(fill="both", expand=True, padx=25, pady=(0, 20))

        entries = self.load_admin_audit()
        if not entries:
            ctk.CTkLabel(
                scroll,
                text="No administrative actions recorded yet.",
                font=("Arial", 14),
                text_color=GRAY
            ).pack(pady=40)
            return

        for entry in reversed(entries):
            row = self.card(scroll)
            row.pack(fill="x", pady=4)

            top_line = ctk.CTkFrame(row, fg_color="transparent")
            top_line.pack(fill="x", padx=16, pady=(10, 2))

            ctk.CTkLabel(
                top_line,
                text=f"{entry.get('action', 'ACTION')}  →  {entry.get('target', '')}",
                font=("Arial", 13, "bold"),
                text_color=MINT
            ).pack(side="left")

            ctk.CTkLabel(
                top_line,
                text=f"{entry.get('timestamp', '')}  •  by {entry.get('admin', 'system')}",
                font=("Arial", 11),
                text_color=GRAY
            ).pack(side="right")

            if entry.get("details"):
                ctk.CTkLabel(
                    row,
                    text=entry["details"],
                    font=("Arial", 12),
                    text_color=WHITE
                ).pack(anchor="w", padx=16, pady=(0, 10))


    # =====================================================
    # LOG OUT
    # =====================================================

    def logout(self):

        self.current_user = None

        self.workout = {}

        self.show_login()


# =========================================================
# START PROGRAM
# =========================================================

if __name__ == "__main__":

    app = RaiderTrainerApp()
    app.mainloop()