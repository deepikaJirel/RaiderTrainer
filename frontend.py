import customtkinter as ctk
import math
import time
from ultralytics import YOLO
import sys
import threading
import cv2
import easyocr
from PIL import Image, ImageTk
from pathlib import Path
from datetime import datetime, timedelta
import string
import csv
import json
import re
import secrets
from tkinter import filedialog

from core.exercises import (
    EXERCISES,
    EXERCISE_NAMES,
    calculate_angle,
    compute_desk_squat_pseudo_angle,
    compute_exercise_angles,
    enhance_frame_for_pose,
    evaluate_framing,
    evaluate_form_cue,
    validate_exercise_form_gate,
)
from core.audio_engine import play_cue
from core.storage import DataStore
from core.mannequin_3d import render_mannequin_3d
from core.hud_overlay import render_biomechanical_hud
# =========================================================
# RAIDERTRAINER COLORS
# =========================================================

ctk.set_appearance_mode("dark")

BG = "#0B0F0E"
SIDEBAR_BG = "#0F1412"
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
        self.geometry("1260x780")
        self.minsize(1100, 700)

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
        self.tracking_token = 0
        
        self.data_dir = (
            Path(__file__).resolve().parent
            / "data"
        )
        self.store = DataStore(self.data_dir)
        self.users_file = self.store.users_file
        self.exercise_file = self.store.exercise_file
        self.audit_file = self.store.audit_file
        self.routines_file = self.store.routines_file

        self.users = self.store.load_users()
        self.history = self.store.load_history()
        self.routines = self.store.load_routines()

        self.workout = {}

        # Lazy-load EasyOCR when the dumbbell scanner is opened
        self.ocr_reader = None
        self.detected_weight = None
        self.scanner_window = None
        self.scanner_active = False
        self.camera_feed = None
        self.selected_camera_index = 0
        self.available_cameras = None
        self.mirror_camera = True
        self.preferred_tracking_view = "AUTO"
        self.preferred_arm_mode = "2 ARMS"
        self.active_tracking_side = "BOTH"
        self.view_helper_label = None
        self.audio_cues_enabled = True
        self.show_mini_form_ref = True

        self.logo = self.load_logo()

        self.show_welcome()

    def _resolve_model_view_and_arm(self):
        """Translate user-facing LEFT/RIGHT choices into image-space coordinates when mirrored."""
        pref = self.preferred_tracking_view
        arm = getattr(self, "preferred_arm_mode", "2 ARMS")
        if self.mirror_camera:
            view_swap = {"LEFT SIDE": "RIGHT SIDE", "RIGHT SIDE": "LEFT SIDE"}
            arm_swap = {"LEFT ARM": "RIGHT ARM", "RIGHT ARM": "LEFT ARM"}
            pref = view_swap.get(pref, pref)
            arm = arm_swap.get(arm, arm)
        return pref, arm

    def _reset_active_rep_state(self):
        """Clear in-progress rep state, smoothing buffers, and form-violation counters."""
        exercise_name = self.workout.get("exercise", "") if hasattr(self, "workout") else ""
        cfg = EXERCISES.get(exercise_name)
        init_peak = cfg["initial_peak"] if cfg else 180

        self.pose_state = "down"
        self.trigger_streak = 0
        self.reset_streak = 0
        self.rep_form_violations = 0
        self.smoothed_active_angle = None
        self.smoothed_left_angle = None
        self.smoothed_right_angle = None
        self.peak_active_angle = init_peak
        self.lowest_left_angle = init_peak
        self.lowest_right_angle = init_peak
        self.rep_start_time = None
        self.rep_peak_time = None
        self.rep_eccentric_start_time = None

    def _format_display_tracking_mode(self, mode):
        """Keep on-screen LEFT/RIGHT badges aligned with the user's anatomical side when mirrored."""
        if self.mirror_camera and isinstance(mode, str):
            if "LEFT SIDE" in mode:
                mode = mode.replace("LEFT SIDE", "RIGHT SIDE")
            elif "RIGHT SIDE" in mode:
                mode = mode.replace("RIGHT SIDE", "LEFT SIDE")

            if "1-ARM (L)" in mode:
                mode = mode.replace("1-ARM (L)", "1-ARM (R)")
            elif "1-ARM (R)" in mode:
                mode = mode.replace("1-ARM (R)", "1-ARM (L)")
        return mode

    # =====================================================
    # STORAGE & SECURITY DELEGATES
    # =====================================================

    def normalize_user_record(self, record):
        return self.store.normalize_user_record(record)

    def normalize_workout_record(self, record):
        return self.store.normalize_workout_record(record)

    def normalize_routine_record(self, record):
        return self.store.normalize_routine_record(record)

    def load_routines(self):
        return self.store.load_routines()

    def save_routines(self):
        self.store.save_routines(self.routines)

    def load_users(self):
        return self.store.load_users()

    def save_users(self):
        self.store.save_users(self.users)

    def hash_password(self, password):
        return self.store.hash_password(password)

    def verify_password(self, stored_password, provided_password):
        return self.store.verify_password(stored_password, provided_password)

    def load_admin_audit(self):
        return self.store.load_admin_audit()

    def log_admin_action(self, action, target_user, details=""):
        self.store.log_admin_action(
            self.current_user,
            action,
            target_user,
            details
        )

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

            self.store.snapshot_before_restore()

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

    # =====================================================
    # DUMBBELL OCR SCANNER
    # =====================================================

    def extract_weight(self, text, default_unit="lb"):
        # Validate OCR input
        if not isinstance(text, str) or not text.strip():
            return None

        # Validate the default weight unit
        if default_unit not in ("lb", "kg"):
            return None

        cleaned = text.strip().replace(",", ".")

        match = re.fullmatch(
            r"(-?\d+(?:\.\d+)?)\s*(LB|LBS|KG|KGS)?",
            cleaned,
            re.IGNORECASE
        )

        if not match:
            match = re.search(
                r"(?<![\w.\-])(-?\d+(?:\.\d+)?)\s*(LB|LBS|KG|KGS)?\b",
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
        upscaled = cv2.resize(
            image_bgr,
            None,
            fx=2.0,
            fy=2.0,
            interpolation=cv2.INTER_CUBIC
        )

        gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        blurred = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
        sharpened = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)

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
        if image_bgr is None or image_bgr.size == 0:
            return None

        allowlist = "0123456789.,-LBKGlbkg "

        try:
            for processed in self.preprocess_for_ocr(image_bgr):
                results = self.ocr_reader.readtext(
                    processed,
                    allowlist=allowlist,
                    detail=0
                )

                if len(results) > 1:
                    combined_text = " ".join(results)
                    weight_str = self.extract_weight(
                        combined_text,
                        default_unit=default_unit
                    )
                    if weight_str is not None:
                        return weight_str

                for detected_text in results:
                    weight_str = self.extract_weight(
                        detected_text,
                        default_unit=default_unit
                    )
                    if weight_str is not None:
                        return weight_str

        except Exception as error:
            print("OCR scanning error:", error)
            return None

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

        if not available_cameras:
            self.setup_message.configure(
                text="No camera detected. Please connect a camera.",
                text_color=RED
            )
            return

        if self.selected_camera_index not in available_cameras:
            self.selected_camera_index = available_cameras[0]

        camera_options = [f"Camera {idx}" for idx in available_cameras]

        self.scanner_feed = self._open_camera_capture(
            self.selected_camera_index
        )

        if self.scanner_feed is None or not self.scanner_feed.isOpened():
            if self.scanner_feed is not None:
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

            self.scanner_feed = self._open_camera_capture(  # <-- UPDATED
                self.selected_camera_index
            )
            if self.scanner_feed is not None and self.scanner_feed.isOpened():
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

        detected_weight = self.read_weight_from_image(
            roi,
            default_unit
        )

        if detected_weight is None:
            detected_weight = self.read_weight_from_image(
                frame,
                default_unit
            )

        if detected_weight is not None:
            self.detected_weight = detected_weight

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

    # =====================================================
    # POSE TRACKING, CAMERA & AUDIO DELEGATES
    # =====================================================

    def calculate_angle(self, point1, point2, point3):
        return calculate_angle(point1, point2, point3)

    @staticmethod
    def _open_camera_capture(index):
        if sys.platform.startswith("win"):
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if cap is not None and cap.isOpened():
                return cap
            if cap is not None:
                cap.release()
        return cv2.VideoCapture(index)

    def detect_available_cameras(self, max_indices=4):
        available = []
        for idx in range(max_indices):
            cap = self._open_camera_capture(idx)
            if cap is not None and cap.isOpened():
                available.append(idx)
            if cap is not None:
                cap.release()

        self.available_cameras = available if available else [0]
        if self.selected_camera_index not in self.available_cameras:
            self.selected_camera_index = self.available_cameras[0]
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

    def get_view_mirror_helper_text(self):
        view = getattr(self, "preferred_tracking_view", "AUTO")
        arm_mode = getattr(self, "preferred_arm_mode", "2 ARMS")
        mirrored = getattr(self, "mirror_camera", True)

        if mirrored:
            mirror_note = (
                "Mirror ON (selfie): Left limb = LEFT of video; Right limb = RIGHT of video."
            )
        else:
            mirror_note = (
                "Mirror OFF (raw): Left limb = RIGHT of video; Right limb = LEFT of video."
            )

        return f"View: {view}  |  Dumbbells: {arm_mode}  •  {mirror_note}"

    def set_preferred_tracking_view(self, selected_label):
        mapping = {
            "AUTO": "AUTO",
            "FRONT": "FRONT",
            "LEFT": "LEFT SIDE",
            "RIGHT": "RIGHT SIDE",
        }
        self.preferred_tracking_view = mapping.get(selected_label, "AUTO")

        # Reset posture calibration & in-flight rep state so the newly selected view locks cleanly
        self.calibration_passed = False
        self.calibration_hold_start = None
        self.rest_angle_samples = []
        self.rest_squat_y_samples = []
        self.calibrated_rest_angle = None
        self.calibrated_squat_y = None
        self._reset_active_rep_state()

        if (
            getattr(self, "view_helper_label", None) is not None
            and self.view_helper_label.winfo_exists()
        ):
            self.view_helper_label.configure(text=self.get_view_mirror_helper_text())

    def set_preferred_arm_mode(self, selected_label):
        mapping = {
            "2 ARMS": "2 ARMS",
            "1 ARM": "1 ARM (AUTO)",
            "LEFT": "LEFT ARM",
            "RIGHT": "RIGHT ARM",
        }
        self.preferred_arm_mode = mapping.get(selected_label, "2 ARMS")

        # Reset calibration & active rep state cleanly when switching dumbbell/arm mode
        self.calibration_passed = False
        self.calibration_hold_start = None
        self.rest_angle_samples = []
        self.rest_squat_y_samples = []
        self.calibrated_rest_angle = None
        self.calibrated_squat_y = None
        self._reset_active_rep_state()

        if (
            getattr(self, "view_helper_label", None) is not None
            and self.view_helper_label.winfo_exists()
        ):
            self.view_helper_label.configure(text=self.get_view_mirror_helper_text())

    def toggle_mirror_camera(self):
        self.mirror_camera = not self.mirror_camera

        # Prevent a phantom rep if mirror is toggled mid-set while tracking a single side/arm
        if self.pose_tracking_active and (
            self.preferred_tracking_view in ("LEFT SIDE", "RIGHT SIDE")
            or getattr(self, "preferred_arm_mode", "2 ARMS") in ("LEFT ARM", "RIGHT ARM")
        ):
            self.calibration_passed = False
            self.calibration_hold_start = None
            self.rest_angle_samples = []
            self.rest_squat_y_samples = []
            self.calibrated_rest_angle = None
            self.calibrated_squat_y = None
            self._reset_active_rep_state()

        if (
            getattr(self, "mirror_toggle_btn", None) is not None
            and self.mirror_toggle_btn.winfo_exists()
        ):
            self.mirror_toggle_btn.configure(
                text=f"MIRROR: {'ON' if self.mirror_camera else 'OFF'}",
                fg_color="#183A2D" if self.mirror_camera else CARD_LIGHT,
                text_color=MINT if self.mirror_camera else GRAY
            )
        if (
            getattr(self, "view_helper_label", None) is not None
            and self.view_helper_label.winfo_exists()
        ):
            self.view_helper_label.configure(text=self.get_view_mirror_helper_text())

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
        play_cue(
            cue_type,
            enabled=getattr(self, "audio_cues_enabled", True)
        )

    def evaluate_live_form_cue(
        self,
        exercise,
        points,
        left_angle,
        right_angle,
        tracking_mode="AUTO",
        active_angle=None,
        confs=None,
        active_side="BOTH",
    ):
        """Delegate live coaching cues to core.exercises.evaluate_form_cue."""
        return evaluate_form_cue(
            exercise,
            points,
            left_angle,
            right_angle,
            self.pose_state,
            tracking_mode=tracking_mode,
            active_angle=active_angle,
            confs=confs,
            active_side=active_side,
        )

    def toggle_pose_tracking(self):
        if self.pose_tracking_active:
            self.stop_pose_tracking(update_ui=True)
        else:
            self.start_pose_tracking()

    def evaluate_framing_calibration(self, result, exercise):
        model_view, model_arm = self._resolve_model_view_and_arm()
        return evaluate_framing(
            result,
            exercise,
            preferred_view=model_view,
            arm_mode=model_arm,
        )

    def start_pose_tracking(self):
        exercise_name = self.workout.get("exercise", "")
        if exercise_name not in EXERCISES:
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

            self.tracking_token += 1
            token = self.tracking_token

            self.camera_feed = self._open_camera_capture(
                self.selected_camera_index
            )

            if self.camera_feed is None or not self.camera_feed.isOpened():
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

            now = time.time()
            self._reset_active_rep_state()
            self.rest_angle_samples = []
            self.rest_squat_y_samples = []
            self.calibrated_rest_angle = None
            self.calibrated_squat_y = None
            self.body_lost_since = None
            self.rep_start_angle = None
            self.tracking_mode = self.preferred_tracking_view
            self.active_tracking_side = "BOTH"

            # Stage 1: 5-second grace period to step back from desk & get in starting position
            self.position_buffer_until = now + 5.0
            self.calibration_passed = False
            self.calibration_hold_start = None
            self.tracking_start_time = 0

            self.last_frame_time = now
            self.pose_tracking_active = True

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
                text="GET IN POSITION (5s)",
                fg_color="#4C3D22",
                text_color=ORANGE
            )

            if getattr(self, "pose_feedback_label", None) is not None:
                self.pose_feedback_label.configure(
                    text=f"[{self.preferred_tracking_view}] Step back into frame and get into starting position...",
                    text_color=MINT
                )

            self.update_pose_tracking(token)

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
        self.tracking_token += 1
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

    def update_pose_tracking(self, token=None):
        if token is None:
            token = self.tracking_token

        if not self.pose_tracking_active or token != self.tracking_token:
            return

        if self.camera_feed is None or not self.camera_feed.isOpened():
            self.stop_pose_tracking(update_ui=True)
            return

        try:
            success, frame = self.camera_feed.read()

            if not success:
                self.stop_pose_tracking(update_ui=True)
                return

            if self.mirror_camera:
                frame = cv2.flip(frame, 1)

            inference_frame = enhance_frame_for_pose(frame)
            results = self.pose_model(inference_frame, imgsz=320, verbose=False, conf=0.30)
            result = results[0] if results else None
            exercise = self.workout.get("exercise", "")
            cfg = EXERCISES.get(exercise)
            model_view, model_arm = self._resolve_model_view_and_arm()

            points = None
            confs = None
            left_angle = None
            right_angle = None
            active_angle = None
            tracking_mode = self.preferred_tracking_view
            active_side = getattr(self, "active_tracking_side", "BOTH")

            if result is not None and result.keypoints is not None and result.keypoints.xy.shape[0] > 0:
                points = result.keypoints.xy[0].cpu().numpy()
                if result.keypoints.conf is not None and result.keypoints.conf.shape[0] > 0:
                    confs = result.keypoints.conf[0].cpu().numpy()

            now = time.time()

            # Stage 1: Positioning buffer (lets user step back from desk before body analysis starts)
            if now < getattr(self, "position_buffer_until", 0):
                rem = math.ceil(self.position_buffer_until - now)
                if points is not None and cfg is not None:
                    left_angle, right_angle, active_angle, tracking_mode, active_side = compute_exercise_angles(
                        exercise,
                        points,
                        confs=confs,
                        baseline_squat_y=self.calibrated_squat_y,
                        preferred_view=model_view,
                        arm_mode=model_arm,
                    )
                    self.active_tracking_side = active_side
                self.form_status.configure(
                    text=f"GET IN POSITION ({rem}s)",
                    fg_color="#4C3D22",
                    text_color=ORANGE
                )
                if getattr(self, "pose_feedback_label", None) is not None:
                    hint = cfg["ready_hint"] if cfg else "Step into camera view."
                    self.pose_feedback_label.configure(
                        text=f"[{self.preferred_tracking_view}] Step into starting position ({rem}s) — {hint}",
                        text_color=MINT
                    )

            # Stage 2: Steady posture & framing calibration (2.0s hold in starting stance)
            elif not self.calibration_passed:
                is_framed, cal_msg = self.evaluate_framing_calibration(
                    result,
                    exercise
                )

                squat_anchor_y = None
                if points is not None and cfg is not None:
                    left_angle, right_angle, active_angle, tracking_mode, active_side = compute_exercise_angles(
                        exercise,
                        points,
                        confs=confs,
                        baseline_squat_y=None,
                        preferred_view=model_view,
                        arm_mode=model_arm,
                    )
                    self.active_tracking_side = active_side
                    if exercise == "Squat":
                        _, squat_anchor_y, _ = compute_desk_squat_pseudo_angle(points, confs)

                if is_framed and active_angle is not None:
                    if self.rest_angle_samples:
                        recent_mid = sorted(self.rest_angle_samples)[len(self.rest_angle_samples) // 2]
                        if abs(active_angle - recent_mid) > 14.0:
                            self.calibration_hold_start = now
                            self.rest_angle_samples = [active_angle]
                            self.rest_squat_y_samples = [squat_anchor_y] if squat_anchor_y is not None else []
                        else:
                            self.rest_angle_samples.append(active_angle)
                            if squat_anchor_y is not None:
                                self.rest_squat_y_samples.append(squat_anchor_y)
                    else:
                        self.calibration_hold_start = now
                        self.rest_angle_samples = [active_angle]
                        self.rest_squat_y_samples = [squat_anchor_y] if squat_anchor_y is not None else []

                    held_sec = now - (self.calibration_hold_start or now)
                    req_sec = 2.0
                    pct = min(100, int((held_sec / req_sec) * 100))
                    display_mode = self._format_display_tracking_mode(tracking_mode)

                    self.form_status.configure(
                        text=f"CALIBRATING ({pct}%)",
                        fg_color="#183A2D",
                        text_color=SUCCESS
                    )
                    if getattr(self, "pose_feedback_label", None) is not None:
                        self.pose_feedback_label.configure(
                            text=f"[{display_mode}] Hold starting posture steady ({pct}%)...",
                            text_color=SUCCESS
                        )

                    if held_sec >= req_sec and len(self.rest_angle_samples) >= 3:
                        sorted_s = sorted(self.rest_angle_samples)
                        self.calibrated_rest_angle = sorted_s[len(sorted_s) // 2]
                        if self.rest_squat_y_samples:
                            sorted_y = sorted(self.rest_squat_y_samples)
                            self.calibrated_squat_y = sorted_y[len(sorted_y) // 2]
                        self.calibration_passed = True
                        self.tracking_start_time = now
                        self.play_audio_cue("calibration")
                        self.form_status.configure(
                            text="GET READY (3s)",
                            fg_color="#4C3D22",
                            text_color=ORANGE
                        )
                        if getattr(self, "pose_feedback_label", None) is not None:
                            self.pose_feedback_label.configure(
                                text=f"[{display_mode}] Posture locked! Begin on GO...",
                                text_color=MINT
                            )
                else:
                    self.calibration_hold_start = None
                    self.rest_angle_samples = []
                    self.rest_squat_y_samples = []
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

            # Stage 3: Active rep angle tracking
            else:
                body_visible = False

                if points is not None and cfg is not None:
                    l_idx = cfg["left_indices"]
                    r_idx = cfg["right_indices"]
                    l_pts_ok = (points[l_idx] > 0).all()
                    r_pts_ok = (points[r_idx] > 0).all()

                    if confs is not None:
                        l_conf_ok = l_pts_ok and (confs[l_idx].min() >= 0.22)
                        r_conf_ok = r_pts_ok and (confs[r_idx].min() >= 0.22)
                    else:
                        l_conf_ok = l_pts_ok
                        r_conf_ok = r_pts_ok

                    # For Front/Lateral Raise, also allow side-resilient hip fallback visibility
                    if exercise in ("Front Raise", "Lateral Raise"):
                        l_sw_ok = (points[[5, 9]] > 0).all() and (confs is None or confs[[5, 9]].min() >= 0.20)
                        r_sw_ok = (points[[6, 10]] > 0).all() and (confs is None or confs[[6, 10]].min() >= 0.20)
                        l_conf_ok = l_conf_ok or l_sw_ok
                        r_conf_ok = r_conf_ok or r_sw_ok

                    pref = (model_view or "AUTO").upper()
                    a_mode = (model_arm or "2 ARMS").upper()
                    if pref == "LEFT SIDE" or (cfg.get("supports_arm_mode") and a_mode == "LEFT ARM"):
                        limb_visible = l_conf_ok
                    elif pref == "RIGHT SIDE" or (cfg.get("supports_arm_mode") and a_mode == "RIGHT ARM"):
                        limb_visible = r_conf_ok
                    else:
                        limb_visible = l_conf_ok or r_conf_ok

                    desk_squat_visible = False
                    if exercise == "Squat" and not limb_visible:
                        _, _, desk_squat_visible = compute_desk_squat_pseudo_angle(
                            points,
                            confs,
                            baseline_hip_y=self.calibrated_squat_y,
                        )

                    if limb_visible or desk_squat_visible:
                        body_visible = True
                        self.body_lost_since = None
                        left_angle, right_angle, active_angle, tracking_mode, active_side = compute_exercise_angles(
                            exercise,
                            points,
                            confs=confs,
                            baseline_squat_y=self.calibrated_squat_y,
                            preferred_view=model_view,
                            arm_mode=a_mode,
                        )
                        self.tracking_mode = tracking_mode
                        self.active_tracking_side = active_side

                        alpha = 0.65
                        if self.smoothed_active_angle is None:
                            self.smoothed_active_angle = active_angle
                            self.smoothed_left_angle = left_angle
                            self.smoothed_right_angle = right_angle
                        else:
                            self.smoothed_active_angle = (
                                alpha * active_angle + (1.0 - alpha) * self.smoothed_active_angle
                                if active_angle is not None
                                else self.smoothed_active_angle
                            )
                            self.smoothed_left_angle = (
                                alpha * left_angle + (1.0 - alpha) * self.smoothed_left_angle
                                if left_angle is not None
                                else self.smoothed_left_angle
                            )
                            self.smoothed_right_angle = (
                                alpha * right_angle + (1.0 - alpha) * self.smoothed_right_angle
                                if right_angle is not None
                                else self.smoothed_right_angle
                            )

                        # Validate exercise movement plane & form strictness for active arm(s)
                        form_ok, _ = validate_exercise_form_gate(
                            exercise,
                            points,
                            confs,
                            self.pose_state,
                            tracking_mode=tracking_mode,
                            active_side=active_side,
                            active_angle=self.smoothed_active_angle,
                        )
                        if self.pose_state == "up" and not form_ok:
                            self.rep_form_violations += 1

                        cue_text, cue_color = self.evaluate_live_form_cue(
                            exercise,
                            points,
                            self.smoothed_left_angle,
                            self.smoothed_right_angle,
                            tracking_mode=tracking_mode,
                            active_angle=self.smoothed_active_angle,
                            confs=confs,
                            active_side=active_side,
                        )
                        display_mode = self._format_display_tracking_mode(tracking_mode)
                        cue_text = f"[{display_mode}] {cue_text}"

                        if getattr(self, "pose_feedback_label", None) is not None:
                            self.pose_feedback_label.configure(
                                text=cue_text,
                                text_color=cue_color
                            )

                        try:
                            self.count_pose_rep(
                                self.smoothed_left_angle,
                                self.smoothed_right_angle,
                                active_angle=self.smoothed_active_angle,
                                raw_active_angle=active_angle,
                            )
                        except Exception as rep_error:
                            print("Rep tracking error:", rep_error)
                        if not self.pose_tracking_active or token != self.tracking_token:
                            return

                if not body_visible:
                    if self.body_lost_since is None:
                        self.body_lost_since = now
                    elif (now - self.body_lost_since) > 0.35 and cfg is not None:
                        self._reset_active_rep_state()

                    if getattr(self, "pose_feedback_label", None) is not None:
                        missing_msg = (
                            cfg["framing_missing_msg"]
                            if cfg is not None
                            else "Step back into camera view."
                        )
                        self.pose_feedback_label.configure(
                            text=f"[{self.preferred_tracking_view}] {missing_msg}",
                            text_color=ORANGE
                        )

            disp_l = self.smoothed_left_angle if self.smoothed_left_angle is not None else left_angle
            disp_r = self.smoothed_right_angle if self.smoothed_right_angle is not None else right_angle

            hud_frame = render_biomechanical_hud(
                inference_frame,
                exercise_name=exercise,
                points=points,
                confs=confs,
                left_angle=disp_l,
                right_angle=disp_r,
                show_mini_ref=self.show_mini_form_ref,
                body_profile=self.get_user_body_profile(),
            )

            rgb_frame = cv2.cvtColor(hud_frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb_frame)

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

        except Exception as track_err:
            print("Pose tracking frame error:", track_err)

        if self.pose_tracking_active and token == self.tracking_token:
            self.after(10, lambda t=token: self.update_pose_tracking(t))

    def count_pose_rep(
        self,
        left_angle,
        right_angle,
        active_angle=None,
        raw_active_angle=None,
    ):
        cfg = EXERCISES.get(self.workout.get("exercise"))
        if not cfg:
            return

        is_flexion = cfg["angle_direction"] == "flexion"
        eff_angle = (
            active_angle
            if active_angle is not None
            else (left_angle + right_angle) / 2.0
        )
        peak_sample = raw_active_angle if raw_active_angle is not None else eff_angle

        now = time.time()
        elapsed = now - self.tracking_start_time
        if elapsed < 3:
            remaining = math.ceil(3 - elapsed)
            self.form_status.configure(
                text=f"GET READY ({remaining}s)",
                fg_color="#4C3D22",
                text_color=ORANGE
            )
            self.last_frame_time = now
            return

        if self.calibrated_rest_angle is None:
            self.calibrated_rest_angle = (
                cfg["reset_angle"] + 8.0 if is_flexion else cfg["reset_angle"] - 6.0
            )

        if is_flexion:
            base_rest = min(178.0, max(135.0, self.calibrated_rest_angle))
            trig = min(cfg["start_trigger_angle"], base_rest - 16.0)
            reset_ang = min(cfg["reset_angle"], base_rest - 9.0)
        else:
            base_rest = max(8.0, min(115.0, self.calibrated_rest_angle))
            trig = max(cfg["start_trigger_angle"], base_rest + 14.0)
            reset_ang = max(cfg["reset_angle"], base_rest + 9.0)

        if self.form_status.cget("text").startswith("GET READY"):
            self.form_status.configure(
                text="TRACKING ACTIVE",
                fg_color="#183A2D",
                text_color=MINT
            )

        corr_th = cfg["correct_threshold"]
        inter_th = cfg["intermediate_threshold"]

        if self.pose_state == "down":
            past_trigger = (eff_angle < trig) if is_flexion else (eff_angle > trig)
            if past_trigger:
                self.trigger_streak += 1
            else:
                self.trigger_streak = 0

            if self.trigger_streak >= 2:
                self.pose_state = "up"
                self.trigger_streak = 0
                self.reset_streak = 0
                self.rep_form_violations = 0
                self.peak_active_angle = peak_sample
                self.lowest_left_angle = left_angle
                self.lowest_right_angle = right_angle
                self.rep_start_angle = base_rest
                self.rep_start_time = now
                self.rep_peak_time = now
                self.rep_eccentric_start_time = None

        elif self.pose_state == "up":
            if is_flexion:
                if peak_sample < self.peak_active_angle - 1.0:
                    self.peak_active_angle = peak_sample
                    self.rep_peak_time = now
                    self.rep_eccentric_start_time = None
                elif self.rep_eccentric_start_time is None and eff_angle > self.peak_active_angle + 4.0:
                    self.rep_eccentric_start_time = now

                self.lowest_left_angle = min(self.lowest_left_angle, left_angle)
                self.lowest_right_angle = min(self.lowest_right_angle, right_angle)
                returned_cond = eff_angle >= reset_ang
                excursion = (self.rep_start_angle or base_rest) - self.peak_active_angle
            else:
                if peak_sample > self.peak_active_angle + 1.0:
                    self.peak_active_angle = peak_sample
                    self.rep_peak_time = now
                    self.rep_eccentric_start_time = None
                elif self.rep_eccentric_start_time is None and eff_angle < self.peak_active_angle - 4.0:
                    self.rep_eccentric_start_time = now

                self.lowest_left_angle = max(self.lowest_left_angle, left_angle)
                self.lowest_right_angle = max(self.lowest_right_angle, right_angle)
                returned_cond = eff_angle <= reset_ang
                excursion = self.peak_active_angle - (self.rep_start_angle or base_rest)

            if returned_cond:
                self.reset_streak += 1
            else:
                self.reset_streak = 0

            if self.reset_streak >= 2:
                rep_start = self.rep_start_time or now
                rep_duration = now - rep_start

                # Discard brief posture shifts (< 22 deg excursion or < 0.50s cycle)
                if excursion < 22.0 or rep_duration < 0.50:
                    self.pose_state = "down"
                    self.reset_streak = 0
                    self.rep_form_violations = 0
                    self.peak_active_angle = cfg["initial_peak"]
                    self.lowest_left_angle = cfg["initial_peak"]
                    self.lowest_right_angle = cfg["initial_peak"]
                    self.rep_start_time = None
                    self.rep_peak_time = None
                    self.rep_eccentric_start_time = None
                    return

                peak_eval = self.peak_active_angle
                if is_flexion:
                    if peak_eval <= corr_th:
                        status = "correct"
                    elif peak_eval <= inter_th:
                        status = "intermediate"
                    else:
                        status = "wrong"
                else:
                    if peak_eval >= corr_th:
                        status = "correct"
                    elif peak_eval >= inter_th:
                        status = "intermediate"
                    else:
                        status = "wrong"

                # Enforce biomechanical movement-plane integrity
                if self.rep_form_violations >= 2:
                    status = "wrong"

                peak_t = self.rep_peak_time or now
                ecc_start = self.rep_eccentric_start_time or peak_t

                tut_sec = max(0.2, round(rep_duration, 2))
                concentric_sec = max(0.1, round(peak_t - rep_start, 2))
                isometric_sec = max(0.0, round(ecc_start - peak_t, 2))
                eccentric_sec = max(0.1, round(now - ecc_start, 2))
                peak_angle = round(peak_eval, 1)

                rep_metrics = {
                    "tut_seconds": tut_sec,
                    "concentric_sec": concentric_sec,
                    "isometric_sec": isometric_sec,
                    "eccentric_sec": eccentric_sec,
                    "peak_angle": peak_angle,
                }

                self.pose_state = "down"
                self.reset_streak = 0
                self.rep_form_violations = 0
                self.peak_active_angle = cfg["initial_peak"]
                self.lowest_left_angle = cfg["initial_peak"]
                self.lowest_right_angle = cfg["initial_peak"]
                self.rep_start_time = None
                self.rep_peak_time = None
                self.rep_eccentric_start_time = None
                self.rep_completed(status, rep_metrics)


    def load_exercise_history(self):
        return self.store.load_history()

    def save_exercise_history(self):
        self.store.save_history(self.history)

    def save_current_rep(self, status=None, rep_metrics=None):
        if status is not None:
            if status == "correct":
                feedback_label = "Correct"
            elif status == "intermediate":
                feedback_label = "Intermediate"
            else:
                feedback_label = "Incorrect"

            metrics = rep_metrics or {}
            self.workout.setdefault("rep_feedback", []).append({
                "set_number": self.workout.get("current_set", 1),
                "rep_number": self.workout.get("current_rep", 1),
                "form_feedback": feedback_label,
                "tut_seconds": round(float(metrics.get("tut_seconds", 0.0)), 2),
                "concentric_sec": round(float(metrics.get("concentric_sec", 0.0)), 2),
                "isometric_sec": round(float(metrics.get("isometric_sec", 0.0)), 2),
                "eccentric_sec": round(float(metrics.get("eccentric_sec", 0.0)), 2),
                "peak_angle": metrics.get("peak_angle"),
            })

        all_reps = self.workout.get("rep_feedback", [])
        total_tut = round(sum(float(r.get("tut_seconds", 0.0)) for r in all_reps), 2)
        total_con = round(sum(float(r.get("concentric_sec", 0.0)) for r in all_reps), 2)
        total_iso = round(sum(float(r.get("isometric_sec", 0.0)) for r in all_reps), 2)
        total_ecc = round(sum(float(r.get("eccentric_sec", 0.0)) for r in all_reps), 2)
        valid_angles = [float(r["peak_angle"]) for r in all_reps if r.get("peak_angle") is not None]
        avg_peak = round(sum(valid_angles) / len(valid_angles), 1) if valid_angles else None

        self.workout["tut_seconds"] = total_tut
        self.workout["concentric_sec"] = total_con
        self.workout["isometric_sec"] = total_iso
        self.workout["eccentric_sec"] = total_ecc
        self.workout["avg_peak_angle"] = avg_peak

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
                "tut_seconds": 0.0,
                "concentric_sec": 0.0,
                "isometric_sec": 0.0,
                "eccentric_sec": 0.0,
                "avg_peak_angle": None,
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

        record["rep_feedback"] = list(all_reps)
        record["correct"] = self.workout["correct"]
        record["intermediate"] = self.workout["intermediate"]
        record["wrong"] = self.workout["wrong"]
        record["tut_seconds"] = total_tut
        record["concentric_sec"] = total_con
        record["isometric_sec"] = total_iso
        record["eccentric_sec"] = total_ecc
        record["avg_peak_angle"] = avg_peak

        self.save_exercise_history()

    # =====================================================
    # WORKOUT ANALYTICS SUMMARY
    # =====================================================

    def show_workout_completed(self, back_command=None):
        self.clear_screen()

        self.top_bar(
            "Workout Analytics",
            back_command if back_command is not None else self.show_dashboard
        )

        exercise = self.workout.get("exercise", "Workout")
        ex_cfg = EXERCISES.get(exercise, {})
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

        tut_total = float(self.workout.get("tut_seconds", 0.0))
        con_total = float(self.workout.get("concentric_sec", 0.0))
        iso_total = float(self.workout.get("isometric_sec", 0.0))
        ecc_total = float(self.workout.get("eccentric_sec", 0.0))
        if tut_total <= 0 and rep_feedback:
            tut_total = sum(float(r.get("tut_seconds", 0.0)) for r in rep_feedback)
            con_total = sum(float(r.get("concentric_sec", 0.0)) for r in rep_feedback)
            iso_total = sum(float(r.get("isometric_sec", 0.0)) for r in rep_feedback)
            ecc_total = sum(float(r.get("eccentric_sec", 0.0)) for r in rep_feedback)

        valid_angles = [
            float(r["peak_angle"])
            for r in rep_feedback
            if r.get("peak_angle") is not None
        ]
        avg_peak_angle = (
            round(sum(valid_angles) / len(valid_angles), 1)
            if valid_angles
            else self.workout.get("avg_peak_angle")
        )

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
            pace_text = f"{avg_sec_per_rep}s cycle / rep"
        else:
            form_score = 0
            form_score_text = "N/A"
            pace_text = "No reps logged"

        if tut_total > 0 and total_done > 0:
            tut_main_txt = f"{round(tut_total, 1)}s"
            avg_tut_per_rep = round(tut_total / total_done, 1)
            tut_sub_txt = f"{avg_tut_per_rep}s tension / rep"
        else:
            tut_main_txt = "--"
            avg_tut_per_rep = 0.0
            tut_sub_txt = "No tension data"

        target_corr_deg = ex_cfg.get("correct_threshold")
        is_flexion = ex_cfg.get("angle_direction", "flexion") == "flexion"
        if avg_peak_angle is not None:
            rom_main_txt = f"{avg_peak_angle}°"
            if target_corr_deg is not None:
                op_sym = "≤" if is_flexion else "≥"
                rom_sub_txt = f"Target: {op_sym}{target_corr_deg}° peak"
                hit_target = (
                    avg_peak_angle <= target_corr_deg
                    if is_flexion
                    else avg_peak_angle >= target_corr_deg
                )
                rom_color = SUCCESS if hit_target else ORANGE
            else:
                rom_sub_txt = "Mean peak contraction"
                rom_color = MINT
        else:
            rom_main_txt = "--"
            rom_sub_txt = "No angle data"
            rom_color = GRAY

        mins, secs = divmod(duration_sec, 60)
        duration_text = f"{mins}m {secs:02d}s" if mins > 0 else f"{secs}s"

        reps_by_set = {s: [] for s in range(1, target_sets + 1)}
        for entry in rep_feedback:
            s_num = entry.get("set_number", 1)
            reps_by_set.setdefault(s_num, []).append(entry)

        completed_sets_count = sum(
            1 for s_num in range(1, target_sets + 1)
            if len(reps_by_set.get(s_num, [])) >= target_reps_per_set
        )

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

        # 1. HEADER & STATUS BANNER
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

        # 2. TOP KPI METRIC CARDS (6 CARDS)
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

        tut_color = (
            SUCCESS if avg_tut_per_rep >= 3.0
            else (ORANGE if avg_tut_per_rep >= 1.8 else (RED if tut_total > 0 else GRAY))
        )

        kpis = [
            ("FORM SCORE", form_score_text, "Weighted accuracy", score_color),
            ("COMPLETION", f"{completion_pct}%", f"{total_done} / {planned_reps} reps", comp_color),
            ("TOTAL VOLUME", f"{formatted_volume} {unit_label}", f"@ {weight_str} / rep", MINT),
            ("TIME UNDER TENSION", tut_main_txt, tut_sub_txt, tut_color),
            ("AVG PEAK ROM", rom_main_txt, rom_sub_txt, rom_color),
            ("SESSION TIME", duration_text, pace_text, WHITE),
        ]

        for idx, (title_txt, main_val, sub_txt, val_color) in enumerate(kpis):
            kpi_card = self.card(kpi_row)
            kpi_card.pack(
                side="left",
                fill="both",
                expand=True,
                padx=(0 if idx == 0 else 5, 0 if idx == len(kpis) - 1 else 5)
            )

            ctk.CTkLabel(
                kpi_card,
                text=title_txt,
                font=("Arial", 10, "bold"),
                text_color=GRAY
            ).pack(anchor="w", padx=14, pady=(14, 4))

            ctk.CTkLabel(
                kpi_card,
                text=main_val,
                font=("Arial", 22, "bold"),
                text_color=val_color
            ).pack(anchor="w", padx=14)

            ctk.CTkLabel(
                kpi_card,
                text=sub_txt,
                font=("Arial", 11),
                text_color=GRAY
            ).pack(anchor="w", padx=14, pady=(2, 14))

        # 3. TIME UNDER TENSION & TEMPO PHASE BREAKDOWN
        tut_card = self.card(scroll)
        tut_card.pack(fill="x", pady=(0, 14))

        tut_hdr = ctk.CTkFrame(tut_card, fg_color="transparent")
        tut_hdr.pack(fill="x", padx=25, pady=(18, 10))

        ctk.CTkLabel(
            tut_hdr,
            text="TIME UNDER TENSION & TEMPO PHASE BREAKDOWN",
            font=("Arial", 14, "bold"),
            text_color=WHITE
        ).pack(side="left")

        if tut_total > 0 and total_done > 0:
            avg_c = round(con_total / total_done, 1)
            avg_i = round(iso_total / total_done, 1)
            avg_e = round(ecc_total / total_done, 1)
            tempo_badge_txt = f"Avg Rep Tempo: {avg_c}s Lift : {avg_i}s Hold : {avg_e}s Lower"
        else:
            tempo_badge_txt = "Legacy session (phase timing not recorded)"

        ctk.CTkLabel(
            tut_hdr,
            text=tempo_badge_txt,
            font=("Arial", 12, "bold"),
            text_color=MINT if tut_total > 0 else GRAY
        ).pack(side="right")

        phase_row = ctk.CTkFrame(tut_card, fg_color="transparent")
        phase_row.pack(fill="x", padx=25, pady=(0, 18))

        phase_sum = max(0.01, con_total + iso_total + ecc_total)
        phase_items = [
            (
                "CONCENTRIC (LIFT)",
                round(con_total, 1),
                round((con_total / phase_sum) * 100) if tut_total > 0 else 0,
                MINT,
                "#162E25"
            ),
            (
                "ISOMETRIC HOLD (PEAK)",
                round(iso_total, 1),
                round((iso_total / phase_sum) * 100) if tut_total > 0 else 0,
                SUCCESS,
                "#183A2D"
            ),
            (
                "ECCENTRIC (LOWERING)",
                round(ecc_total, 1),
                round((ecc_total / phase_sum) * 100) if tut_total > 0 else 0,
                ORANGE,
                "#3D311C"
            ),
        ]

        for idx, (p_label, p_sec, p_pct, p_color, p_bg) in enumerate(phase_items):
            p_box = ctk.CTkFrame(
                phase_row,
                fg_color=p_bg,
                corner_radius=12,
                border_width=1,
                border_color=BORDER
            )
            p_box.pack(
                side="left",
                fill="x",
                expand=True,
                padx=(0 if idx == 0 else 6, 0 if idx == 2 else 6)
            )

            val_display = f"{p_sec}s  ({p_pct}%)" if tut_total > 0 else "--"
            ctk.CTkLabel(
                p_box,
                text=val_display,
                font=("Arial", 19, "bold"),
                text_color=p_color
            ).pack(anchor="w", padx=18, pady=(12, 2))

            ctk.CTkLabel(
                p_box,
                text=p_label,
                font=("Arial", 11, "bold"),
                text_color=WHITE
            ).pack(anchor="w", padx=18, pady=(0, 12))

        # 4. FORM QUALITY BREAKDOWN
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

        # 5. SET-BY-SET & REP-BY-REP BREAKDOWN
        sets_card = self.card(scroll)
        sets_card.pack(fill="x", pady=(0, 14))

        sets_hdr = ctk.CTkFrame(sets_card, fg_color="transparent")
        sets_hdr.pack(fill="x", padx=25, pady=(18, 12))

        ctk.CTkLabel(
            sets_hdr,
            text="SET-BY-SET PERFORMANCE & TENSION",
            font=("Arial", 15, "bold"),
            text_color=WHITE
        ).pack(side="left")

        ctk.CTkLabel(
            sets_hdr,
            text="Green = Correct  •  Amber = Intermediate  •  Red = Wrong",
            font=("Arial", 11, "bold"),
            text_color=GRAY
        ).pack(side="right")

        for s_num in range(1, target_sets + 1):
            s_reps = reps_by_set.get(s_num, [])
            s_done = len(s_reps)
            s_corr = sum(1 for r in s_reps if r.get("form_feedback") == "Correct")
            s_inter = sum(1 for r in s_reps if r.get("form_feedback") == "Intermediate")
            s_wrong = sum(1 for r in s_reps if r.get("form_feedback") == "Incorrect")
            s_tut = round(sum(float(r.get("tut_seconds", 0.0)) for r in s_reps), 1)
            s_avg_tut = round(s_tut / s_done, 1) if (s_tut > 0 and s_done > 0) else 0.0

            if s_done >= target_reps_per_set:
                s_status = "COMPLETED"
                s_status_color = SUCCESS
                s_status_bg = "#183A2D"
            elif s_done > 0:
                s_status = "ENDED EARLY" if ended_early else "SKIPPED PARTIAL"
                s_status_color = ORANGE
                s_status_bg = "#3D311C"
            else:
                s_status = "NOT REACHED" if ended_early else "SKIPPED"
                s_status_color = RED
                s_status_bg = "#3D1F23"

            s_score_val = (
                round(((s_corr + 0.5 * s_inter) / s_done) * 100)
                if s_done > 0
                else None
            )

            row_frame = ctk.CTkFrame(
                sets_card,
                fg_color=CARD_LIGHT,
                corner_radius=12,
                border_width=1,
                border_color=BORDER
            )
            row_frame.pack(fill="x", padx=25, pady=6)

            # Set Header Bar
            top_line = ctk.CTkFrame(row_frame, fg_color="transparent")
            top_line.pack(fill="x", padx=18, pady=(14, 8))

            ctk.CTkLabel(
                top_line,
                text=f"SET {s_num}",
                font=("Arial", 16, "bold"),
                text_color=WHITE
            ).pack(side="left", padx=(0, 12))

            # Summary Metric Pills for the Set
            set_pills = [
                (f"{s_done}/{target_reps_per_set} Reps", WHITE, CARD),
                (
                    f"Form: {s_score_val}%" if s_score_val is not None else "Form: --",
                    SUCCESS if (s_score_val or 0) >= 80 else (ORANGE if (s_score_val or 0) >= 50 else GRAY),
                    CARD
                ),
            ]
            if s_tut > 0:
                set_pills.append((f"TUT: {s_tut}s ({s_avg_tut}s/rep)", MINT, CARD))
            set_pills.append((f"✓ {s_corr}   ~ {s_inter}   ✕ {s_wrong}", GRAY, CARD))

            for p_txt, p_fg, p_bg in set_pills:
                pill = ctk.CTkLabel(
                    top_line,
                    text=f"  {p_txt}  ",
                    height=26,
                    corner_radius=7,
                    fg_color=p_bg,
                    text_color=p_fg,
                    font=("Arial", 11, "bold")
                )
                pill.pack(side="left", padx=4)

            ctk.CTkLabel(
                top_line,
                text=f"  {s_status}  ",
                height=26,
                corner_radius=7,
                fg_color=s_status_bg,
                text_color=s_status_color,
                font=("Arial", 11, "bold")
            ).pack(side="right")

            ctk.CTkFrame(
                row_frame,
                height=1,
                fg_color=BORDER
            ).pack(fill="x", padx=18, pady=(2, 10))

            if s_done > 0:
                # Structured 2-column grid of clean per-rep telemetry rows
                reps_grid = ctk.CTkFrame(row_frame, fg_color="transparent")
                reps_grid.pack(fill="x", padx=18, pady=(0, 14))
                reps_grid.grid_columnconfigure(0, weight=1, uniform="rep_cols")
                reps_grid.grid_columnconfigure(1, weight=1, uniform="rep_cols")

                for idx_r, r in enumerate(s_reps):
                    r_grid_row, r_grid_col = divmod(idx_r, 2)
                    fb = r.get("form_feedback", "Correct")
                    if fb == "Correct":
                        r_accent = SUCCESS
                        r_pill_bg = "#183A2D"
                        r_label = "CORRECT"
                    elif fb == "Intermediate":
                        r_accent = ORANGE
                        r_pill_bg = "#3D311C"
                        r_label = "INTERMEDIATE"
                    else:
                        r_accent = RED
                        r_pill_bg = "#3D1F23"
                        r_label = "WRONG"

                    rep_item = ctk.CTkFrame(
                        reps_grid,
                        fg_color=CARD,
                        corner_radius=8,
                        border_width=1,
                        border_color=BORDER
                    )
                    rep_item.grid(
                        row=r_grid_row,
                        column=r_grid_col,
                        sticky="ew",
                        padx=(0 if r_grid_col == 0 else 5, 5 if r_grid_col == 0 else 0),
                        pady=3
                    )

                    # Colored left status bar
                    ctk.CTkFrame(
                        rep_item,
                        width=4,
                        height=28,
                        corner_radius=2,
                        fg_color=r_accent
                    ).pack(side="left", padx=(6, 10), pady=5)

                    ctk.CTkLabel(
                        rep_item,
                        text=f"Rep {int(r.get('rep_number', idx_r + 1)):02d}",
                        font=("Arial", 12, "bold"),
                        text_color=WHITE
                    ).pack(side="left")

                    ctk.CTkLabel(
                        rep_item,
                        text=f" {r_label} ",
                        height=20,
                        corner_radius=5,
                        fg_color=r_pill_bg,
                        text_color=r_accent,
                        font=("Arial", 10, "bold")
                    ).pack(side="left", padx=(10, 0))

                    # Right-aligned TUT & Peak Angle telemetry
                    r_tut = float(r.get("tut_seconds", 0.0))
                    r_ang = r.get("peak_angle")
                    telemetry_parts = []
                    if r_tut > 0:
                        telemetry_parts.append(f"TUT: {r_tut:.1f}s")
                    if r_ang is not None:
                        telemetry_parts.append(f"Peak: {r_ang:.0f}°")
                    telemetry_txt = "   |   ".join(telemetry_parts) if telemetry_parts else "--"

                    ctk.CTkLabel(
                        rep_item,
                        text=telemetry_txt,
                        font=("Arial", 11, "bold"),
                        text_color=MINT if telemetry_parts else GRAY
                    ).pack(side="right", padx=12)
            else:
                ctk.CTkLabel(
                    row_frame,
                    text="No repetitions recorded in this set.",
                    font=("Arial", 12),
                    text_color=GRAY
                ).pack(anchor="w", padx=18, pady=(0, 14))

        ctk.CTkFrame(sets_card, height=12, fg_color="transparent").pack()

        # 6. COACHING TAKEAWAY
        insight_card = self.card(scroll)
        insight_card.pack(fill="x", pady=(0, 18))

        avg_ecc_per_rep = (ecc_total / total_done) if (tut_total > 0 and total_done > 0) else 0.0

        if total_done == 0:
            coaching_tip = (
                "No reps were tracked during this session. Make sure to click "
                "START POSE TRACKING and keep your tracked joints inside the "
                "camera frame before starting your first rep."
            )
        elif ended_early or sets_skipped > 0:
            coaching_tip = (
                f"You completed {completion_pct}% of your planned volume with a "
                f"{form_score}% form score. If fatigue cut the session short, "
                f"try reducing your target sets or lowering the weight slightly "
                f"next time to finish every set with clean form."
            )
        elif wrong > correct:
            coaching_tip = ex_cfg.get(
                "coaching_wrong_tip",
                "Focus on controlled full range of motion on every repetition."
            )
        elif tut_total > 0 and avg_ecc_per_rep < 1.2:
            coaching_tip = (
                f"Your form accuracy was solid ({form_score}%), but your eccentric lowering "
                f"averaged only {avg_ecc_per_rep:.1f}s per rep. Slow the lowering phase to "
                f"2.0–2.5 seconds to maximize mechanical tension and joint control."
            )
        elif intermediate >= correct:
            coaching_tip = (
                "Most of your reps landed in the Intermediate zone—you are close "
                "to full range of motion. Pause briefly at peak contraction on "
                "each rep to convert Intermediate reps into Correct reps."
            )
        else:
            tut_note = (
                f" with {round(tut_total, 1)}s total Time Under Tension ({avg_tut_per_rep}s/rep)"
                if tut_total > 0
                else ""
            )
            coaching_tip = (
                f"Strong consistency across all {target_sets} sets ({form_score}% "
                f"form score, {formatted_volume} {unit_label} total volume{tut_note}). You "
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

        # 7. NAVIGATION BUTTONS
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

    # =====================================================
    # COMMON UI HELPERS & PERSISTENT SIDEBAR SHELL
    # =====================================================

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

    def build_app_shell(
        self,
        active_nav,
        page_title,
        subtitle=""
    ):
        shell = ctk.CTkFrame(self, fg_color="transparent")
        shell.pack(fill="both", expand=True)

        # LEFT PERSISTENT NAVIGATION SIDEBAR
        sidebar = ctk.CTkFrame(
            shell,
            width=235,
            fg_color=SIDEBAR_BG,
            corner_radius=0,
            border_width=1,
            border_color=BORDER
        )
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        brand_box = ctk.CTkFrame(sidebar, fg_color="transparent")
        brand_box.pack(fill="x", padx=20, pady=(24, 18))

        ctk.CTkLabel(
            brand_box,
            text="RAIDER",
            font=("Arial", 22, "bold"),
            text_color=WHITE
        ).pack(anchor="w")

        ctk.CTkLabel(
            brand_box,
            text="TRAINER",
            font=("Arial", 22, "bold"),
            text_color=MINT
        ).pack(anchor="w")

        ctk.CTkFrame(
            sidebar,
            height=1,
            fg_color=BORDER
        ).pack(fill="x", padx=18, pady=(0, 14))

        nav_items = [
            ("dashboard", "Dashboard", self.show_dashboard),
            ("goals", "Weekly Goals", self.show_weekly_goals),
            ("trends", "Progress & Trends", self.show_progress_trends),
            ("routines", "Saved Routines", self.show_routines),
            ("history", "Workout History", self.show_history),
            ("password", "Account Security", self.show_change_password),
        ]

        for key, label_txt, nav_cmd in nav_items:
            is_active = active_nav == key
            nav_btn = ctk.CTkButton(
                sidebar,
                text=f"  {label_txt}",
                command=nav_cmd,
                anchor="w",
                height=42,
                corner_radius=10,
                fg_color="#183A2D" if is_active else "transparent",
                hover_color="#214A3A" if is_active else CARD_LIGHT,
                border_width=1 if is_active else 0,
                border_color=GREEN if is_active else BORDER,
                text_color=MINT if is_active else GRAY,
                font=("Arial", 13, "bold" if is_active else "normal")
            )
            nav_btn.pack(fill="x", padx=14, pady=4)

        # BOTTOM PROFILE & LOGOUT CARD
        bottom_box = ctk.CTkFrame(sidebar, fg_color="transparent")
        bottom_box.pack(side="bottom", fill="x", padx=14, pady=18)

        user_pill = ctk.CTkFrame(
            bottom_box,
            fg_color=CARD,
            corner_radius=10,
            border_width=1,
            border_color=BORDER
        )
        user_pill.pack(fill="x", pady=(0, 10))

        ctk.CTkLabel(
            user_pill,
            text="SIGNED IN AS",
            font=("Arial", 9, "bold"),
            text_color=GRAY
        ).pack(anchor="w", padx=14, pady=(10, 1))

        ctk.CTkLabel(
            user_pill,
            text=str(self.current_user or "Athlete"),
            font=("Arial", 14, "bold"),
            text_color=WHITE
        ).pack(anchor="w", padx=14, pady=(0, 10))

        ctk.CTkButton(
            bottom_box,
            text="Log Out",
            command=self.logout,
            height=40,
            corner_radius=10,
            fg_color="#3D1F23",
            hover_color="#542A30",
            border_width=1,
            border_color="#5E2D33",
            text_color=RED,
            font=("Arial", 13, "bold")
        ).pack(fill="x")

        # RIGHT MAIN CONTENT WORKSPACE
        workspace = ctk.CTkFrame(shell, fg_color="transparent")
        workspace.pack(side="right", fill="both", expand=True)

        header = ctk.CTkFrame(workspace, fg_color="transparent")
        header.pack(fill="x", padx=36, pady=(24, 10))

        ctk.CTkLabel(
            header,
            text=page_title,
            font=("Arial", 28, "bold"),
            text_color=WHITE
        ).pack(anchor="w")

        if subtitle:
            ctk.CTkLabel(
                header,
                text=subtitle,
                font=("Arial", 13),
                text_color=GRAY
            ).pack(anchor="w", pady=(3, 0))

        return workspace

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
        username = self.username_entry.get().strip()
        password = self.password_entry.get()

        if not username or not password:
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
            user["attempts"] = user.get("attempts", 0) + 1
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
            and re.search(r"[A-Z]", password)
            and re.search(r"[a-z]", password)
            and re.search(r"\d", password)
            and re.search(r"[^A-Za-z0-9]", password)
        )

    def create_account(self):
        username = self.new_username.get().strip()
        password = self.new_password.get()
        confirm = self.confirm_password.get()

        if not re.fullmatch(r"[a-z]{8}", username):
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
            "attempts": 0,
            "weekly_goal": 3
        }
        self.save_users()

        self.current_user = username
        self.show_dashboard()

    # =====================================================
    # CHANGE PASSWORD & DASHBOARD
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
            parent_container = self
        else:
            parent_container = self.build_app_shell(
                "password",
                "Account Security",
                "Update your 12-character password to keep your account protected."
            )

        card = self.card(parent_container)
        card.configure(
            width=520,
            height=480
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

        longest = 1
        run = 1
        for idx in range(1, len(sorted_dates)):
            if (sorted_dates[idx] - sorted_dates[idx - 1]).days == 1:
                run += 1
                longest = max(longest, run)
            else:
                run = 1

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

    def get_user_weekly_goals(self):
        user_rec = self.users.get(self.current_user, {})
        normalized = self.normalize_user_record(user_rec)
        return normalized["weekly_goals"]

    def compute_weekly_progress(self, user_history):
        today = datetime.now().date()
        week_start = today - timedelta(days=today.weekday())  # Monday
        week_end = week_start + timedelta(days=6)

        weekly_records = []
        for record in user_history:
            raw_date = str(record.get("date", "")).strip()
            for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%m-%d-%Y"):
                try:
                    parsed = datetime.strptime(raw_date, fmt).date()
                    if week_start <= parsed <= week_end:
                        weekly_records.append(record)
                    break
                except ValueError:
                    continue

        goals = self.get_user_weekly_goals()
        workouts_goal = max(1, int(goals.get("workouts", 3)))

        total_reps = 0
        total_correct = 0
        total_intermediate = 0
        total_vol_lb = 0.0

        ex_actuals = {
            ex: {"sessions": 0, "max_weight_lb": 0.0, "volume_lb": 0.0}
            for ex in EXERCISE_NAMES
        }

        for r in weekly_records:
            c = int(r.get("correct", 0))
            i = int(r.get("intermediate", 0))
            w = int(r.get("wrong", 0))
            reps_done = c + i + w

            total_reps += reps_done
            total_correct += c
            total_intermediate += i

            parts = str(r.get("weight", "0 lb")).split()
            try:
                raw_wt = float(parts[0])
            except (ValueError, IndexError):
                raw_wt = 0.0
            unit = parts[1].lower() if len(parts) > 1 else "lb"
            wt_lb = raw_wt * 2.20462 if unit == "kg" else raw_wt
            vol_lb = wt_lb * reps_done
            total_vol_lb += vol_lb

            ex = r.get("exercise")
            if ex in ex_actuals:
                ex_actuals[ex]["sessions"] += 1
                ex_actuals[ex]["volume_lb"] += vol_lb
                if reps_done > 0 and wt_lb > ex_actuals[ex]["max_weight_lb"]:
                    ex_actuals[ex]["max_weight_lb"] = wt_lb

        avg_form = (
            round(((total_correct + 0.5 * total_intermediate) / total_reps) * 100)
            if total_reps > 0
            else 0
        )

        return {
            "workouts_done": len(weekly_records),
            "workouts_goal": workouts_goal,
            "total_reps": total_reps,
            "total_vol_lb": total_vol_lb,
            "avg_form": avg_form,
            "exercises": ex_actuals,
            "goals": goals,
            "week_start": week_start,
            "week_end": week_end,
        }

    def adjust_weekly_goal(self, delta):
        if not self.current_user or self.current_user not in self.users:
            return
        user_rec = self.users[self.current_user]
        goals = self.get_user_weekly_goals()
        new_goal = max(1, int(goals.get("workouts", 3)) + delta)
        goals["workouts"] = new_goal
        user_rec["weekly_goal"] = new_goal
        user_rec["weekly_goals"] = goals
        self.save_users()
        self.render_weekly_goal_ring()

    def render_weekly_goal_ring(self):
        if (
            getattr(self, "goal_ring_canvas", None) is None
            or not self.goal_ring_canvas.winfo_exists()
        ):
            return

        user_history = [
            w for w in self.history
            if w.get("username") == self.current_user
        ]
        prog = self.compute_weekly_progress(user_history)
        done = prog["workouts_done"]
        goal = prog["workouts_goal"]
        pct = min(1.0, done / max(1, goal))

        canvas = self.goal_ring_canvas
        canvas.delete("all")

        canvas.create_oval(
            12,
            12,
            108,
            108,
            outline=CARD_LIGHT,
            width=10
        )

        if pct > 0:
            extent = -359.9 if pct >= 1.0 else -(pct * 360.0)
            arc_color = SUCCESS if done >= goal else MINT
            canvas.create_arc(
                12,
                12,
                108,
                108,
                start=90,
                extent=extent,
                style="arc",
                outline=arc_color,
                width=10
            )

        count_font_size = 15 if (done >= 100 or goal >= 100) else 18
        canvas.create_text(
            60,
            54,
            text=f"{done}/{goal}",
            fill=WHITE,
            font=("Arial", count_font_size, "bold")
        )
        canvas.create_text(
            60,
            74,
            text="THIS WEEK",
            fill=GRAY,
            font=("Arial", 8, "bold")
        )

        if (
            getattr(self, "goal_status_label", None) is not None
            and self.goal_status_label.winfo_exists()
        ):
            if done >= goal:
                msg = f"Goal hit! ({done}/{goal} workouts)"
                col = SUCCESS
            else:
                rem = goal - done
                msg = f"{rem} more to hit {goal}/wk"
                col = MINT
            self.goal_status_label.configure(text=msg, text_color=col)

    # =====================================================
    # GRANULAR WEEKLY GOALS PAGE
    # =====================================================

    def show_weekly_goals(self):
        self.clear_screen()

        user_history = [
            w for w in self.history
            if w.get("username") == self.current_user
        ]
        prog = self.compute_weekly_progress(user_history)
        goals = prog["goals"]
        wk_range = (
            f"{prog['week_start'].strftime('%b %d')} – "
            f"{prog['week_end'].strftime('%b %d, %Y')}"
        )

        workspace = self.build_app_shell(
            "goals",
            "Weekly Training Goals",
            f"Active week: {wk_range} (Mon–Sun)  •  Customize overall & per-exercise targets."
        )

        self.goals_message = ctk.CTkLabel(
            workspace,
            text="",
            font=("Arial", 13, "bold"),
            text_color=SUCCESS
        )
        self.goals_message.pack(pady=(2, 4))

        scroll = ctk.CTkScrollableFrame(
            workspace,
            fg_color="transparent"
        )
        scroll.pack(
            fill="both",
            expand=True,
            padx=36,
            pady=(4, 24)
        )

        # SECTION 1: OVERALL WEEKLY TARGETS
        overall_card = self.card(scroll)
        overall_card.pack(fill="x", pady=(0, 14))

        ctk.CTkLabel(
            overall_card,
            text="OVERALL WEEKLY TARGETS",
            font=("Arial", 15, "bold"),
            text_color=WHITE
        ).pack(anchor="w", padx=24, pady=(18, 4))

        ctk.CTkLabel(
            overall_card,
            text="Set 0 on optional targets (Reps, Volume, or Form Score) to disable them.",
            font=("Arial", 12),
            text_color=GRAY
        ).pack(anchor="w", padx=24, pady=(0, 14))

        overall_grid = ctk.CTkFrame(overall_card, fg_color="transparent")
        overall_grid.pack(fill="x", padx=24, pady=(0, 18))

        vol_unit = goals.get("volume_unit", "lb")
        actual_vol_disp = (
            round(prog["total_vol_lb"] / 2.20462, 1)
            if vol_unit == "kg"
            else round(prog["total_vol_lb"], 1)
        )
        target_vol_val = float(goals.get("total_volume", 0.0))
        fmt_target_vol = (
            int(target_vol_val)
            if target_vol_val.is_integer()
            else round(target_vol_val, 1)
        )

        overall_specs = [
            (
                "workouts",
                "WORKOUTS / WEEK",
                str(goals.get("workouts", 3)),
                prog["workouts_done"],
                float(goals.get("workouts", 3)),
                f"{prog['workouts_done']} / {goals.get('workouts', 3)} sessions",
                None
            ),
            (
                "total_reps",
                "TOTAL WEEKLY REPS",
                str(goals.get("total_reps", 0)),
                prog["total_reps"],
                float(goals.get("total_reps", 0)),
                f"{prog['total_reps']} / {goals.get('total_reps', 0)} reps"
                if goals.get("total_reps", 0) > 0
                else f"{prog['total_reps']} reps (no target)",
                None
            ),
            (
                "total_volume",
                "TOTAL WEEKLY VOLUME",
                str(fmt_target_vol),
                actual_vol_disp,
                target_vol_val,
                f"{actual_vol_disp:g} / {fmt_target_vol} {vol_unit}"
                if target_vol_val > 0
                else f"{actual_vol_disp:g} {vol_unit} (no target)",
                vol_unit
            ),
            (
                "min_form_score",
                "MIN FORM SCORE (%)",
                str(goals.get("min_form_score", 0)),
                prog["avg_form"],
                float(goals.get("min_form_score", 0)),
                f"{prog['avg_form']}% / {goals.get('min_form_score', 0)}%"
                if goals.get("min_form_score", 0) > 0
                else f"{prog['avg_form']}% avg (no target)",
                None
            ),
        ]

        self.overall_goal_inputs = {}

        for idx, (key, title_txt, init_val, actual_v, target_v, status_txt, unit_val) in enumerate(overall_specs):
            box = ctk.CTkFrame(
                overall_grid,
                fg_color=CARD_LIGHT,
                corner_radius=12,
                border_width=1,
                border_color=BORDER
            )
            box.pack(
                side="left",
                fill="both",
                expand=True,
                padx=(0 if idx == 0 else 6, 0 if idx == 3 else 6)
            )

            ctk.CTkLabel(
                box,
                text=title_txt,
                font=("Arial", 10, "bold"),
                text_color=MINT
            ).pack(anchor="w", padx=14, pady=(12, 6))

            input_row = ctk.CTkFrame(box, fg_color="transparent")
            input_row.pack(fill="x", padx=14, pady=(0, 8))

            entry = ctk.CTkEntry(
                input_row,
                width=95 if unit_val else 135,
                height=34,
                fg_color=CARD,
                border_color=BORDER,
                text_color=WHITE,
                font=("Arial", 13, "bold")
            )
            entry.insert(0, init_val)
            entry.pack(side="left")

            unit_seg = None
            if unit_val:
                unit_seg = ctk.CTkSegmentedButton(
                    input_row,
                    values=["lb", "kg"],
                    width=74,
                    height=34,
                    fg_color=CARD,
                    selected_color=GREEN,
                    selected_hover_color=GREEN_HOVER,
                    unselected_color=CARD,
                    text_color=WHITE
                )
                unit_seg.set(unit_val)
                unit_seg.pack(side="left", padx=(6, 0))

            self.overall_goal_inputs[key] = (entry, unit_seg)

            ratio = (
                min(1.0, actual_v / target_v)
                if target_v > 0
                else (1.0 if actual_v > 0 else 0.0)
            )
            pbar = ctk.CTkProgressBar(
                box,
                height=8,
                corner_radius=4,
                fg_color=CARD,
                progress_color=SUCCESS if (target_v > 0 and actual_v >= target_v) else MINT
            )
            pbar.set(ratio)
            pbar.pack(fill="x", padx=14, pady=(0, 4))

            ctk.CTkLabel(
                box,
                text=status_txt,
                font=("Arial", 11),
                text_color=SUCCESS if (target_v > 0 and actual_v >= target_v) else GRAY
            ).pack(anchor="w", padx=14, pady=(0, 12))

        # SECTION 2: PER-EXERCISE WEEKLY TARGETS (WEIGHT, VOLUME, SESSIONS)
        ex_section_card = self.card(scroll)
        ex_section_card.pack(fill="x", pady=(0, 16))

        ctk.CTkLabel(
            ex_section_card,
            text="PER-EXERCISE WEEKLY TARGETS",
            font=("Arial", 15, "bold"),
            text_color=WHITE
        ).pack(anchor="w", padx=24, pady=(18, 4))

        ctk.CTkLabel(
            ex_section_card,
            text="Customize weekly sessions, target working weight, and weekly volume independently for each lift.",
            font=("Arial", 12),
            text_color=GRAY
        ).pack(anchor="w", padx=24, pady=(0, 14))

        self.exercise_goal_inputs = {}
        ex_goals_cfg = goals.get("exercises", {})
        ex_actuals_map = prog["exercises"]

        for ex_name in EXERCISE_NAMES:
            g_cfg = ex_goals_cfg.get(ex_name, {})
            act = ex_actuals_map.get(
                ex_name,
                {"sessions": 0, "max_weight_lb": 0.0, "volume_lb": 0.0}
            )

            ex_row = ctk.CTkFrame(
                ex_section_card,
                fg_color=CARD_LIGHT,
                corner_radius=12,
                border_width=1,
                border_color=BORDER
            )
            ex_row.pack(fill="x", padx=24, pady=6)

            header_line = ctk.CTkFrame(ex_row, fg_color="transparent")
            header_line.pack(fill="x", padx=18, pady=(12, 8))

            ctk.CTkLabel(
                header_line,
                text=ex_name.upper(),
                font=("Arial", 15, "bold"),
                text_color=MINT
            ).pack(side="left")

            w_unit = g_cfg.get("weight_unit", "lb")
            v_unit = g_cfg.get("volume_unit", "lb")

            act_wt_disp = (
                round(act["max_weight_lb"] / 2.20462, 1)
                if w_unit == "kg"
                else round(act["max_weight_lb"], 1)
            )
            act_vol_disp = (
                round(act["volume_lb"] / 2.20462, 1)
                if v_unit == "kg"
                else round(act["volume_lb"], 1)
            )

            ctk.CTkLabel(
                header_line,
                text=(
                    f"This week: {act['sessions']} session(s)  •  "
                    f"Top weight: {act_wt_disp:g} {w_unit}  •  "
                    f"Volume: {act_vol_disp:g} {v_unit}"
                ),
                font=("Arial", 12, "bold"),
                text_color=GRAY
            ).pack(side="right")

            fields_row = ctk.CTkFrame(ex_row, fg_color="transparent")
            fields_row.pack(fill="x", padx=18, pady=(0, 14))

            # 1. Target Sessions
            s_col = ctk.CTkFrame(fields_row, fg_color="transparent")
            s_col.pack(side="left", fill="x", expand=True, padx=(0, 10))
            ctk.CTkLabel(
                s_col,
                text="Target Sessions / wk",
                font=("Arial", 11, "bold"),
                text_color=GRAY
            ).pack(anchor="w", pady=(0, 4))
            sess_entry = ctk.CTkEntry(
                s_col,
                width=140,
                height=34,
                fg_color=CARD,
                border_color=BORDER,
                text_color=WHITE
            )
            sess_entry.insert(0, str(g_cfg.get("sessions", 0)))
            sess_entry.pack(anchor="w")

            # 2. Target Max Weight
            w_col = ctk.CTkFrame(fields_row, fg_color="transparent")
            w_col.pack(side="left", fill="x", expand=True, padx=10)
            ctk.CTkLabel(
                w_col,
                text="Target Weight",
                font=("Arial", 11, "bold"),
                text_color=GRAY
            ).pack(anchor="w", pady=(0, 4))
            w_in = ctk.CTkFrame(w_col, fg_color="transparent")
            w_in.pack(anchor="w")
            wt_val = float(g_cfg.get("target_weight", 0.0))
            wt_entry = ctk.CTkEntry(
                w_in,
                width=110,
                height=34,
                fg_color=CARD,
                border_color=BORDER,
                text_color=WHITE
            )
            wt_entry.insert(0, str(int(wt_val) if wt_val.is_integer() else wt_val))
            wt_entry.pack(side="left")
            wt_unit_seg = ctk.CTkSegmentedButton(
                w_in,
                values=["lb", "kg"],
                width=76,
                height=34,
                fg_color=CARD,
                selected_color=GREEN,
                selected_hover_color=GREEN_HOVER,
                unselected_color=CARD,
                text_color=WHITE
            )
            wt_unit_seg.set(w_unit)
            wt_unit_seg.pack(side="left", padx=(6, 0))

            # 3. Target Weekly Volume
            v_col = ctk.CTkFrame(fields_row, fg_color="transparent")
            v_col.pack(side="left", fill="x", expand=True, padx=(10, 0))
            ctk.CTkLabel(
                v_col,
                text="Target Weekly Volume",
                font=("Arial", 11, "bold"),
                text_color=GRAY
            ).pack(anchor="w", pady=(0, 4))
            v_in = ctk.CTkFrame(v_col, fg_color="transparent")
            v_in.pack(anchor="w")
            vol_val = float(g_cfg.get("target_volume", 0.0))
            vol_entry = ctk.CTkEntry(
                v_in,
                width=110,
                height=34,
                fg_color=CARD,
                border_color=BORDER,
                text_color=WHITE
            )
            vol_entry.insert(0, str(int(vol_val) if vol_val.is_integer() else vol_val))
            vol_entry.pack(side="left")
            vol_unit_seg = ctk.CTkSegmentedButton(
                v_in,
                values=["lb", "kg"],
                width=76,
                height=34,
                fg_color=CARD,
                selected_color=GREEN,
                selected_hover_color=GREEN_HOVER,
                unselected_color=CARD,
                text_color=WHITE
            )
            vol_unit_seg.set(v_unit)
            vol_unit_seg.pack(side="left", padx=(6, 0))

            self.exercise_goal_inputs[ex_name] = {
                "sessions": sess_entry,
                "weight": wt_entry,
                "weight_unit": wt_unit_seg,
                "volume": vol_entry,
                "volume_unit": vol_unit_seg,
            }

        ctk.CTkFrame(ex_section_card, height=12, fg_color="transparent").pack()

        # SAVE BUTTON ROW
        save_row = ctk.CTkFrame(scroll, fg_color="transparent")
        save_row.pack(pady=(2, 16))

        self.button(
            save_row,
            "SAVE WEEKLY GOALS",
            self.save_weekly_goals,
            width=260,
            color=GREEN
        ).pack(side="left", padx=8)

        ctk.CTkButton(
            save_row,
            text="BACK TO DASHBOARD",
            command=self.show_dashboard,
            width=210,
            height=48,
            corner_radius=12,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            border_width=1,
            border_color=BORDER,
            text_color=MINT,
            font=("Arial", 14, "bold")
        ).pack(side="left", padx=8)

    def save_weekly_goals(self):
        if not self.current_user or self.current_user not in self.users:
            return

        try:
            workouts_t = int(self.overall_goal_inputs["workouts"][0].get().strip())
            reps_t = int(self.overall_goal_inputs["total_reps"][0].get().strip())
            vol_t = float(self.overall_goal_inputs["total_volume"][0].get().strip())
            vol_u = self.overall_goal_inputs["total_volume"][1].get()
            form_t = int(self.overall_goal_inputs["min_form_score"][0].get().strip())

            if workouts_t < 1:
                raise ValueError("Workouts per week must be at least 1.")
            if reps_t < 0 or vol_t < 0:
                raise ValueError("Reps and volume targets cannot be negative.")
            if form_t < 0 or form_t > 100:
                raise ValueError("Form score target must be between 0 and 100%.")

            ex_goals = {}
            for ex_name, widgets in self.exercise_goal_inputs.items():
                s_val = int(widgets["sessions"].get().strip())
                w_val = float(widgets["weight"].get().strip())
                v_val = float(widgets["volume"].get().strip())
                if s_val < 0 or w_val < 0 or v_val < 0:
                    raise ValueError(f"{ex_name} targets cannot be negative.")
                ex_goals[ex_name] = {
                    "sessions": s_val,
                    "target_weight": round(w_val, 2),
                    "weight_unit": widgets["weight_unit"].get(),
                    "target_volume": round(v_val, 2),
                    "volume_unit": widgets["volume_unit"].get(),
                }
        except ValueError as err:
            self.goals_message.configure(
                text=f"Invalid input: {err}",
                text_color=RED
            )
            return

        user_rec = self.users[self.current_user]
        user_rec["weekly_goal"] = workouts_t
        user_rec["weekly_goals"] = {
            "workouts": workouts_t,
            "total_reps": reps_t,
            "total_volume": round(vol_t, 2),
            "volume_unit": vol_u,
            "min_form_score": form_t,
            "exercises": ex_goals,
        }
        self.save_users()

        self.show_weekly_goals()
        if (
            getattr(self, "goals_message", None) is not None
            and self.goals_message.winfo_exists()
        ):
            self.goals_message.configure(
                text="Weekly training goals saved!",
                text_color=SUCCESS
            )

    def compute_user_personal_records(self, user_history):
        prs = {}

        for ex in EXERCISE_NAMES:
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

        workspace = self.build_app_shell(
            "dashboard",
            f"Welcome back, {self.current_user}",
            "Monitor your weekly goal, personal records, streak, and launch a tracked session."
        )

        # USER METRICS & STREAK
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

        # TOP ROW: WEEKLY GOAL RING CARD + 4 KPI METRIC CARDS
        top_overview = ctk.CTkFrame(
            workspace,
            fg_color="transparent"
        )
        top_overview.pack(
            fill="x",
            padx=36,
            pady=(4, 12)
        )

        goal_card = self.card(top_overview)
        goal_card.configure(width=365, height=136)
        goal_card.pack(side="left", padx=(0, 10))
        goal_card.pack_propagate(False)

        self.goal_ring_canvas = ctk.CTkCanvas(
            goal_card,
            width=120,
            height=120,
            bg=CARD,
            highlightthickness=0
        )
        self.goal_ring_canvas.pack(side="left", padx=(10, 4), pady=8)

        goal_info = ctk.CTkFrame(goal_card, fg_color="transparent")
        goal_info.pack(
            side="left",
            fill="both",
            expand=True,
            padx=(4, 12),
            pady=12
        )

        ctk.CTkLabel(
            goal_info,
            text="WEEKLY GOAL",
            font=("Arial", 10, "bold"),
            text_color=GRAY
        ).pack(anchor="w")

        self.goal_status_label = ctk.CTkLabel(
            goal_info,
            text="",
            font=("Arial", 12, "bold"),
            text_color=MINT,
            wraplength=205,
            justify="left"
        )
        self.goal_status_label.pack(anchor="w", pady=(4, 8))

        goal_btn_row = ctk.CTkFrame(goal_info, fg_color="transparent")
        goal_btn_row.pack(anchor="w")

        ctk.CTkButton(
            goal_btn_row,
            text="-",
            command=lambda: self.adjust_weekly_goal(-1),
            width=28,
            height=26,
            corner_radius=6,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            text_color=WHITE,
            font=("Arial", 13, "bold")
        ).pack(side="left", padx=(0, 4))

        ctk.CTkLabel(
            goal_btn_row,
            text="Target/wk",
            font=("Arial", 10),
            text_color=GRAY
        ).pack(side="left", padx=(0, 4))

        ctk.CTkButton(
            goal_btn_row,
            text="+",
            command=lambda: self.adjust_weekly_goal(1),
            width=28,
            height=26,
            corner_radius=6,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            text_color=WHITE,
            font=("Arial", 13, "bold")
        ).pack(side="left")

        ctk.CTkButton(
            goal_btn_row,
            text="CUSTOMIZE →",
            command=self.show_weekly_goals,
            width=92,
            height=26,
            corner_radius=6,
            fg_color="#183A2D",
            hover_color="#214A3A",
            border_width=1,
            border_color=GREEN,
            text_color=MINT,
            font=("Arial", 10, "bold")
        ).pack(side="left", padx=(8, 0))

        self.render_weekly_goal_ring()

        stats_grid = ctk.CTkFrame(top_overview, fg_color="transparent")
        stats_grid.pack(side="left", fill="both", expand=True)

        metrics = [
            ("WORKOUTS", str(total_workouts), "All sessions", MINT),
            ("TOTAL REPS", str(total_reps), "Tracked reps", WHITE),
            ("FORM SCORE", form_score_text, "Weighted avg", SUCCESS),
            (
                "STREAK",
                streak_value_txt,
                streak_sub_txt,
                ORANGE if current_streak > 0 else GRAY
            )
        ]

        for idx, (label_txt, value_txt, sub_txt, accent_color) in enumerate(metrics):
            metric_card = self.card(stats_grid)
            metric_card.configure(height=136)
            metric_card.pack(
                side="left",
                fill="both",
                expand=True,
                padx=(0 if idx == 0 else 5, 0 if idx == len(metrics) - 1 else 5)
            )
            metric_card.pack_propagate(False)

            ctk.CTkLabel(
                metric_card,
                text=label_txt,
                font=("Arial", 10, "bold"),
                text_color=GRAY
            ).pack(
                anchor="w",
                padx=16,
                pady=(18, 4)
            )

            ctk.CTkLabel(
                metric_card,
                text=value_txt,
                font=("Arial", 24, "bold"),
                text_color=accent_color
            ).pack(
                anchor="w",
                padx=16
            )

            ctk.CTkLabel(
                metric_card,
                text=sub_txt,
                font=("Arial", 11),
                text_color=GRAY
            ).pack(
                anchor="w",
                padx=16,
                pady=(4, 12)
            )

        # PERSONAL RECORDS (PRs) 3-COLUMN GRID
        prs = self.compute_user_personal_records(user_history)

        pr_grid = ctk.CTkFrame(
            workspace,
            fg_color="transparent"
        )
        pr_grid.pack(
            fill="x",
            padx=36,
            pady=(0, 10)
        )
        for col_idx in range(3):
            pr_grid.grid_columnconfigure(col_idx, weight=1, uniform="pr_cols")

        for idx, ex_name in enumerate(EXERCISE_NAMES):
            r_idx, c_idx = divmod(idx, 3)
            ex_pr = prs[ex_name]
            pr_card = self.card(pr_grid)
            pr_card.grid(
                row=r_idx,
                column=c_idx,
                sticky="ew",
                padx=(0 if c_idx == 0 else 6, 0 if c_idx == 2 else 6),
                pady=(0 if r_idx == 0 else 6, 0)
            )

            pr_top = ctk.CTkFrame(pr_card, fg_color="transparent")
            pr_top.pack(fill="x", padx=16, pady=(10, 2))

            ctk.CTkLabel(
                pr_top,
                text=f"{ex_name.upper()} PRs",
                font=("Arial", 11, "bold"),
                text_color=MINT
            ).pack(side="left")

            ctk.CTkLabel(
                pr_top,
                text=f"{ex_pr['sessions']} session(s)",
                font=("Arial", 10),
                text_color=GRAY
            ).pack(side="right")

            ctk.CTkLabel(
                pr_card,
                text=(
                    f"Max: {ex_pr['max_weight']}  •  "
                    f"Vol: {ex_pr['max_volume']}  •  "
                    f"Form: {ex_pr['best_score']}"
                ),
                font=("Arial", 11, "bold"),
                text_color=WHITE
            ).pack(anchor="w", padx=16, pady=(0, 10))

        # PRIMARY ACTION CARDS (2x3 Grid driven by EXERCISES registry)
        cards_grid = ctk.CTkFrame(
            workspace,
            fg_color="transparent"
        )
        cards_grid.pack(
            fill="both",
            expand=True,
            padx=36,
            pady=(2, 20)
        )
        for col_idx in range(3):
            cards_grid.grid_columnconfigure(col_idx, weight=1, uniform="ex_cols")
        total_rows = (len(EXERCISE_NAMES) + 2) // 3
        for row_idx in range(total_rows):
            cards_grid.grid_rowconfigure(row_idx, weight=1)

        for idx, ex_name in enumerate(EXERCISE_NAMES):
            r_idx, c_idx = divmod(idx, 3)
            cfg = EXERCISES[ex_name]
            action_card = self.card(cards_grid)
            action_card.grid(
                row=r_idx,
                column=c_idx,
                sticky="nsew",
                padx=(0 if c_idx == 0 else 6, 0 if c_idx == 2 else 6),
                pady=(0 if r_idx == 0 else 8, 0)
            )

            ctk.CTkLabel(
                action_card,
                text=cfg["upper"],
                font=("Arial", 18, "bold"),
                text_color=WHITE
            ).pack(
                anchor="w",
                padx=20,
                pady=(14, 4)
            )

            ctk.CTkLabel(
                action_card,
                text=cfg["short_desc"],
                font=("Arial", 12),
                text_color=GRAY,
                wraplength=245,
                justify="left"
            ).pack(
                anchor="w",
                padx=20,
                pady=(0, 8)
            )

            btn = ctk.CTkButton(
                action_card,
                text=cfg["button_text"],
                command=lambda e=ex_name: self.show_workout_setup(e),
                height=38,
                corner_radius=10,
                fg_color=GREEN,
                hover_color=GREEN_HOVER,
                text_color=WHITE,
                font=("Arial", 12, "bold")
            )
            btn.pack(
                side="bottom",
                fill="x",
                padx=20,
                pady=(4, 14)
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
            lambda: self.save_setup(exercise),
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
        entry.insert(0, default)
        entry.pack(pady=(4, 12))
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
                "routine_id": secrets.token_hex(8),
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
            reps = int(self.reps.get())
            rest = int(self.rest.get())
            sets = int(self.sets.get())

            if reps < 1 or rest < 1 or sets < 1:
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
    # INTERACTIVE ANIMATED FORM GUIDE
    # =====================================================

    # =====================================================
    # 3D ANTHROPOMETRIC FORM GUIDE (360° ORBIT & BODY PROFILE)
    # =====================================================

    def get_user_body_profile(self):
        user_rec = self.users.get(self.current_user, {})
        normalized = self.normalize_user_record(user_rec)
        return dict(normalized["body_profile"])

    def show_correct_form(self):
        self.clear_screen()

        self.top_bar(
            "3D Biomechanical Form Guide",
            self.show_dashboard
        )

        token = self.screen_token
        exercise = self.workout.get("exercise", EXERCISE_NAMES[0])
        cfg = EXERCISES.get(exercise, {})
        title = cfg.get("upper", exercise.upper())
        guide_data = cfg.get("guide", {})

        body_profile = self.get_user_body_profile()

        # Default best viewing yaw per exercise (can be rotated 360° anytime)
        default_yaw = (
            -45.0 if exercise in ("Bicep Curl", "Hammer Curl", "Front Raise", "Squat")
            else 0.0
        )

        main = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )
        main.pack(
            fill="both",
            expand=True,
            padx=36,
            pady=(6, 22)
        )

        # LEFT PANEL: 3D ARTICULATED HUMAN MANNEQUIN + 360° CAMERA CONTROLS
        left_card = self.card(main)
        left_card.pack(
            side="left",
            fill="both",
            expand=True,
            padx=(0, 10)
        )

        anim_header = ctk.CTkFrame(
            left_card,
            fg_color="transparent"
        )
        anim_header.pack(
            fill="x",
            padx=20,
            pady=(14, 6)
        )

        ctk.CTkLabel(
            anim_header,
            text="3D ANATOMICAL MODEL",
            font=("Arial", 14, "bold"),
            text_color=MINT
        ).pack(side="left")

        phase_badge = ctk.CTkLabel(
            anim_header,
            text="  CONTROLLED TEMPO  ",
            height=26,
            corner_radius=8,
            fg_color="#183A2D",
            text_color=SUCCESS,
            font=("Arial", 11, "bold")
        )
        phase_badge.pack(side="right")

        anim_canvas = ctk.CTkCanvas(
            left_card,
            bg="#080C0A",
            highlightthickness=1,
            highlightbackground=BORDER
        )
        anim_canvas.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=(2, 8)
        )

        anim_state = {
            "playing": True,
            "slow_mo": False,
            "phase_t": 0.0,
            "last_tick": time.time(),
            "yaw": default_yaw,
            "pitch": 12.0,
            "drag_x": None,
            "drag_y": None,
        }

        # MULTI-ANGLE PRESET BAR (Left Side, Left Diag, Front, Right Diag, Right Side)
        angle_bar = ctk.CTkFrame(
            left_card,
            fg_color="transparent"
        )
        angle_bar.pack(
            fill="x",
            padx=20,
            pady=(2, 6)
        )

        angle_presets = [
            ("Left Side", -90.0),
            ("Left Diag", -45.0),
            ("Front", 0.0),
            ("Right Diag", 45.0),
            ("Right Side", 90.0),
        ]

        angle_buttons = {}

        def set_camera_angle(yaw_val, pitch_val=None):
            wrapped = ((yaw_val + 180.0) % 360.0) - 180.0
            anim_state["yaw"] = wrapped
            if pitch_val is not None:
                anim_state["pitch"] = max(-25.0, min(45.0, pitch_val))
            yaw_slider.set(wrapped)
            yaw_val_lbl.configure(text=f"{int(round(wrapped))}°")
            for lbl, deg in angle_presets:
                is_sel = abs(wrapped - deg) < 6.0
                angle_buttons[lbl].configure(
                    fg_color=GREEN if is_sel else CARD_LIGHT,
                    text_color=WHITE if is_sel else GRAY
                )

        for lbl, deg in angle_presets:
            btn = ctk.CTkButton(
                angle_bar,
                text=lbl,
                command=lambda d=deg: set_camera_angle(d),
                height=30,
                corner_radius=8,
                fg_color=GREEN if abs(default_yaw - deg) < 1 else CARD_LIGHT,
                hover_color=GREEN_HOVER,
                border_width=1,
                border_color=BORDER,
                text_color=WHITE if abs(default_yaw - deg) < 1 else GRAY,
                font=("Arial", 11, "bold")
            )
            btn.pack(side="left", fill="x", expand=True, padx=2)
            angle_buttons[lbl] = btn

        # 360° CONTINUOUS ORBIT SLIDER + TEMPO CONTROLS
        orbit_bar = ctk.CTkFrame(
            left_card,
            fg_color="transparent"
        )
        orbit_bar.pack(
            fill="x",
            padx=20,
            pady=(2, 6)
        )

        ctk.CTkLabel(
            orbit_bar,
            text="360° Orbit:",
            font=("Arial", 11, "bold"),
            text_color=GRAY
        ).pack(side="left", padx=(0, 6))

        yaw_slider = ctk.CTkSlider(
            orbit_bar,
            from_=-180,
            to=180,
            number_of_steps=360,
            command=lambda val: set_camera_angle(float(val)),
            fg_color=CARD_LIGHT,
            progress_color=GREEN,
            button_color=MINT,
            button_hover_color=WHITE
        )
        yaw_slider.set(default_yaw)
        yaw_slider.pack(side="left", fill="x", expand=True, padx=(0, 8))

        yaw_val_lbl = ctk.CTkLabel(
            orbit_bar,
            text=f"{int(default_yaw)}°",
            width=42,
            font=("Arial", 11, "bold"),
            text_color=MINT
        )
        yaw_val_lbl.pack(side="left")

        # Mouse drag-to-orbit directly on the 3D canvas
        def on_canvas_press(event):
            anim_state["drag_x"] = event.x
            anim_state["drag_y"] = event.y

        def on_canvas_drag(event):
            if anim_state["drag_x"] is None:
                return
            dx = event.x - anim_state["drag_x"]
            dy = event.y - anim_state["drag_y"]
            anim_state["drag_x"] = event.x
            anim_state["drag_y"] = event.y
            set_camera_angle(
                anim_state["yaw"] + dx * 0.65,
                anim_state["pitch"] + dy * 0.35
            )

        def on_canvas_release(_event):
            anim_state["drag_x"] = None
            anim_state["drag_y"] = None

        anim_canvas.bind("<ButtonPress-1>", on_canvas_press)
        anim_canvas.bind("<B1-Motion>", on_canvas_drag)
        anim_canvas.bind("<ButtonRelease-1>", on_canvas_release)

        controls_bar = ctk.CTkFrame(
            left_card,
            fg_color="transparent"
        )
        controls_bar.pack(
            fill="x",
            padx=20,
            pady=(2, 14)
        )

        def toggle_anim_play():
            anim_state["playing"] = not anim_state["playing"]
            anim_state["last_tick"] = time.time()
            play_btn.configure(
                text="PAUSE" if anim_state["playing"] else "PLAY",
                fg_color=CARD_LIGHT if anim_state["playing"] else GREEN,
                text_color=MINT if anim_state["playing"] else WHITE
            )

        def toggle_anim_speed():
            anim_state["slow_mo"] = not anim_state["slow_mo"]
            speed_btn.configure(
                text="TEMPO: 0.5x ULTRA-SLOW" if anim_state["slow_mo"] else "TEMPO: 1.0x SAFE (4.5s/rep)",
                fg_color="#183A2D" if anim_state["slow_mo"] else CARD_LIGHT,
                text_color=SUCCESS if anim_state["slow_mo"] else GRAY
            )

        play_btn = ctk.CTkButton(
            controls_bar,
            text="PAUSE",
            command=toggle_anim_play,
            width=105,
            height=34,
            corner_radius=10,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            border_width=1,
            border_color=BORDER,
            text_color=MINT,
            font=("Arial", 11, "bold")
        )
        play_btn.pack(side="left", padx=(0, 8))

        speed_btn = ctk.CTkButton(
            controls_bar,
            text="TEMPO: 1.0x SAFE (4.5s/rep)",
            command=toggle_anim_speed,
            width=215,
            height=34,
            corner_radius=10,
            fg_color=CARD_LIGHT,
            hover_color="#29342F",
            border_width=1,
            border_color=BORDER,
            text_color=GRAY,
            font=("Arial", 11, "bold")
        )
        speed_btn.pack(side="left")

        # RIGHT PANEL: TECHNIQUE TABS + BODY PROFILE CUSTOMIZER
        right_card = self.card(main)
        right_card.configure(width=530)
        right_card.pack(
            side="right",
            fill="both",
            padx=(10, 0)
        )
        right_card.pack_propagate(False)

        ctk.CTkLabel(
            right_card,
            text=title,
            font=("Arial", 24, "bold"),
            text_color=WHITE
        ).pack(
            anchor="w",
            padx=24,
            pady=(18, 2)
        )

        ctk.CTkLabel(
            right_card,
            text=(
                f"Target: {self.workout.get('sets', 3)} sets × "
                f"{self.workout.get('reps', 10)} reps @ "
                f"{self.workout.get('weight', '0 lb')}"
            ),
            font=("Arial", 13, "bold"),
            text_color=MINT
        ).pack(
            anchor="w",
            padx=24,
            pady=(0, 10)
        )

        tab_selector = ctk.CTkSegmentedButton(
            right_card,
            values=["Setup", "Execution", "Angles", "Mistakes", "Body Model"],
            height=36,
            fg_color=CARD_LIGHT,
            selected_color=GREEN,
            selected_hover_color=GREEN_HOVER,
            unselected_color=CARD_LIGHT,
            unselected_hover_color="#29342F",
            text_color=WHITE,
            font=("Arial", 11, "bold")
        )
        tab_selector.set("Setup")
        tab_selector.pack(
            fill="x",
            padx=24,
            pady=(0, 10)
        )

        tab_body = ctk.CTkScrollableFrame(
            right_card,
            fg_color=CARD_LIGHT,
            corner_radius=12
        )
        tab_body.pack(
            fill="both",
            expand=True,
            padx=24,
            pady=(0, 12)
        )

        def render_guide_tab(selected_tab):
            for child in tab_body.winfo_children():
                child.destroy()

            if selected_tab == "Body Model":
                ctk.CTkLabel(
                    tab_body,
                    text="ATHLETE BODY PROPORTIONS & 3D SCALING",
                    font=("Arial", 12, "bold"),
                    text_color=MINT
                ).pack(anchor="w", padx=16, pady=(14, 4))

                ctk.CTkLabel(
                    tab_body,
                    text=(
                        "Customize your gender, height, and weight to scale the 3D human model's "
                        "limb lengths, shoulder/hip ratios, and muscle mass."
                    ),
                    font=("Arial", 12),
                    text_color=GRAY,
                    wraplength=425,
                    justify="left"
                ).pack(anchor="w", padx=16, pady=(0, 12))

                # Gender Selector
                g_box = ctk.CTkFrame(tab_body, fg_color=CARD, corner_radius=10, border_width=1, border_color=BORDER)
                g_box.pack(fill="x", padx=14, pady=5)
                ctk.CTkLabel(g_box, text="Body Frame / Gender", font=("Arial", 11, "bold"), text_color=GRAY).pack(
                    anchor="w", padx=14, pady=(10, 4)
                )
                gender_seg = ctk.CTkSegmentedButton(
                    g_box,
                    values=["Male", "Female", "Neutral"],
                    height=34,
                    fg_color=CARD_LIGHT,
                    selected_color=GREEN,
                    selected_hover_color=GREEN_HOVER,
                    unselected_color=CARD_LIGHT,
                    text_color=WHITE
                )
                gender_seg.set(body_profile.get("gender", "Male"))
                gender_seg.pack(fill="x", padx=14, pady=(0, 12))

                # Height Input (ft/in or cm)
                h_box = ctk.CTkFrame(tab_body, fg_color=CARD, corner_radius=10, border_width=1, border_color=BORDER)
                h_box.pack(fill="x", padx=14, pady=5)
                ctk.CTkLabel(h_box, text="Height (e.g., 5 ft 9 in  or  175 cm)", font=("Arial", 11, "bold"), text_color=GRAY).pack(
                    anchor="w", padx=14, pady=(10, 4)
                )
                h_row = ctk.CTkFrame(h_box, fg_color="transparent")
                h_row.pack(fill="x", padx=14, pady=(0, 12))

                total_in = round(body_profile.get("height_cm", 175.0) / 2.54)
                init_ft, init_in = divmod(total_in, 12)

                ft_entry = ctk.CTkEntry(h_row, width=70, height=34, fg_color=CARD_LIGHT, border_color=BORDER, text_color=WHITE)
                ft_entry.insert(0, str(init_ft))
                ft_entry.pack(side="left")
                ctk.CTkLabel(h_row, text="ft", font=("Arial", 12), text_color=GRAY).pack(side="left", padx=(4, 10))

                in_entry = ctk.CTkEntry(h_row, width=70, height=34, fg_color=CARD_LIGHT, border_color=BORDER, text_color=WHITE)
                in_entry.insert(0, str(init_in))
                in_entry.pack(side="left")
                ctk.CTkLabel(h_row, text="in   OR", font=("Arial", 12), text_color=GRAY).pack(side="left", padx=(4, 10))

                cm_entry = ctk.CTkEntry(h_row, width=85, height=34, fg_color=CARD_LIGHT, border_color=BORDER, text_color=WHITE)
                cm_entry.insert(0, str(int(round(body_profile.get("height_cm", 175.0)))))
                cm_entry.pack(side="left")
                ctk.CTkLabel(h_row, text="cm", font=("Arial", 12), text_color=GRAY).pack(side="left", padx=(4, 0))

                # Weight Input (lb or kg)
                w_box = ctk.CTkFrame(tab_body, fg_color=CARD, corner_radius=10, border_width=1, border_color=BORDER)
                w_box.pack(fill="x", padx=14, pady=5)
                ctk.CTkLabel(w_box, text="Body Weight", font=("Arial", 11, "bold"), text_color=GRAY).pack(
                    anchor="w", padx=14, pady=(10, 4)
                )
                w_row = ctk.CTkFrame(w_box, fg_color="transparent")
                w_row.pack(fill="x", padx=14, pady=(0, 12))

                unit_sys = body_profile.get("unit_system", "imperial")
                disp_wt = (
                    round(body_profile.get("weight_kg", 75.0) * 2.20462)
                    if unit_sys == "imperial"
                    else round(body_profile.get("weight_kg", 75.0), 1)
                )
                wt_entry = ctk.CTkEntry(w_row, width=120, height=34, fg_color=CARD_LIGHT, border_color=BORDER, text_color=WHITE)
                wt_entry.insert(0, str(int(disp_wt) if float(disp_wt).is_integer() else disp_wt))
                wt_entry.pack(side="left")

                wt_unit_seg = ctk.CTkSegmentedButton(
                    w_row,
                    values=["lb", "kg"],
                    width=90,
                    height=34,
                    fg_color=CARD_LIGHT,
                    selected_color=GREEN,
                    selected_hover_color=GREEN_HOVER,
                    unselected_color=CARD_LIGHT,
                    text_color=WHITE
                )
                wt_unit_seg.set("lb" if unit_sys == "imperial" else "kg")
                wt_unit_seg.pack(side="left", padx=(10, 0))

                profile_msg = ctk.CTkLabel(tab_body, text="", font=("Arial", 12, "bold"), text_color=SUCCESS)
                profile_msg.pack(pady=(4, 4))

                def apply_body_profile():
                    try:
                        old_cm = round(body_profile.get("height_cm", 175.0))
                        new_cm_raw = float(cm_entry.get().strip())
                        ft_val = float(ft_entry.get().strip())
                        in_val = float(in_entry.get().strip())

                        # If user edited cm directly, convert cm -> ft/in; otherwise convert ft/in -> cm
                        if abs(new_cm_raw - old_cm) >= 1.0:
                            height_cm = max(135.0, min(220.0, new_cm_raw))
                            tot_in = round(height_cm / 2.54)
                            f_new, i_new = divmod(tot_in, 12)
                            ft_entry.delete(0, "end")
                            ft_entry.insert(0, str(f_new))
                            in_entry.delete(0, "end")
                            in_entry.insert(0, str(i_new))
                        else:
                            height_cm = max(135.0, min(220.0, (ft_val * 12.0 + in_val) * 2.54))
                            cm_entry.delete(0, "end")
                            cm_entry.insert(0, str(int(round(height_cm))))

                        w_raw = float(wt_entry.get().strip())
                        w_u = wt_unit_seg.get()
                        weight_kg = w_raw / 2.20462 if w_u == "lb" else w_raw
                        weight_kg = max(40.0, min(200.0, weight_kg))

                        body_profile["gender"] = gender_seg.get()
                        body_profile["height_cm"] = round(height_cm, 1)
                        body_profile["weight_kg"] = round(weight_kg, 1)
                        body_profile["unit_system"] = "imperial" if w_u == "lb" else "metric"

                        if self.current_user and self.current_user in self.users:
                            self.users[self.current_user]["body_profile"] = dict(body_profile)
                            self.save_users()

                        profile_msg.configure(
                            text="3D mannequin updated & saved to your profile!",
                            text_color=SUCCESS
                        )
                    except ValueError:
                        profile_msg.configure(
                            text="Enter valid numeric values for height and weight.",
                            text_color=RED
                        )

                ctk.CTkButton(
                    tab_body,
                    text="APPLY & SAVE BODY PROFILE",
                    command=apply_body_profile,
                    height=38,
                    corner_radius=10,
                    fg_color=GREEN,
                    hover_color=GREEN_HOVER,
                    text_color=WHITE,
                    font=("Arial", 12, "bold")
                ).pack(fill="x", padx=14, pady=(4, 14))
                return

            if selected_tab == "Setup":
                items = guide_data.get("setup", [])
                heading = "STARTING POSTURE & GRIP CHECKLIST"
                accent = MINT
            elif selected_tab == "Execution":
                items = guide_data.get("execution", [])
                heading = "SAFE TEMPO & BREATHING CUES"
                accent = SUCCESS
            elif selected_tab == "Mistakes":
                items = guide_data.get("mistakes", [])
                heading = "COMMON FORM MISTAKES TO AVOID"
                accent = RED
            else:
                heading = "AI POSE TRACKER TARGET ANGLE ZONES"
                accent = ORANGE
                is_flex = cfg.get("angle_direction") == "flexion"
                corr = cfg.get("correct_threshold", 60)
                inter = cfg.get("intermediate_threshold", 85)
                trig = cfg.get("start_trigger_angle", 150)
                reset = cfg.get("reset_angle", 160)
                joints_lbl = cfg.get("calibration_joint_label", "tracked joints")

                zone_rows = [
                    ("Tracked Keypoints", joints_lbl.capitalize(), WHITE),
                    (
                        "Correct Zone (100%)",
                        f"≤ {corr}° peak angle" if is_flex else f"≥ {corr}° peak angle",
                        SUCCESS
                    ),
                    (
                        "Intermediate Zone (50%)",
                        f"{corr + 1}° – {inter}°" if is_flex else f"{inter}° – {corr - 1}°",
                        ORANGE
                    ),
                    (
                        "Rep Trigger / Reset",
                        f"Starts at {'<' if is_flex else '>'}{trig}°, resets at {'>' if is_flex else '<'}{reset}°",
                        MINT
                    ),
                ]

                ctk.CTkLabel(
                    tab_body,
                    text=heading,
                    font=("Arial", 12, "bold"),
                    text_color=accent
                ).pack(anchor="w", padx=16, pady=(14, 10))

                for z_label, z_val, z_col in zone_rows:
                    z_card = ctk.CTkFrame(
                        tab_body,
                        fg_color=CARD,
                        corner_radius=10,
                        border_width=1,
                        border_color=BORDER
                    )
                    z_card.pack(fill="x", padx=14, pady=5)
                    ctk.CTkLabel(
                        z_card,
                        text=z_label,
                        font=("Arial", 11, "bold"),
                        text_color=GRAY
                    ).pack(anchor="w", padx=14, pady=(8, 1))
                    ctk.CTkLabel(
                        z_card,
                        text=z_val,
                        font=("Arial", 14, "bold"),
                        text_color=z_col
                    ).pack(anchor="w", padx=14, pady=(0, 8))
                return

            ctk.CTkLabel(
                tab_body,
                text=heading,
                font=("Arial", 12, "bold"),
                text_color=accent,
                anchor="w"
            ).pack(fill="x", padx=16, pady=(14, 10))

            step_labels = []
            for idx, step_text in enumerate(items, start=1):
                step_box = ctk.CTkFrame(
                    tab_body,
                    fg_color=CARD,
                    corner_radius=10,
                    border_width=1,
                    border_color=BORDER
                )
                step_box.pack(fill="x", padx=12, pady=5)

                prefix = "✕" if selected_tab == "Mistakes" else f"{idx}."
                lbl = ctk.CTkLabel(
                    step_box,
                    text=f"{prefix}  {step_text}",
                    font=("Arial", 13),
                    text_color=WHITE,
                    wraplength=365,
                    anchor="w",
                    justify="left"
                )
                lbl.pack(fill="x", padx=14, pady=10)
                step_labels.append(lbl)

            def _sync_step_wrap(_event=None, labels=step_labels):
                if not tab_body.winfo_exists():
                    return
                avail_w = tab_body.winfo_width()
                if avail_w > 120:
                    target_wrap = max(240, avail_w - 64)
                    for step_lbl in labels:
                        if step_lbl.winfo_exists():
                            step_lbl.configure(wraplength=target_wrap)

            tab_body.bind("<Configure>", _sync_step_wrap)
            tab_body.after(20, _sync_step_wrap)

        tab_selector.configure(command=render_guide_tab)
        render_guide_tab("Setup")

        ctk.CTkLabel(
            right_card,
            text="Tip: Click 'Body Model' above to customize height, weight & gender, or drag the 3D model 360°.",
            font=("Arial", 11),
            text_color=GRAY,
            wraplength=475,
            justify="left"
        ).pack(anchor="w", padx=24, pady=(0, 8))

        self.button(
            right_card,
            "START WORKOUT",
            self.show_active_workout,
            width=482
        ).pack(
            padx=24,
            pady=(0, 18)
        )

        # 3D BIOMECHANICAL RENDER LOOP (Safe ~4.5s controlled rep cycle)
        def draw_3d_loop():
            if token != self.screen_token or not anim_canvas.winfo_exists():
                return

            now = time.time()
            dt = min(0.08, now - anim_state["last_tick"])
            anim_state["last_tick"] = now

            if anim_state["playing"]:
                # 0.22 cycles/sec = ~4.55 seconds per full rep (safe controlled tempo)
                cycles_per_sec = 0.11 if anim_state["slow_mo"] else 0.22
                anim_state["phase_t"] = (anim_state["phase_t"] + dt * cycles_per_sec) % 1.0

            # Asymmetric tempo curve: 42% lifting, 16% isometric pause at top, 42% lowering
            t = anim_state["phase_t"]
            if t < 0.42:
                u = t / 0.42
                rep_alpha = 0.5 - 0.5 * math.cos(u * math.pi)
                phase_txt = "LIFTING / CONCENTRIC (2.0s)"
                phase_col = MINT
            elif t < 0.58:
                rep_alpha = 1.0
                phase_txt = "PEAK HOLD (0.7s)"
                phase_col = SUCCESS
            else:
                u = (t - 0.58) / 0.42
                rep_alpha = 0.5 + 0.5 * math.cos(u * math.pi)
                phase_txt = "LOWERING / ECCENTRIC (2.0s)"
                phase_col = ORANGE

            if phase_badge.winfo_exists():
                phase_badge.configure(text=f"  {phase_txt}  ", text_color=phase_col)

            render_mannequin_3d(
                anim_canvas,
                exercise=exercise,
                rep_alpha=rep_alpha,
                yaw_deg=anim_state["yaw"],
                pitch_deg=anim_state["pitch"],
                body_profile=body_profile,
                is_peak=(rep_alpha >= 0.90)
            )

            self.after(28, draw_3d_loop)

        self.after(30, draw_3d_loop)

    # =====================================================
    # ACTIVE WORKOUT
    # =====================================================

    # =====================================================
    # ACTIVE WORKOUT
    # =====================================================

    def toggle_mini_form_ref(self):
        self.show_mini_form_ref = not self.show_mini_form_ref
        if (
            getattr(self, "mini_ref_btn", None) is not None
            and self.mini_ref_btn.winfo_exists()
        ):
            self.mini_ref_btn.configure(
                text=f"MINI REF: {'ON' if self.show_mini_form_ref else 'OFF'}",
                fg_color="#183A2D" if self.show_mini_form_ref else CARD_LIGHT,
                text_color=MINT if self.show_mini_form_ref else GRAY,
            )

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
            pady=(18, 8)
        )

        ctk.CTkLabel(
            camera_header,
            text="CAMERA / POSE TRACKER",
            font=("Arial", 16, "bold"),
            text_color=GRAY
        ).pack(side="left")

        self.camera_badge = ctk.CTkLabel(
            camera_header,
            text="● LIVE" if self.pose_tracking_active else "● INACTIVE",
            font=("Arial", 12, "bold"),
            text_color=SUCCESS if self.pose_tracking_active else GRAY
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

        self.mini_ref_btn = ctk.CTkButton(
            camera_header,
            text=f"MINI REF: {'ON' if self.show_mini_form_ref else 'OFF'}",
            command=self.toggle_mini_form_ref,
            width=118,
            height=32,
            corner_radius=8,
            fg_color="#183A2D" if self.show_mini_form_ref else CARD_LIGHT,
            hover_color="#29342F",
            border_width=1,
            border_color=BORDER,
            text_color=MINT if self.show_mini_form_ref else GRAY,
            font=("Arial", 11, "bold")
        )
        self.mini_ref_btn.pack(side="right", padx=(0, 8))

        self.view_mode_selector = ctk.CTkSegmentedButton(
            camera_header,
            values=["AUTO", "FRONT", "LEFT", "RIGHT"],
            command=self.set_preferred_tracking_view,
            height=32,
            fg_color=CARD_LIGHT,
            selected_color=GREEN,
            selected_hover_color=GREEN_HOVER,
            unselected_color=CARD_LIGHT,
            unselected_hover_color="#29342F",
            text_color=WHITE,
            font=("Arial", 11, "bold")
        )
        reverse_view_map = {
            "AUTO": "AUTO",
            "FRONT": "FRONT",
            "LEFT SIDE": "LEFT",
            "RIGHT SIDE": "RIGHT",
        }
        self.view_mode_selector.set(
            reverse_view_map.get(getattr(self, "preferred_tracking_view", "AUTO"), "AUTO")
        )
        self.view_mode_selector.pack(side="right", padx=(0, 8))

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

        # Mirror-aware view & dumbbell/arm selector bar
        helper_strip = ctk.CTkFrame(
            camera,
            fg_color=CARD_LIGHT,
            corner_radius=8,
            border_width=1,
            border_color=BORDER
        )
        helper_strip.pack(
            fill="x",
            padx=25,
            pady=(0, 10)
        )

        arm_row = ctk.CTkFrame(helper_strip, fg_color="transparent")
        arm_row.pack(fill="x", padx=12, pady=(6, 4))

        ctk.CTkLabel(
            arm_row,
            text="DUMBBELLS / ARM:",
            font=("Arial", 10, "bold"),
            text_color=GRAY
        ).pack(side="left", padx=(0, 8))

        self.arm_mode_selector = ctk.CTkSegmentedButton(
            arm_row,
            values=["2 ARMS", "1 ARM", "LEFT", "RIGHT"],
            command=self.set_preferred_arm_mode,
            height=26,
            fg_color=CARD,
            selected_color=GREEN,
            selected_hover_color=GREEN_HOVER,
            unselected_color=CARD,
            unselected_hover_color="#29342F",
            text_color=WHITE,
            font=("Arial", 10, "bold")
        )
        reverse_arm_map = {
            "2 ARMS": "2 ARMS",
            "1 ARM (AUTO)": "1 ARM",
            "LEFT ARM": "LEFT",
            "RIGHT ARM": "RIGHT",
        }
        self.arm_mode_selector.set(
            reverse_arm_map.get(getattr(self, "preferred_arm_mode", "2 ARMS"), "2 ARMS")
        )
        self.arm_mode_selector.pack(side="left")

        ctk.CTkLabel(
            arm_row,
            text="Tip: Pick '1 ARM' to use 1 dumbbell & switch hands freely mid-set",
            font=("Arial", 10),
            text_color=GRAY
        ).pack(side="right")

        self.view_helper_label = ctk.CTkLabel(
            helper_strip,
            text=self.get_view_mirror_helper_text(),
            font=("Arial", 11),
            text_color=MINT,
            wraplength=760,
            justify="left"
        )
        self.view_helper_label.pack(
            anchor="w",
            padx=12,
            pady=(0, 6)
        )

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
        panel.configure(width=360)
        panel.pack(
            side="right",
            fill="y",
            padx=(12, 0)
        )
        panel.pack_propagate(False)

        exercise_name = self.workout["exercise"]
        cfg = EXERCISES.get(exercise_name, {})

        ctk.CTkLabel(
            panel,
            text=cfg.get("upper", exercise_name.upper()),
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
        self.set_label.pack(pady=4)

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
            text=cfg.get("ready_hint", "Position yourself in camera view."),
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

    def rep_completed(self, status, rep_metrics=None):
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
        self.save_current_rep(status, rep_metrics=rep_metrics)
        self.update_workout_labels()

        target_reps = int(self.workout.get("reps", 1))
        target_sets = int(self.workout.get("sets", 1))
        current_rep = int(self.workout["current_rep"])
        current_set = int(self.workout.get("current_set", 1))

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

        correct, intermediate, wrong = previous
        set_total = correct + intermediate + wrong
        set_score = (
            round(((correct + 0.5 * intermediate) / set_total) * 100)
            if set_total > 0
            else 0
        )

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
            "total": initial_rest,
            "completed": False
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
        timer_label.pack(pady=(2, 0))

        subtitle_label = ctk.CTkLabel(
            rest_card,
            text="seconds remaining",
            font=("Arial", 13),
            text_color=GRAY
        )
        subtitle_label.pack(pady=(0, 10))

        progress_bar = ctk.CTkProgressBar(
            rest_card,
            width=440,
            height=12,
            corner_radius=6,
            fg_color=CARD_LIGHT,
            progress_color=GREEN
        )
        progress_bar.set(1.0)
        progress_bar.pack(pady=(0, 18))

        ctk.CTkLabel(
            rest_card,
            text=f"PREVIOUS SET SUMMARY  •  SET FORM SCORE: {set_score}%",
            font=("Arial", 11, "bold"),
            text_color=GRAY
        ).pack(pady=(0, 6))

        stats_row = ctk.CTkFrame(
            rest_card,
            fg_color="transparent"
        )
        stats_row.pack(pady=(0, 14))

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

        workout_banner = ctk.CTkFrame(
            rest_card,
            width=468,
            height=64,
            corner_radius=12,
            fg_color=CARD_LIGHT,
            border_width=1,
            border_color=BORDER
        )
        workout_banner.pack(pady=(0, 18))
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

    def _parse_workout_dt(self, rec):
        raw = (
            rec.get("timestamp")
            or rec.get("completed_at")
            or rec.get("date")
            or ""
        )
        if not raw:
            return None
        s = str(raw).strip()
        for fmt in (
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M",
            "%Y-%m-%d",
            "%m/%d/%Y %H:%M:%S",
            "%m/%d/%Y %H:%M",
            "%m/%d/%Y",
        ):
            try:
                return datetime.strptime(s[:19], fmt)
            except ValueError:
                continue
        try:
            return datetime.fromisoformat(s)
        except ValueError:
            return None

    def _parse_weight_lb(self, weight_val):
        if weight_val is None:
            return 0.0
        if isinstance(weight_val, (int, float)):
            return float(weight_val)
        m = re.search(r"(\d+(?:\.\d+)?)", str(weight_val))
        if not m:
            return 0.0
        val = float(m.group(1))
        if "kg" in str(weight_val).lower():
            val *= 2.20462
        return val

    def _extract_analytics_session(self, rec, seq_idx=0):
        user = rec.get("username") or rec.get("user") or ""
        exercise = rec.get("exercise") or "Unknown"
        dt = self._parse_workout_dt(rec)

        correct = int(rec.get("correct", rec.get("correct_reps", 0)))
        intermediate = int(rec.get("intermediate", 0))
        wrong = int(rec.get("wrong", rec.get("wrong_reps", 0)))
        total = correct + intermediate + wrong

        raw_score = rec.get("score") if rec.get("score") is not None else rec.get("form_score")
        if raw_score is not None:
            score = float(raw_score)
        else:
            score = (((correct + 0.5 * intermediate) / total) * 100.0) if total > 0 else 0.0

        weight_lb = self._parse_weight_lb(rec.get("weight"))
        volume = float(rec.get("volume") or (weight_lb * total))

        rep_fb = rec.get("rep_feedback", [])
        tut = float(
            rec.get("tut_seconds")
            or rec.get("tut")
            or rec.get("time_under_tension")
            or 0.0
        )
        conc_total = float(rec.get("concentric_sec") or 0.0)
        iso_total = float(rec.get("isometric_sec") or 0.0)
        ecc_total = float(rec.get("eccentric_sec") or 0.0)

        if tut <= 0.0 and rep_fb:
            tut = sum(float(r.get("tut_seconds", 0.0)) for r in rep_fb)
            conc_total = sum(float(r.get("concentric_sec", 0.0)) for r in rep_fb)
            iso_total = sum(float(r.get("isometric_sec", 0.0)) for r in rep_fb)
            ecc_total = sum(float(r.get("eccentric_sec", 0.0)) for r in rep_fb)

        if total > 0 and (conc_total > 0 or ecc_total > 0):
            conc_avg = conc_total / total
            ecc_avg = ecc_total / total
        elif total > 0 and tut > 0:
            avg_rep = tut / total
            conc_avg = avg_rep * 0.42
            ecc_avg = avg_rep * 0.58
            conc_total = tut * 0.42
            ecc_total = tut * 0.58
        else:
            conc_avg = float(rec.get("concentric_avg") or rec.get("concentric_time") or 0.0)
            ecc_avg = float(rec.get("eccentric_avg") or rec.get("eccentric_time") or 0.0)

        has_time = (
            dt is not None
            and (dt.hour != 0 or dt.minute != 0 or dt.second != 0)
        )

        return {
            "seq_idx": seq_idx,
            "username": user,
            "exercise": exercise,
            "dt": dt,
            "date_str": dt.strftime("%Y-%m-%d") if dt else str(rec.get("date", ""))[:10],
            "short_date": dt.strftime("%m/%d") if dt else str(rec.get("date", ""))[:5],
            "short_dt": dt.strftime("%m/%d %H:%M") if has_time else (dt.strftime("%m/%d") if dt else str(rec.get("date", ""))[:10]),
            "full_dt": (
                dt.strftime("%b %d, %Y • %I:%M %p")
                if has_time
                else (dt.strftime("%b %d, %Y") if dt else str(rec.get("date", "N/A")))
            ),
            "score": round(max(0.0, min(100.0, score)), 1),
            "correct": correct,
            "intermediate": intermediate,
            "wrong": wrong,
            "total": total,
            "weight_lb": round(weight_lb, 1),
            "volume": round(volume, 1),
            "tut": round(tut, 1),
            "conc_total": round(conc_total, 1),
            "iso_total": round(iso_total, 1),
            "ecc_total": round(ecc_total, 1),
            "conc": round(conc_avg, 2),
            "ecc": round(ecc_avg, 2),
        }

    def show_progress_trends(self):
        self.clear_screen()

        workspace = self.build_app_shell(
            "trends",
            "Progress & Trends",
            "Analyze form progression, volume load, time under tension, tempo balance, and personal records."
        )

        user_sessions = []
        for idx, raw in enumerate(self.history):
            item = self._extract_analytics_session(raw, seq_idx=idx)
            if not self.current_user or item["username"] == self.current_user:
                user_sessions.append(item)

        user_sessions.sort(key=lambda s: (s["dt"] or datetime.min, s["seq_idx"]))
        self._all_user_analytics = user_sessions

        self.analytics_exercise_var = ctk.StringVar(value="All Exercises")
        self.analytics_timeframe_var = ctk.StringVar(value="ALL")
        self.analytics_metric_var = ctk.StringVar(value="Form Score (%)")
        self.analytics_day_var = ctk.StringVar(value="All Dates")
        self.analytics_show_ma_var = ctk.BooleanVar(value=True)
        self.analytics_show_target_var = ctk.BooleanVar(value=True)
        self.analytics_hide_zero_var = ctk.BooleanVar(value=False)

        main = ctk.CTkScrollableFrame(
            workspace,
            fg_color="transparent",
            scrollbar_button_color=CARD_LIGHT,
            scrollbar_button_hover_color=GREEN,
        )
        main.pack(fill="both", expand=True, padx=36, pady=(4, 20))

        # ---- Control Bar Card (Filters, Timeframe, Custom Dates, Overlays) ----
        ctrl_card = self.card(main)
        ctrl_card.pack(fill="x", pady=(0, 14))

        top_controls = ctk.CTkFrame(ctrl_card, fg_color="transparent")
        top_controls.pack(fill="x", padx=16, pady=(12, 8))

        # Exercise selector
        ctk.CTkLabel(
            top_controls,
            text="Exercise:",
            font=("Arial", 12, "bold"),
            text_color=GRAY,
        ).pack(side="left", padx=(0, 6))

        ex_options = ["All Exercises"] + list(EXERCISE_NAMES)
        self.analytics_ex_menu = ctk.CTkOptionMenu(
            top_controls,
            variable=self.analytics_exercise_var,
            values=ex_options,
            command=lambda _: self.refresh_analytics_view(),
            width=165,
            height=32,
            corner_radius=8,
            fg_color=CARD_LIGHT,
            button_color=GREEN,
            button_hover_color=GREEN_HOVER,
            dropdown_fg_color=CARD,
            dropdown_hover_color=CARD_LIGHT,
            text_color=WHITE,
            font=("Arial", 12, "bold"),
        )
        self.analytics_ex_menu.pack(side="left", padx=(0, 16))

        # Metric selector
        ctk.CTkLabel(
            top_controls,
            text="Metric:",
            font=("Arial", 12, "bold"),
            text_color=GRAY,
        ).pack(side="left", padx=(0, 6))

        metric_seg = ctk.CTkSegmentedButton(
            top_controls,
            values=[
                "Form Score (%)",
                "Volume (lb)",
                "Tension (s)",
                "Tempo Split (s)",
                "Rep Breakdown",
            ],
            variable=self.analytics_metric_var,
            command=lambda _: self.refresh_analytics_view(),
            height=32,
            fg_color=CARD_LIGHT,
            selected_color=GREEN,
            selected_hover_color=GREEN_HOVER,
            unselected_color=CARD_LIGHT,
            unselected_hover_color="#25312C",
            text_color=WHITE,
            font=("Arial", 11, "bold"),
        )
        metric_seg.pack(side="left", fill="x", expand=True)

        # Second row: Timeframe pills, Specific Date jump, Custom From/To dates, and Export
        sub_controls = ctk.CTkFrame(ctrl_card, fg_color="transparent")
        sub_controls.pack(fill="x", padx=16, pady=(0, 10))

        ctk.CTkLabel(
            sub_controls,
            text="Range:",
            font=("Arial", 12, "bold"),
            text_color=GRAY,
        ).pack(side="left", padx=(0, 6))

        def on_timeframe_change(_val):
            self.analytics_day_var.set("All Dates")
            self.analytics_from_entry.delete(0, "end")
            self.analytics_to_entry.delete(0, "end")
            self.refresh_analytics_view()

        tf_seg = ctk.CTkSegmentedButton(
            sub_controls,
            values=["7D", "30D", "90D", "YTD", "ALL"],
            variable=self.analytics_timeframe_var,
            command=on_timeframe_change,
            width=205,
            height=30,
            fg_color=CARD_LIGHT,
            selected_color=GREEN,
            selected_hover_color=GREEN_HOVER,
            unselected_color=CARD_LIGHT,
            unselected_hover_color="#25312C",
            text_color=WHITE,
            font=("Arial", 11, "bold"),
        )
        tf_seg.pack(side="left", padx=(0, 12))

        # Single-day quick filter
        unique_days = sorted(
            {s["date_str"] for s in user_sessions if s["date_str"]},
            reverse=True,
        )
        day_values = ["All Dates"] + unique_days

        def on_day_selected(choice):
            if choice != "All Dates":
                self.analytics_from_entry.delete(0, "end")
                self.analytics_to_entry.delete(0, "end")
            self.refresh_analytics_view()

        ctk.CTkLabel(
            sub_controls,
            text="Day:",
            font=("Arial", 12, "bold"),
            text_color=GRAY,
        ).pack(side="left", padx=(0, 5))

        self.analytics_day_menu = ctk.CTkOptionMenu(
            sub_controls,
            variable=self.analytics_day_var,
            values=day_values,
            command=on_day_selected,
            width=120,
            height=30,
            corner_radius=8,
            fg_color=CARD_LIGHT,
            button_color="#253830",
            button_hover_color=GREEN,
            dropdown_fg_color=CARD,
            text_color=WHITE,
            font=("Arial", 11, "bold"),
        )
        self.analytics_day_menu.pack(side="left", padx=(0, 10))

        # Custom From / To date entries
        ctk.CTkLabel(
            sub_controls,
            text="From:",
            font=("Arial", 11, "bold"),
            text_color=GRAY,
        ).pack(side="left", padx=(0, 4))

        self.analytics_from_entry = ctk.CTkEntry(
            sub_controls,
            placeholder_text="YYYY-MM-DD",
            width=94,
            height=30,
            corner_radius=8,
            fg_color=CARD_LIGHT,
            border_color=BORDER,
            text_color=WHITE,
            font=("Arial", 11),
        )
        self.analytics_from_entry.pack(side="left", padx=(0, 6))

        ctk.CTkLabel(
            sub_controls,
            text="To:",
            font=("Arial", 11, "bold"),
            text_color=GRAY,
        ).pack(side="left", padx=(0, 4))

        self.analytics_to_entry = ctk.CTkEntry(
            sub_controls,
            placeholder_text="YYYY-MM-DD",
            width=94,
            height=30,
            corner_radius=8,
            fg_color=CARD_LIGHT,
            border_color=BORDER,
            text_color=WHITE,
            font=("Arial", 11),
        )
        self.analytics_to_entry.pack(side="left", padx=(0, 6))

        def apply_custom_dates():
            self.analytics_day_var.set("All Dates")
            self.refresh_analytics_view()

        def reset_all_filters():
            self.analytics_exercise_var.set("All Exercises")
            self.analytics_timeframe_var.set("ALL")
            self.analytics_day_var.set("All Dates")
            self.analytics_from_entry.delete(0, "end")
            self.analytics_to_entry.delete(0, "end")
            self.refresh_analytics_view()

        ctk.CTkButton(
            sub_controls,
            text="Apply",
            command=apply_custom_dates,
            width=54,
            height=30,
            corner_radius=8,
            fg_color=GREEN,
            hover_color=GREEN_HOVER,
            font=("Arial", 11, "bold"),
        ).pack(side="left", padx=(0, 4))

        ctk.CTkButton(
            sub_controls,
            text="Reset",
            command=reset_all_filters,
            width=52,
            height=30,
            corner_radius=8,
            fg_color=CARD_LIGHT,
            hover_color="#2A3631",
            text_color=GRAY,
            font=("Arial", 11, "bold"),
        ).pack(side="left")

        # Overlay switches + Export CSV row
        overlay_row = ctk.CTkFrame(ctrl_card, fg_color="transparent")
        overlay_row.pack(fill="x", padx=16, pady=(0, 12))

        ctk.CTkCheckBox(
            overlay_row,
            text="3-Session Moving Avg",
            variable=self.analytics_show_ma_var,
            command=self.refresh_analytics_view,
            checkbox_width=18,
            checkbox_height=18,
            fg_color=GREEN,
            hover_color=GREEN_HOVER,
            border_color=BORDER,
            text_color=MINT,
            font=("Arial", 11, "bold"),
        ).pack(side="left", padx=(0, 16))

        ctk.CTkCheckBox(
            overlay_row,
            text="Target / Benchmark Line",
            variable=self.analytics_show_target_var,
            command=self.refresh_analytics_view,
            checkbox_width=18,
            checkbox_height=18,
            fg_color=GREEN,
            hover_color=GREEN_HOVER,
            border_color=BORDER,
            text_color=ORANGE,
            font=("Arial", 11, "bold"),
        ).pack(side="left", padx=(0, 16))

        ctk.CTkCheckBox(
            overlay_row,
            text="Exclude 0% / Empty Sets",
            variable=self.analytics_hide_zero_var,
            command=self.refresh_analytics_view,
            checkbox_width=18,
            checkbox_height=18,
            fg_color=GREEN,
            hover_color=GREEN_HOVER,
            border_color=BORDER,
            text_color=GRAY,
            font=("Arial", 11),
        ).pack(side="left")

        ctk.CTkButton(
            overlay_row,
            text="EXPORT CSV",
            command=self.export_filtered_analytics_csv,
            width=115,
            height=28,
            corner_radius=8,
            fg_color=CARD_LIGHT,
            hover_color=GREEN,
            border_width=1,
            border_color=BORDER,
            text_color=MINT,
            font=("Arial", 11, "bold"),
        ).pack(side="right", padx=(10, 0))

        self.analytics_filter_status = ctk.CTkLabel(
            overlay_row,
            text="",
            font=("Arial", 11),
            text_color=GRAY,
        )
        self.analytics_filter_status.pack(side="right")

        # ---- 4 KPI Cards Row ----
        kpi_row = ctk.CTkFrame(main, fg_color="transparent")
        kpi_row.pack(fill="x", pady=(0, 14))
        for col_i in range(4):
            kpi_row.grid_columnconfigure(col_i, weight=1, uniform="kpi")

        self.kpi_cards = []
        kpi_specs = [
            ("SESSIONS ANALYZED", "0", "All Exercises"),
            ("AVG FORM SCORE", "0.0%", "Trend: 0.0%"),
            ("CUMULATIVE VOLUME", "0 lb", "0 total reps"),
            ("CUMULATIVE TENSION", "0.0s", "Avg 0.0s / rep"),
        ]
        for idx, (k_title, k_val, k_sub) in enumerate(kpi_specs):
            card = self.card(kpi_row)
            card.grid(
                row=0,
                column=idx,
                sticky="nsew",
                padx=(0 if idx == 0 else 6, 0 if idx == 3 else 6),
            )
            ctk.CTkLabel(
                card,
                text=k_title,
                font=("Arial", 11, "bold"),
                text_color=GRAY,
            ).pack(anchor="w", padx=16, pady=(12, 4))

            val_lbl = ctk.CTkLabel(
                card,
                text=k_val,
                font=("Arial", 24, "bold"),
                text_color=WHITE,
            )
            val_lbl.pack(anchor="w", padx=16)

            sub_lbl = ctk.CTkLabel(
                card,
                text=k_sub,
                font=("Arial", 12),
                text_color=GRAY,
            )
            sub_lbl.pack(anchor="w", padx=16, pady=(2, 12))

            self.kpi_cards.append((val_lbl, sub_lbl))

        # ---- Main Interactive Chart Card ----
        chart_card = self.card(main)
        chart_card.pack(fill="x", pady=(0, 14))

        chart_hdr = ctk.CTkFrame(chart_card, fg_color="transparent")
        chart_hdr.pack(fill="x", padx=20, pady=(14, 6))

        self.chart_title_lbl = ctk.CTkLabel(
            chart_hdr,
            text="FORM SCORE TREND (%) • ALL EXERCISES",
            font=("Arial", 14, "bold"),
            text_color=WHITE,
        )
        self.chart_title_lbl.pack(side="left")

        self.chart_legend_lbl = ctk.CTkLabel(
            chart_hdr,
            text="● Session   ┄ 3-Set Avg   ┄ Target (85%)",
            font=("Arial", 11, "bold"),
            text_color=MINT,
        )
        self.chart_legend_lbl.pack(side="right")

        self.analytics_canvas = ctk.CTkCanvas(
            chart_card,
            height=330,
            bg=CARD,
            highlightthickness=0,
        )
        self.analytics_canvas.pack(fill="x", padx=16, pady=(4, 14))
        self.analytics_canvas.bind("<Configure>", lambda _e: self._draw_analytics_chart())
        self.analytics_canvas.bind("<Motion>", self._on_analytics_canvas_hover)
        self.analytics_canvas.bind("<Leave>", self._on_analytics_canvas_leave)

        # ---- Exercise Mastery & Personal Records Strip ----
        pr_header = ctk.CTkFrame(main, fg_color="transparent")
        pr_header.pack(fill="x", pady=(2, 8))

        ctk.CTkLabel(
            pr_header,
            text="EXERCISE MASTERY & PERSONAL RECORDS",
            font=("Arial", 13, "bold"),
            text_color=WHITE,
        ).pack(side="left")

        ctk.CTkLabel(
            pr_header,
            text="Click any exercise card to filter the chart above",
            font=("Arial", 11),
            text_color=GRAY,
        ).pack(side="right")

        self.pr_cards_container = ctk.CTkFrame(main, fg_color="transparent")
        self.pr_cards_container.pack(fill="x", pady=(0, 10))

        self.refresh_analytics_view()

    def _get_filtered_analytics_sessions(self):
        sessions = list(getattr(self, "_all_user_analytics", []))
        ex_filter = self.analytics_exercise_var.get()
        if ex_filter != "All Exercises":
            sessions = [s for s in sessions if s["exercise"] == ex_filter]

        if self.analytics_hide_zero_var.get():
            sessions = [s for s in sessions if s["total"] > 0 and s["score"] > 0]

        day_filter = self.analytics_day_var.get()
        from_txt = self.analytics_from_entry.get().strip()
        to_txt = self.analytics_to_entry.get().strip()

        if day_filter != "All Dates":
            sessions = [s for s in sessions if s["date_str"] == day_filter]
        elif from_txt or to_txt:
            start_dt = None
            end_dt = None
            try:
                if from_txt:
                    start_dt = datetime.strptime(from_txt, "%Y-%m-%d")
            except ValueError:
                pass
            try:
                if to_txt:
                    end_dt = datetime.strptime(to_txt, "%Y-%m-%d") + timedelta(days=1)
            except ValueError:
                pass

            filtered = []
            for s in sessions:
                if s["dt"] is None:
                    continue
                if start_dt and s["dt"] < start_dt:
                    continue
                if end_dt and s["dt"] >= end_dt:
                    continue
                filtered.append(s)
            sessions = filtered
        else:
            tf = self.analytics_timeframe_var.get()
            now = datetime.now()
            cutoff = None
            if tf == "7D":
                cutoff = now - timedelta(days=7)
            elif tf == "30D":
                cutoff = now - timedelta(days=30)
            elif tf == "90D":
                cutoff = now - timedelta(days=90)
            elif tf == "YTD":
                cutoff = datetime(now.year, 1, 1)

            if cutoff is not None:
                sessions = [
                    s for s in sessions
                    if s["dt"] is not None and s["dt"] >= cutoff
                ]

        return sessions

    def refresh_analytics_view(self):
        sessions = self._get_filtered_analytics_sessions()
        self._filtered_analytics = sessions

        ex_name = self.analytics_exercise_var.get()
        metric = self.analytics_metric_var.get()
        count = len(sessions)

        self.analytics_filter_status.configure(
            text=f"Showing {count} session{'s' if count != 1 else ''}"
        )

        # Compute KPIs + Half-split Trend Delta
        if count > 0:
            avg_score = sum(s["score"] for s in sessions) / count
            best_score = max(s["score"] for s in sessions)
            total_vol = sum(s["volume"] for s in sessions)
            total_reps = sum(s["total"] for s in sessions)
            max_wt = max(s["weight_lb"] for s in sessions)
            total_tut = sum(s["tut"] for s in sessions)
            avg_rep_tut = (total_tut / total_reps) if total_reps > 0 else 0.0
            avg_conc = sum(s["conc"] for s in sessions) / count
            avg_ecc = sum(s["ecc"] for s in sessions) / count

            if count >= 4:
                mid = count // 2
                first_avg = sum(s["score"] for s in sessions[:mid]) / mid
                second_avg = sum(s["score"] for s in sessions[mid:]) / (count - mid)
                delta = second_avg - first_avg
            elif count >= 2:
                delta = sessions[-1]["score"] - sessions[0]["score"]
            else:
                delta = 0.0

            score_color = SUCCESS if avg_score >= 80 else (ORANGE if avg_score >= 60 else RED)
            delta_prefix = "+" if delta >= 0 else ""

            self.kpi_cards[0][0].configure(text=str(count), text_color=WHITE)
            self.kpi_cards[0][1].configure(text=f"{ex_name} • Best {best_score:.0f}%")

            self.kpi_cards[1][0].configure(text=f"{avg_score:.1f}%", text_color=score_color)
            self.kpi_cards[1][1].configure(
                text=f"Trend: {delta_prefix}{delta:.1f}% (recent vs earlier)",
                text_color=SUCCESS if delta >= 0 else RED,
            )

            self.kpi_cards[2][0].configure(text=f"{total_vol:,.0f} lb", text_color=SUCCESS)
            self.kpi_cards[2][1].configure(
                text=f"{total_reps} reps • Peak {max_wt:g} lb"
            )

            self.kpi_cards[3][0].configure(text=f"{total_tut:.1f}s", text_color=ORANGE)
            self.kpi_cards[3][1].configure(
                text=f"Avg {avg_rep_tut:.1f}s/rep ({avg_conc:.1f}s up / {avg_ecc:.1f}s down)"
            )
        else:
            self.kpi_cards[0][0].configure(text="0", text_color=WHITE)
            self.kpi_cards[0][1].configure(text="No matching sessions")
            self.kpi_cards[1][0].configure(text="—", text_color=GRAY)
            self.kpi_cards[1][1].configure(text="Adjust date or exercise filter")
            self.kpi_cards[2][0].configure(text="0 lb", text_color=WHITE)
            self.kpi_cards[2][1].configure(text="0 total reps")
            self.kpi_cards[3][0].configure(text="0.0s", text_color=WHITE)
            self.kpi_cards[3][1].configure(text="Avg 0.0s / rep")

        # Update Chart Header & Legend
        self.chart_title_lbl.configure(
            text=f"{metric.upper()} • {ex_name.upper()}"
        )
        if metric == "Tempo Split (s)":
            self.chart_legend_lbl.configure(
                text="■ Concentric (Lift)   ■ Eccentric (Lower)",
                text_color=MINT,
            )
        elif metric == "Rep Breakdown":
            self.chart_legend_lbl.configure(
                text="■ Correct   ■ Intermediate   ■ Wrong",
                text_color=SUCCESS,
            )
        else:
            self.chart_legend_lbl.configure(
                text="● Session   ┄ 3-Set Moving Avg   ┄ Benchmark",
                text_color=MINT,
            )

        self._render_exercise_pr_strip()
        self._draw_analytics_chart()

    def _render_exercise_pr_strip(self):
        for w in self.pr_cards_container.winfo_children():
            w.destroy()

        all_sessions = getattr(self, "_all_user_analytics", [])
        by_ex = {}
        for s in all_sessions:
            by_ex.setdefault(s["exercise"], []).append(s)

        if not by_ex:
            ctk.CTkLabel(
                self.pr_cards_container,
                text="Complete a tracked set to populate exercise personal records.",
                font=("Arial", 12),
                text_color=GRAY,
            ).pack(anchor="w", pady=6)
            return

        items = sorted(by_ex.items(), key=lambda kv: len(kv[1]), reverse=True)
        for idx, (ex_name, ex_list) in enumerate(items[:6]):
            col = idx % 3
            row = idx // 3
            self.pr_cards_container.grid_columnconfigure(col, weight=1, uniform="prcol")

            best_form = max(x["score"] for x in ex_list)
            pr_weight = max(x["weight_lb"] for x in ex_list)
            tot_reps = sum(x["total"] for x in ex_list)
            selected = self.analytics_exercise_var.get() == ex_name

            card = ctk.CTkFrame(
                self.pr_cards_container,
                fg_color="#172821" if selected else CARD,
                corner_radius=12,
                border_width=1,
                border_color=SUCCESS if selected else BORDER,
            )
            card.grid(row=row, column=col, sticky="nsew", padx=5, pady=5)

            top = ctk.CTkFrame(card, fg_color="transparent")
            top.pack(fill="x", padx=14, pady=(10, 4))

            ctk.CTkLabel(
                top,
                text=ex_name,
                font=("Arial", 13, "bold"),
                text_color=WHITE,
            ).pack(side="left")

            ctk.CTkLabel(
                top,
                text=f"{len(ex_list)} session{'s' if len(ex_list) != 1 else ''}",
                font=("Arial", 11, "bold"),
                text_color=MINT,
            ).pack(side="right")

            stats_txt = (
                f"Best Form: {best_form:.0f}%   •   "
                f"PR Weight: {pr_weight:g} lb   •   "
                f"Total Reps: {tot_reps}"
            )
            ctk.CTkLabel(
                card,
                text=stats_txt,
                font=("Arial", 11),
                text_color=GRAY,
            ).pack(anchor="w", padx=14, pady=(0, 10))

            def select_ex(_e=None, name=ex_name):
                self.analytics_exercise_var.set(
                    "All Exercises" if self.analytics_exercise_var.get() == name else name
                )
                self.refresh_analytics_view()

            card.bind("<Button-1>", select_ex)
            for child in card.winfo_children():
                child.bind("<Button-1>", select_ex)

    def _draw_analytics_chart(self):
        canvas = self.analytics_canvas
        canvas.delete("all")
        self._chart_hit_points = []

        w = max(canvas.winfo_width(), 760)
        h = max(canvas.winfo_height(), 330)

        sessions = getattr(self, "_filtered_analytics", [])
        if not sessions:
            canvas.create_text(
                w // 2,
                h // 2,
                text="No workout sessions match the current date/exercise filters.",
                fill=GRAY,
                font=("Arial", 13, "bold"),
            )
            return

        metric = self.analytics_metric_var.get()
        pad_l, pad_r, pad_t, pad_b = 58, 28, 24, 42
        plot_w = max(120, w - pad_l - pad_r)
        plot_h = max(120, h - pad_t - pad_b)

        # Determine Y values & scale
        if metric == "Form Score (%)":
            vals = [s["score"] for s in sessions]
            y_max = 100.0
            y_ticks = [0, 25, 50, 75, 100]
            unit_suffix = "%"
            target_val = 85.0
        elif metric == "Volume (lb)":
            vals = [s["volume"] for s in sessions]
            raw_max = max(vals) if vals else 100.0
            y_max = max(50.0, math.ceil(raw_max / 50.0) * 50.0)
            y_ticks = [round(y_max * k / 4) for k in range(5)]
            unit_suffix = ""
            target_val = sum(vals) / len(vals)
        elif metric == "Tension (s)":
            vals = [s["tut"] for s in sessions]
            raw_max = max(vals) if vals else 40.0
            y_max = max(20.0, math.ceil(raw_max / 10.0) * 10.0)
            y_ticks = [round(y_max * k / 4) for k in range(5)]
            unit_suffix = "s"
            target_val = sum(vals) / len(vals)
        elif metric == "Tempo Split (s)":
            vals = [s["conc"] + s["ecc"] for s in sessions]
            raw_max = max(vals) if vals else 6.0
            y_max = max(4.0, math.ceil(raw_max))
            y_ticks = [round(y_max * k / 4, 1) for k in range(5)]
            unit_suffix = "s"
            target_val = None
        else:  # Rep Breakdown
            vals = [float(s["total"]) for s in sessions]
            raw_max = max(vals) if vals else 15.0
            y_max = max(10.0, math.ceil(raw_max / 5.0) * 5.0)
            y_ticks = [round(y_max * k / 4) for k in range(5)]
            unit_suffix = ""
            target_val = None

        def y_to_px(v):
            clamped = max(0.0, min(y_max, float(v)))
            return pad_t + plot_h - (clamped / y_max) * plot_h

        # Horizontal gridlines & Y-axis labels
        for tick in y_ticks:
            yp = y_to_px(tick)
            canvas.create_line(
                pad_l, yp, w - pad_r, yp,
                fill="#202B26",
                dash=(3, 4) if tick > 0 else (),
                width=1,
            )
            lbl_txt = f"{int(tick) if float(tick).is_integer() else tick}{unit_suffix}"
            canvas.create_text(
                pad_l - 10, yp,
                text=lbl_txt,
                fill=GRAY,
                anchor="e",
                font=("Arial", 10),
            )

        # Left Y axis spine
        canvas.create_line(pad_l, pad_t, pad_l, pad_t + plot_h, fill=BORDER, width=1)

        n = len(sessions)
        unique_day_count = len({s["short_date"] for s in sessions})
        use_time_labels = unique_day_count < n

        def x_to_px(idx):
            if n == 1:
                return pad_l + plot_w / 2.0
            return pad_l + (idx / (n - 1)) * plot_w

        # Benchmark / Target horizontal line
        if self.analytics_show_target_var.get() and target_val is not None:
            ty = y_to_px(target_val)
            canvas.create_line(
                pad_l, ty, w - pad_r, ty,
                fill=ORANGE,
                dash=(5, 4),
                width=1.5,
            )
            b_label = (
                f"Target {target_val:.0f}%"
                if metric == "Form Score (%)"
                else f"Avg {target_val:.1f}{unit_suffix}"
            )
            canvas.create_text(
                w - pad_r - 4, ty - 9,
                text=b_label,
                fill=ORANGE,
                anchor="e",
                font=("Arial", 9, "bold"),
            )

        # ---- Bar Modes: Tempo Split or Rep Breakdown ----
        if metric in ("Tempo Split (s)", "Rep Breakdown"):
            slot_w = plot_w / max(n, 1)
            bar_w = max(8.0, min(34.0, slot_w * 0.56))

            for i, s in enumerate(sessions):
                cx = pad_l + (i + 0.5) * slot_w
                x0 = cx - bar_w / 2.0
                x1 = cx + bar_w / 2.0
                base_y = pad_t + plot_h

                if metric == "Tempo Split (s)":
                    y_conc = y_to_px(s["conc"])
                    y_tot = y_to_px(s["conc"] + s["ecc"])
                    canvas.create_rectangle(
                        x0, y_conc, x1, base_y,
                        fill="#3B9E75", outline="",
                    )
                    canvas.create_rectangle(
                        x0, y_tot, x1, y_conc,
                        fill="#84D2F6", outline="",
                    )
                    top_y = y_tot
                else:
                    y_good = y_to_px(s["correct"])
                    y_mid = y_to_px(s["correct"] + s["intermediate"])
                    y_tot = y_to_px(s["total"])
                    if s["correct"] > 0:
                        canvas.create_rectangle(
                            x0, y_good, x1, base_y,
                            fill=SUCCESS, outline="",
                        )
                    if s["intermediate"] > 0:
                        canvas.create_rectangle(
                            x0, y_mid, x1, y_good,
                            fill=ORANGE, outline="",
                        )
                    if s["wrong"] > 0:
                        canvas.create_rectangle(
                            x0, y_tot, x1, y_mid,
                            fill=RED, outline="",
                        )
                    top_y = y_tot

                self._chart_hit_points.append((cx, top_y, s))

        # ---- Line + Area Modes: Form Score, Volume, Tension ----
        else:
            coords = [(x_to_px(i), y_to_px(vals[i])) for i in range(n)]

            if n >= 2:
                poly = [(coords[0][0], pad_t + plot_h)] + coords + [(coords[-1][0], pad_t + plot_h)]
                flat_poly = [c for pt in poly for c in pt]
                canvas.create_polygon(flat_poly, fill="#162B22", outline="")

                flat_line = [c for pt in coords for c in pt]
                canvas.create_line(
                    flat_line,
                    fill=MINT,
                    width=2.6,
                    smooth=False,
                    capstyle="round",
                    joinstyle="round",
                )

            # 3-Session Moving Average dashed overlay
            if self.analytics_show_ma_var.get() and n >= 3:
                ma_coords = []
                for i in range(n):
                    win = vals[max(0, i - 2): i + 1]
                    ma_coords.append((coords[i][0], y_to_px(sum(win) / len(win))))
                flat_ma = [c for pt in ma_coords for c in pt]
                canvas.create_line(
                    flat_ma,
                    fill="#64DFDF",
                    width=2.0,
                    dash=(6, 4),
                    smooth=True,
                )

            # Data points color-coded by quality
            for i, (px, py) in enumerate(coords):
                s = sessions[i]
                if metric == "Form Score (%)":
                    dot_fill = SUCCESS if s["score"] >= 80 else (ORANGE if s["score"] >= 60 else RED)
                else:
                    dot_fill = MINT

                canvas.create_oval(
                    px - 4.5, py - 4.5, px + 4.5, py + 4.5,
                    fill=dot_fill,
                    outline=BG,
                    width=1.5,
                )
                self._chart_hit_points.append((px, py, s))

        # Smart X-axis tick labels (prevent overlap)
        max_labels = max(2, int(plot_w // 78))
        step = max(1, math.ceil(n / max_labels))
        for i in range(0, n, step):
            px = (
                pad_l + (i + 0.5) * (plot_w / max(n, 1))
                if metric in ("Tempo Split (s)", "Rep Breakdown")
                else x_to_px(i)
            )
            lbl = sessions[i]["short_dt"] if use_time_labels else sessions[i]["short_date"]
            canvas.create_text(
                px,
                pad_t + plot_h + 16,
                text=lbl,
                fill=GRAY,
                font=("Arial", 9),
            )

    def _on_analytics_canvas_hover(self, event):
        canvas = self.analytics_canvas
        canvas.delete("hover_overlay")
        pts = getattr(self, "_chart_hit_points", [])
        if not pts:
            return

        nearest = min(pts, key=lambda item: abs(item[0] - event.x))
        px, py, s = nearest
        if abs(px - event.x) > 45:
            return

        h = max(canvas.winfo_height(), 330)
        w = max(canvas.winfo_width(), 760)

        # Vertical crosshair line
        canvas.create_line(
            px, 24, px, h - 42,
            fill="#4B665A",
            dash=(3, 3),
            width=1.2,
            tags="hover_overlay",
        )

        # Glowing node ring
        canvas.create_oval(
            px - 8, py - 8, px + 8, py + 8,
            outline=WHITE,
            width=2,
            tags="hover_overlay",
        )

        # Floating tooltip box
        box_w, box_h = 242, 108
        tx = px + 14 if (px + 14 + box_w) < (w - 12) else (px - box_w - 14)
        ty = max(26, min(h - box_h - 46, py - box_h / 2))

        canvas.create_rectangle(
            tx, ty, tx + box_w, ty + box_h,
            fill="#101815",
            outline=GREEN,
            width=1.5,
            tags="hover_overlay",
        )

        lines = [
            (f"{s['exercise']}  •  {s['score']:.0f}% Form", WHITE, ("Arial", 11, "bold")),
            (s["full_dt"], GRAY, ("Arial", 9)),
            (
                f"✓ {s['correct']}  ~ {s['intermediate']}  ✕ {s['wrong']}   |   {s['weight_lb']:g} lb",
                MINT,
                ("Arial", 10, "bold"),
            ),
            (f"Volume: {s['volume']:g} lb   |   TUT: {s['tut']:.1f}s", GRAY, ("Arial", 10)),
            (f"Tempo: {s['conc']:.1f}s up / {s['ecc']:.1f}s down", ORANGE, ("Arial", 10)),
        ]
        for idx, (txt, col, fnt) in enumerate(lines):
            canvas.create_text(
                tx + 12,
                ty + 15 + idx * 19,
                text=txt,
                fill=col,
                anchor="w",
                font=fnt,
                tags="hover_overlay",
            )

    def _on_analytics_canvas_leave(self, _event):
        self.analytics_canvas.delete("hover_overlay")

    def export_filtered_analytics_csv(self):
        sessions = getattr(self, "_filtered_analytics", [])
        if not sessions:
            return

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = filedialog.asksaveasfilename(
            title="Export Filtered Progress & Trends CSV",
            defaultextension=".csv",
            initialfile=f"raidertrainer_trends_{stamp}.csv",
            filetypes=[("CSV Files", "*.csv")],
        )
        if not path:
            return

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "DateTime",
                "Exercise",
                "FormScorePct",
                "CorrectReps",
                "IntermediateReps",
                "WrongReps",
                "TotalReps",
                "WeightLb",
                "VolumeLb",
                "TimeUnderTensionSec",
                "ConcentricAvgSec",
                "EccentricAvgSec",
            ])
            for s in sessions:
                writer.writerow([
                    s["full_dt"],
                    s["exercise"],
                    s["score"],
                    s["correct"],
                    s["intermediate"],
                    s["wrong"],
                    s["total"],
                    s["weight_lb"],
                    s["volume"],
                    s["tut"],
                    s["conc"],
                    s["ecc"],
                ])

    # =====================================================
    # SAVED ROUTINES / PRESETS
    # =====================================================

    def show_routines(self):
        self.clear_screen()

        workspace = self.build_app_shell(
            "routines",
            "Saved Workout Routines",
            "Launch, edit, or manage your custom workout presets."
        )

        self.routines_message = ctk.CTkLabel(
            workspace,
            text="",
            font=("Arial", 13, "bold"),
            text_color=MINT
        )
        self.routines_message.pack(pady=(2, 4))

        scroll = ctk.CTkScrollableFrame(
            workspace,
            fg_color="transparent"
        )
        scroll.pack(
            fill="both",
            expand=True,
            padx=36,
            pady=(4, 24)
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
                command=lambda rid=routine.get("routine_id") or routine.get("id"): self.delete_routine_preset(rid),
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
            if (r.get("routine_id") or r.get("id")) != routine_id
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

        workspace = self.build_app_shell(
            "history",
            "Workout History",
            "Filter, sort, inspect rep-by-rep breakdowns, or export your log as CSV."
        )

        toolbar = ctk.CTkFrame(
            workspace,
            fg_color="transparent"
        )
        toolbar.pack(
            fill="x",
            padx=36,
            pady=(4, 4)
        )

        ctk.CTkLabel(
            toolbar,
            text="Exercise:",
            font=("Arial", 12, "bold"),
            text_color=GRAY
        ).pack(side="left", padx=(0, 6))

        self.history_exercise_menu = ctk.CTkOptionMenu(
            toolbar,
            values=["All Exercises"] + EXERCISE_NAMES,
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
            workspace,
            text="",
            font=("Arial", 12, "bold"),
            text_color=MINT
        )
        self.history_message.pack(pady=(2, 2))

        self.history_scroll = ctk.CTkScrollableFrame(
            workspace,
            fg_color="transparent"
        )
        self.history_scroll.pack(
            fill="both",
            expand=True,
            padx=36,
            pady=(4, 24)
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
                "must_change_password": bool(force_reset_var.get()),
                "weekly_goal": 3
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