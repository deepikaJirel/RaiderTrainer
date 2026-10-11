import customtkinter as ctk
import cv2
import easyocr
from PIL import Image
from pathlib import Path
from datetime import datetime
import random
import string
import json
import re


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

        self.current_user = None

        # Used to stop old timers when switching screens
        self.screen_token = 0

        self.users_file = (
            Path(__file__).resolve().parent
            / "data"
            / "users.json"
        )

        # -------------------------------------------------
        # TEMPORARY USERS
        # Backend/database can replace this later
        # -------------------------------------------------
        self.users = self.load_users()
        # self.users = {

        #     "adminone": {
        #         "password": "Admin123!xyz",
        #         "role": "admin",
        #         "locked": False,
        #         "attempts": 0
        #     },

        #     "dipikaaa": {
        #         "password": "Train123!abc",
        #         "role": "user",
        #         "locked": False,
        #         "attempts": 0
        #     }
        # }

        self.history = []

        self.workout = {}

        self.ocr_reader = easyocr.Reader(['en'])
        self.camera_feed = None

        self.logo = self.load_logo()

        self.show_welcome()


    # =====================================================
    # GENERAL FUNCTIONS
    # =====================================================

    def load_users(self):
        with open(self.users_file, "r") as file:
            return json.load(file)

    def save_users(self):
        with open(self.users_file, "w") as file:
            json.dump(self.users, file, indent=4)

    def extract_weight(self, text):

        text = text.strip()

        match = re.fullmatch(
            r"(\d+)\s*(LB|LBS)",
            text,
            re.IGNORECASE
            )

        if match:

            weight = int(match.group(1))

            return weight

        return None

    def scanWeight(self):

        cameraFeed = cv2.VideoCapture(0)

        if not cameraFeed.isOpened():

            self.setup_message.configure(
                text="Could not open camera."
            )

            return


        print("Camera opened. Press S to scan.")


        while cameraFeed.isOpened():

            cameraStatus, cameraFrame = cameraFeed.read()

            if not cameraStatus:

                print("Could not get camera frame")
                break

            cv2.imshow(
                "Dumbbell Weight Scanner",
                cameraFrame
            )

            key = cv2.waitKey(1) & 0xFF

            # Press S to scan
            if key == ord("s"):

                print("Scanning...")

                textResults = self.ocr_reader.readtext(
                    cameraFrame
                )

                if len(textResults) == 0:

                    print("No text detected")

                    self.setup_message.configure(
                        text="No text detected."
                    )

                else:

                    foundWeight = False

                    for detection in textResults:

                        detectedText = detection[1]
                        confidence = detection[2]

                        print(
                            "Text:",
                            detectedText
                        )

                        print(
                            "Confidence:",
                            confidence
                        )

                        weight = self.extract_weight(
                            detectedText
                        )

                        if weight is not None:

                            print("-------------------------")

                            print(
                                "VALID WEIGHT:",
                                weight,
                                "lb"
                            )

                            print("-------------------------")

                            foundWeight = True

                            # Save detected weight
                            self.detected_weight = (
                                f"{weight} lb"
                            )

                            # Update GUI
                            self.weight_label.configure(
                                text=self.detected_weight,
                                text_color=SUCCESS
                            )

                            self.setup_message.configure(
                                text="Weight detected successfully.",
                                text_color=SUCCESS
                            )

                            break

                    if foundWeight:
                        break

                    print("No valid weight found.")
                    self.setup_message.configure(
                        text="No valid weight found."
                    )

            # Press Q to quit
            elif key == ord("q"):

                print("Closing camera...")
                break


        cameraFeed.release()
        cv2.destroyAllWindows()

    def clear_screen(self):

        self.screen_token += 1

        for widget in self.winfo_children():
            widget.destroy()


    def load_logo(self):

        logo_path = (
    Path(__file__).resolve().parent
    / "assets"
    / "raider_trainer_logo.jpg"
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

                text="< Back",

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


        self.password_entry = ctk.CTkEntry(

            login_card,

            placeholder_text="Password",

            show="*",

            width=330,
            height=46,

            fg_color=CARD_LIGHT,

            border_color=BORDER
        )

        self.password_entry.pack(pady=8)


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




    # =====================================================
    # LOGIN LOGIC
    # =====================================================

    def login(self):

        username = self.username_entry.get().strip()

        password = self.password_entry.get()


        if username not in self.users:

            self.login_message.configure(
                text="Incorrect username or password."
            )

            return


        user = self.users[username]


        if user["locked"]:

            self.login_message.configure(
                text="This account is locked."
            )

            return


        if password != user["password"]:

            # Admin never gets locked

            if user["role"] != "admin":

                user["attempts"] += 1

                attempts_left = (
                    3 - user["attempts"]
                )


                if user["attempts"] >= 3:

                    user["locked"] = True
                    self.save_users()

                    self.login_message.configure(
                        text="Account locked after 3 failed attempts."
                    )

                else:

                    self.save_users()

                    self.login_message.configure(
                        text=(
                            f"Incorrect password. "
                            f"{attempts_left} attempt(s) remaining."
                        )
                    )

            else:

                self.login_message.configure(
                    text="Incorrect username or password."
                )

            return


        user["attempts"] = 0
        self.save_users()

        self.current_user = username


        if user["role"] == "admin":

            self.show_admin()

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

            fg_color=CARD_LIGHT
        )

        self.new_username.pack(pady=7)


        self.new_password = ctk.CTkEntry(

            create_card,

            placeholder_text="Password",

            show="*",

            width=350,
            height=45,

            fg_color=CARD_LIGHT
        )

        self.new_password.pack(pady=7)


        self.confirm_password = ctk.CTkEntry(

            create_card,

            placeholder_text="Confirm Password",

            show="*",

            width=350,
            height=45,

            fg_color=CARD_LIGHT
        )

        self.confirm_password.pack(pady=7)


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

            "password": password,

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

    def show_dashboard(self):

        self.clear_screen()


        # TOP AREA

        top = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        top.pack(
            fill="x",
            padx=40,
            pady=(30, 15)
        )


        ctk.CTkLabel(

            top,

            text=f"Welcome, {self.current_user}",

            font=("Arial", 30, "bold"),

            text_color=WHITE

        ).pack(side="left")


        logout = ctk.CTkButton(

            top,

            text="Log Out",

            command=self.logout,

            width=100,

            fg_color=CARD_LIGHT,

            hover_color="#4A2528",

            text_color=RED
        )

        logout.pack(side="right")


        history_button = ctk.CTkButton(

            top,

            text="History",

            command=self.show_history,

            width=100,

            fg_color=CARD_LIGHT,

            hover_color="#29342F",

            text_color=MINT
        )

        history_button.pack(
            side="right",
            padx=10
        )


        ctk.CTkLabel(

            self,

            text="Choose an exercise to begin training.",

            font=("Arial", 15),

            text_color=GRAY

        ).pack(
            anchor="w",
            padx=40
        )


        # STATUS CARDS

        stats = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        stats.pack(
            fill="x",
            padx=35,
            pady=25
        )


        self.stat_card(
            stats,
            "WORKOUTS",
            str(len(self.history))
        )


        self.stat_card(
            stats,
            "FORM SCORE",
            "84%"
        )


        self.stat_card(
            stats,
            "STREAK",
            "3 DAYS"
        )


        ctk.CTkLabel(

            self,

            text="EXERCISES",

            font=("Arial", 20, "bold"),

            text_color=WHITE

        ).pack(
            anchor="w",
            padx=40,
            pady=(10, 10)
        )


        exercise_container = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        exercise_container.pack(
            fill="both",
            expand=True,
            padx=35,
            pady=(0, 35)
        )


        self.exercise_card(

            exercise_container,

            "BICEP CURL",

            "Train your biceps while monitoring arm movement.",

            lambda:
                self.show_workout_setup(
                    "Bicep Curl"
                )

        ).pack(
            side="left",
            fill="both",
            expand=True,
            padx=7
        )


        self.exercise_card(

            exercise_container,

            "SHOULDER PRESS",

            "Train your shoulders while monitoring posture.",

            lambda:
                self.show_workout_setup(
                    "Shoulder Press"
                )

        ).pack(
            side="left",
            fill="both",
            expand=True,
            padx=7
        )


    def stat_card(
        self,
        parent,
        title,
        value
    ):

        card = self.card(parent)

        card.pack(
            side="left",
            fill="x",
            expand=True,
            padx=6
        )


        ctk.CTkLabel(

            card,

            text=title,

            font=("Arial", 11, "bold"),

            text_color=GRAY

        ).pack(
            anchor="w",
            padx=20,
            pady=(18, 5)
        )


        ctk.CTkLabel(

            card,

            text=value,

            font=("Arial", 25, "bold"),

            text_color=MINT

        ).pack(
            anchor="w",
            padx=20,
            pady=(0, 18)
        )


    def exercise_card(
        self,
        parent,
        title,
        description,
        command
    ):

        card = self.card(parent)


        ctk.CTkLabel(

            card,

            text="UPPER BODY",

            width=110,
            height=28,

            corner_radius=10,

            fg_color="#183A2D",

            text_color=MINT,

            font=("Arial", 10, "bold")

        ).pack(
            anchor="w",
            padx=25,
            pady=(30, 15)
        )


        ctk.CTkLabel(

            card,

            text=title,

            font=("Arial", 24, "bold"),

            text_color=WHITE

        ).pack(
            anchor="w",
            padx=25
        )


        ctk.CTkLabel(

            card,

            text=description,

            font=("Arial", 14),

            text_color=GRAY,

            wraplength=350,

            justify="left"

        ).pack(
            anchor="w",
            padx=25,
            pady=(8, 25)
        )


        self.button(

            card,

            "SELECT EXERCISE",

            command,

            width=190

        ).pack(
            anchor="w",
            padx=25
        )


        return card


    # =====================================================
    # WORKOUT SETUP
    # =====================================================

    def show_workout_setup(
        self,
        exercise
    ):

        self.clear_screen()

        self.top_bar(
            "Workout Setup",
            self.show_dashboard
        )


        setup_card = self.card(self)

        setup_card.configure(
            width=700,
            height=570
        )

        setup_card.pack(
            expand=True,
            pady=25
        )

        setup_card.pack_propagate(False)


        ctk.CTkLabel(

            setup_card,

            text=exercise.upper(),

            font=("Arial", 30, "bold"),

            text_color=WHITE

        ).pack(
            pady=(35, 5)
        )


        ctk.CTkLabel(

            setup_card,

            text="Configure your workout",

            text_color=GRAY,

            font=("Arial", 14)

        ).pack(
            pady=(0, 25)
        )


        ctk.CTkLabel(

            setup_card,

            text="Detected Weight",

            text_color=GRAY

        ).pack()

        self.detected_weight = None


        self.weight_label = ctk.CTkLabel(

            setup_card,

            text="No weight Detected",

            width=320,
            height=45,

            fg_color=CARD_LIGHT,

            corner_radius=10,

            text_color=GRAY,

            font=("Arial", 14, "bold")
        )

        self.weight_label.pack(
        pady=(5, 10)
        )

        self.button(

            setup_card,

            "SCAN DUMBBELL WEIGHT",

            self.scanWeight,

            width=320
        ).pack(
            pady=(0,20)
        )


        self.reps = self.number_entry(
            setup_card,
            "Repetitions",
            "10"
        )


        self.rest = self.number_entry(
            setup_card,
            "Rest Time (seconds)",
            "30"
        )


        self.sets = self.number_entry(
            setup_card,
            "Sets",
            "3"
        )


        self.setup_message = ctk.CTkLabel(

            setup_card,

            text="",

            text_color=RED
        )

        self.setup_message.pack()


        self.button(

            setup_card,

            "CONTINUE",

            lambda:
                self.save_setup(exercise),

            width=320

        ).pack(
            pady=15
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
                text="Please scan the dumbbell weight.",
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
            "set_wrong": 0
        }

        self.show_correct_form()


    # =====================================================
    # CORRECT FORM PAGE
    # =====================================================

    def show_correct_form(self):

        self.clear_screen()

        self.top_bar(
            "Correct Form",
            self.show_dashboard
        )


        form_card = self.card(self)

        form_card.configure(
            width=800,
            height=520
        )

        form_card.pack(
            expand=True
        )

        form_card.pack_propagate(False)


        ctk.CTkLabel(

            form_card,

            text=(
                self.workout["exercise"].upper()
            ),

            font=("Arial", 28, "bold"),

            text_color=WHITE

        ).pack(
            pady=(45, 10)
        )


        instructions = (

            "CORRECT FORM\n\n"

            "• Start in a stable position.\n\n"

            "• Keep your shoulders aligned.\n\n"

            "• Keep the movement controlled.\n\n"

            "• Avoid swinging your body.\n\n"

            "• Complete the full movement."
        )


        ctk.CTkLabel(

            form_card,

            text=instructions,

            font=("Arial", 17),

            text_color=GRAY,

            justify="left"

        ).pack(
            pady=20
        )


        self.button(

            form_card,

            "START WORKOUT",

            self.show_active_workout,

            width=260

        ).pack(
            pady=20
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


        ctk.CTkLabel(

            camera,

            text="CAMERA / POSE TRACKER",

            font=("Arial", 16, "bold"),

            text_color=GRAY

        ).pack(
            pady=(25, 10)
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


        ctk.CTkLabel(

            camera_box,

            text=(
                "LIVE CAMERA\n"
                "WILL APPEAR HERE"
            ),

            font=("Arial", 19, "bold"),

            text_color="#4C5C55"

        ).pack(expand=True)


        # RIGHT PANEL

        panel = self.card(main)

        panel.configure(
            width=350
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

            font=("Arial", 21, "bold"),

            text_color=WHITE

        ).pack(
            pady=(30, 5)
        )


        self.set_label = ctk.CTkLabel(

            panel,

            text="",

            font=("Arial", 14, "bold"),

            text_color=MINT
        )

        self.set_label.pack(
            pady=5
        )


        self.rep_label = ctk.CTkLabel(

            panel,

            text="",

            font=("Arial", 42, "bold"),

            text_color=WHITE
        )

        self.rep_label.pack(
            pady=(20, 5)
        )


        ctk.CTkLabel(

            panel,

            text=(
                "Weight: "
                + self.workout["weight"]
            ),

            text_color=GRAY

        ).pack(
            pady=(0, 20)
        )


        self.form_status = ctk.CTkLabel(

            panel,

            text="WAITING FOR FORM",

            width=250,
            height=42,

            corner_radius=10,

            fg_color=CARD_LIGHT,

            text_color=GRAY
        )

        self.form_status.pack(
            pady=(0, 20)
        )


        ctk.CTkLabel(

            panel,

            text=(
                "Demo buttons for testing\n"
                "until pose tracking is connected:"
            ),

            text_color=GRAY,

            font=("Arial", 11),

            justify="center"

        ).pack(
            pady=(0, 8)
        )


        correct = ctk.CTkButton(

            panel,

            text="CORRECT REP",

            command=lambda:
                self.rep_completed(
                    "correct"
                ),

            width=250,

            fg_color=SUCCESS,

            hover_color="#5FAE7C",

            text_color=BG
        )

        correct.pack(pady=5)


        intermediate = ctk.CTkButton(

            panel,

            text="INTERMEDIATE REP",

            command=lambda:
                self.rep_completed(
                    "intermediate"
                ),

            width=250,

            fg_color=ORANGE,

            hover_color="#C89A53",

            text_color=BG
        )

        intermediate.pack(pady=5)


        wrong = ctk.CTkButton(

            panel,

            text="WRONG REP",

            command=lambda:
                self.rep_completed(
                    "wrong"
                ),

            width=250,

            fg_color=RED,

            hover_color="#C95760"
        )

        wrong.pack(pady=5)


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


    def rep_completed(
        self,
        status
    ):

        self.workout[
            "current_rep"
        ] += 1


        self.workout[
            status
        ] += 1


        self.workout[
            "set_" + status
        ] += 1


        if status == "correct":

            self.form_status.configure(

                text="CORRECT",

                fg_color="#244C36",

                text_color=SUCCESS
            )


        elif status == "intermediate":

            self.form_status.configure(

                text="INTERMEDIATE",

                fg_color="#4C3D22",

                text_color=ORANGE
            )


        else:

            self.form_status.configure(

                text="WRONG",

                fg_color="#4B252A",

                text_color=RED
            )


        self.update_workout_labels()


        if (
            self.workout["current_rep"]
            >=
            self.workout["reps"]
        ):

            if (
                self.workout["current_set"]
                <
                self.workout["sets"]
            ):

                previous = (

                    self.workout[
                        "set_correct"
                    ],

                    self.workout[
                        "set_intermediate"
                    ],

                    self.workout[
                        "set_wrong"
                    ]
                )


                self.workout[
                    "current_set"
                ] += 1


                self.workout[
                    "current_rep"
                ] = 0


                self.workout[
                    "set_correct"
                ] = 0

                self.workout[
                    "set_intermediate"
                ] = 0

                self.workout[
                    "set_wrong"
                ] = 0


                self.show_rest(
                    previous
                )


            else:

                self.finish_workout()


    # =====================================================
    # REST PAGE
    # =====================================================

    def show_rest(
        self,
        previous
    ):

        self.clear_screen()

        token = self.screen_token


        correct, intermediate, wrong = previous


        rest_card = self.card(self)

        rest_card.configure(
            width=760,
            height=520
        )

        rest_card.pack(
            expand=True
        )

        rest_card.pack_propagate(False)


        ctk.CTkLabel(

            rest_card,

            text="REST",

            font=("Arial", 30, "bold"),

            text_color=MINT

        ).pack(
            pady=(45, 10)
        )


        ctk.CTkLabel(

            rest_card,

            text=(
                f"Next: Set "
                f"{self.workout['current_set']} "
                f"of "
                f"{self.workout['sets']}"
            ),

            text_color=WHITE,

            font=("Arial", 16, "bold")

        ).pack()


        timer_label = ctk.CTkLabel(

            rest_card,

            text="",

            font=("Arial", 65, "bold"),

            text_color=WHITE
        )

        timer_label.pack(
            pady=(25, 5)
        )


        ctk.CTkLabel(

            rest_card,

            text="seconds remaining",

            text_color=GRAY

        ).pack()


        stats = ctk.CTkLabel(

            rest_card,

            text=(
                f"Previous Set\n\n"
                f"Correct: {correct}     "
                f"Intermediate: {intermediate}     "
                f"Wrong: {wrong}"
            ),

            font=("Arial", 15),

            text_color=GRAY
        )

        stats.pack(
            pady=30
        )


        self.button(

            rest_card,

            "SKIP REST",

            self.show_active_workout,

            width=220

        ).pack()


        def countdown(seconds):

            if token != self.screen_token:

                return


            timer_label.configure(
                text=str(seconds)
            )


            if seconds <= 0:

                self.show_active_workout()

                return


            self.after(

                1000,

                lambda:
                    countdown(
                        seconds - 1
                    )
            )


        countdown(
            self.workout["rest"]
        )


    # =====================================================
    # WORKOUT FINISHED
    # =====================================================

    def finish_workout(self):

        record = {

            "date":
                datetime.now().strftime(
                    "%m/%d/%Y"
                ),

            "exercise":
                self.workout[
                    "exercise"
                ],

            "weight":
                self.workout[
                    "weight"
                ],

            "reps":
                self.workout[
                    "reps"
                ],

            "sets":
                self.workout[
                    "sets"
                ],

            "rest":
                self.workout[
                    "rest"
                ],

            "correct":
                self.workout[
                    "correct"
                ],

            "intermediate":
                self.workout[
                    "intermediate"
                ],

            "wrong":
                self.workout[
                    "wrong"
                ]
        }


        self.history.append(
            record
        )


        self.show_summary(
            record
        )


    # =====================================================
    # SUMMARY
    # =====================================================

    def show_summary(
        self,
        record
    ):

        self.clear_screen()


        summary = self.card(self)

        summary.configure(
            width=800,
            height=550
        )

        summary.pack(
            expand=True
        )

        summary.pack_propagate(False)


        ctk.CTkLabel(

            summary,

            text="WORKOUT COMPLETE",

            font=("Arial", 30, "bold"),

            text_color=MINT

        ).pack(
            pady=(45, 5)
        )


        ctk.CTkLabel(

            summary,

            text=(
                record["exercise"]
                + "  •  "
                + record["weight"]
            ),

            text_color=GRAY,

            font=("Arial", 15)

        ).pack(
            pady=(0, 25)
        )


        total = (

            record["correct"]

            + record["intermediate"]

            + record["wrong"]
        )


        if total:

            score = round(

                record["correct"]
                /
                total
                *
                100
            )

        else:

            score = 0


        ctk.CTkLabel(

            summary,

            text=f"{score}%",

            font=("Arial", 60, "bold"),

            text_color=SUCCESS

        ).pack()


        ctk.CTkLabel(

            summary,

            text="FORM SCORE",

            text_color=GRAY

        ).pack()


        results = (

            f"Correct: {record['correct']}\n\n"

            f"Intermediate: {record['intermediate']}\n\n"

            f"Wrong: {record['wrong']}\n\n"

            f"{record['sets']} sets × "
            f"{record['reps']} reps"
        )


        ctk.CTkLabel(

            summary,

            text=results,

            font=("Arial", 16),

            text_color=WHITE

        ).pack(
            pady=25
        )


        buttons = ctk.CTkFrame(
            summary,
            fg_color="transparent"
        )

        buttons.pack()


        self.button(

            buttons,

            "DASHBOARD",

            self.show_dashboard,

            width=190

        ).pack(
            side="left",
            padx=8
        )


        self.button(

            buttons,

            "HISTORY",

            self.show_history,

            width=190

        ).pack(
            side="left",
            padx=8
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


        scroll = ctk.CTkScrollableFrame(

            self,

            fg_color="transparent"
        )

        scroll.pack(

            fill="both",

            expand=True,

            padx=50,

            pady=25
        )


        if not self.history:

            ctk.CTkLabel(

                scroll,

                text="No workouts recorded yet.",

                font=("Arial", 20, "bold"),

                text_color=GRAY

            ).pack(
                pady=100
            )

            return


        for workout in reversed(
            self.history
        ):

            history_card = self.card(
                scroll
            )

            history_card.pack(

                fill="x",

                pady=8
            )


            total = (

                workout["correct"]

                + workout["intermediate"]

                + workout["wrong"]
            )


            if total:

                score = round(

                    workout["correct"]

                    /
                    total

                    *
                    100
                )

            else:

                score = 0


            ctk.CTkLabel(

                history_card,

                text=workout["exercise"],

                font=("Arial", 18, "bold"),

                text_color=WHITE

            ).pack(
                anchor="w",
                padx=20,
                pady=(16, 4)
            )


            details = (

                f"{workout['date']} • "

                f"{workout['weight']} • "

                f"{workout['sets']} sets × "

                f"{workout['reps']} reps • "

                f"{workout['rest']} sec rest • "

                f"Form Score: {score}%"
            )


            ctk.CTkLabel(

                history_card,

                text=details,

                text_color=GRAY,

                font=("Arial", 13)

            ).pack(
                anchor="w",
                padx=20,
                pady=(0, 16)
            )


    # =====================================================
    # ADMIN DASHBOARD
    # =====================================================

    def show_admin(self):

        self.clear_screen()


        top = ctk.CTkFrame(
            self,
            fg_color="transparent"
        )

        top.pack(
            fill="x",
            padx=45,
            pady=30
        )


        ctk.CTkLabel(

            top,

            text="ADMIN DASHBOARD",

            font=("Arial", 28, "bold"),

            text_color=WHITE

        ).pack(
            side="left"
        )


        ctk.CTkButton(

            top,

            text="Log Out",

            command=self.logout,

            width=100,

            fg_color=CARD_LIGHT,

            hover_color="#4A2528",

            text_color=RED

        ).pack(
            side="right"
        )


        self.admin_message = ctk.CTkLabel(

            self,

            text="",

            font=("Arial", 14, "bold"),

            text_color=MINT
        )

        self.admin_message.pack()


        scroll = ctk.CTkScrollableFrame(

            self,

            fg_color="transparent"
        )

        scroll.pack(

            fill="both",

            expand=True,

            padx=50,

            pady=20
        )


        for username, user in self.users.items():

            if user["role"] == "admin":

                continue


            user_card = self.card(
                scroll
            )

            user_card.pack(

                fill="x",

                pady=8
            )


            left = ctk.CTkFrame(

                user_card,

                fg_color="transparent"
            )

            left.pack(

                side="left",

                padx=20,

                pady=18
            )


            ctk.CTkLabel(

                left,

                text=username,

                font=("Arial", 18, "bold"),

                text_color=WHITE

            ).pack(
                anchor="w"
            )


            if user["locked"]:

                status = "LOCKED"

                status_color = RED

            else:

                status = "ACTIVE"

                status_color = SUCCESS


            ctk.CTkLabel(

                left,

                text=status,

                font=("Arial", 11, "bold"),

                text_color=status_color

            ).pack(
                anchor="w"
            )


            buttons = ctk.CTkFrame(

                user_card,

                fg_color="transparent"
            )

            buttons.pack(

                side="right",

                padx=20,

                pady=18
            )


            ctk.CTkButton(

                buttons,

                text="UNLOCK",

                command=lambda u=username:
                    self.unlock_user(u),

                width=100,

                fg_color=GREEN

            ).pack(
                side="left",
                padx=5
            )


            ctk.CTkButton(

                buttons,

                text="NEW PASSWORD",

                command=lambda u=username:
                    self.new_admin_password(u),

                width=140,

                fg_color=CARD_LIGHT,

                text_color=MINT

            ).pack(
                side="left",
                padx=5
            )


    def unlock_user(
        self,
        username
    ):

        self.users[
            username
        ]["locked"] = False


        self.users[
            username
        ]["attempts"] = 0

        self.save_users()
        self.admin_message.configure(

            text=(
                username
                + " has been unlocked."
            )
        )


    def generate_password(self):

        symbols = "!@#$%&*?"

        randomizer = (
            random.SystemRandom()
        )


        password = [

            randomizer.choice(
                string.ascii_uppercase
            ),

            randomizer.choice(
                string.ascii_lowercase
            ),

            randomizer.choice(
                string.digits
            ),

            randomizer.choice(
                symbols
            )
        ]


        all_characters = (

            string.ascii_letters
            +
            string.digits
            +
            symbols
        )


        while len(password) < 12:

            password.append(

                randomizer.choice(
                    all_characters
                )
            )


        randomizer.shuffle(
            password
        )


        return "".join(
            password
        )


    def new_admin_password(
        self,
        username
    ):

        password = (
            self.generate_password()
        )


        self.users[
            username
        ]["password"] = password

        self.users[username]["locked"] = False
        self.users[username]["attempts"] = 0

        self.save_users()

        self.admin_message.configure(

            text=(
                f"New password for "
                f"{username}: "
                f"{password}"
            )
        )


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