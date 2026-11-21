import math


# =========================================================
# EXERCISE REGISTRY & BIOMECHANICAL RULES
# =========================================================
# COCO 17-keypoint indices used by YOLOv8-pose:
#   5: left_shoulder,  6: right_shoulder
#   7: left_elbow,     8: right_elbow
#   9: left_wrist,    10: right_wrist
#  11: left_hip,      12: right_hip
#  13: left_knee,     14: right_knee
#  15: left_ankle,    16: right_ankle

EXERCISES = {
    "Bicep Curl": {
        "upper": "BICEP CURL",
        "short_desc": (
            "Configure weight, sets, and reps, then "
            "launch live AI bicep curl form tracking."
        ),
        "button_text": "START BICEP CURL",
        "ready_hint": "Keep shoulders, elbows, and wrists visible in camera view.",
        "framing_missing_msg": "Step back so shoulders, elbows, and wrists are visible.",
        "calibration_indices": [5, 6, 7, 8, 9, 10],
        "calibration_joint_label": "shoulders, elbows, and wrists",
        "min_span_ratio": 0.10,
        "angle_direction": "flexion",
        "initial_peak": 180,
        "start_trigger_angle": 150,
        "reset_angle": 160,
        "correct_threshold": 55,
        "intermediate_threshold": 80,
        "instructions": (
            "1. Stand tall holding dumbbells at your sides with palms forward.\n"
            "2. Keep your elbows pinned close to your torso.\n"
            "3. Curl the weights upward toward your shoulders.\n"
            "4. Lower the weights slowly back down to full extension.\n"
            "5. Avoid swinging your back or shoulders."
        ),
        "coaching_wrong_tip": (
            "Several reps stopped short of full flexion. Bring the dumbbells "
            "all the way up toward your shoulders before lowering."
        ),
    },
    "Hammer Curl": {
        "upper": "HAMMER CURL",
        "short_desc": (
            "Neutral-grip brachialis & forearm curl tracking "
            "with upper-arm isolation cues."
        ),
        "button_text": "START HAMMER CURL",
        "ready_hint": "Hold dumbbells with neutral palms facing inward; keep elbows tucked.",
        "framing_missing_msg": "Step back so shoulders, elbows, and wrists are visible.",
        "calibration_indices": [5, 6, 7, 8, 9, 10],
        "calibration_joint_label": "shoulders, elbows, and wrists",
        "min_span_ratio": 0.10,
        "angle_direction": "flexion",
        "initial_peak": 180,
        "start_trigger_angle": 150,
        "reset_angle": 160,
        "correct_threshold": 60,
        "intermediate_threshold": 85,
        "instructions": (
            "1. Stand upright holding dumbbells at your sides with palms facing each other (neutral grip).\n"
            "2. Keep your elbows locked close to your ribs throughout the rep.\n"
            "3. Curl the dumbbells upward until forearms pass parallel (~60° elbow angle).\n"
            "4. Pause briefly at the top without swinging your upper arms forward.\n"
            "5. Lower under control back to full arm extension."
        ),
        "coaching_wrong_tip": (
            "Keep your elbows pinned to your sides and curl above 90° to engage "
            "the brachialis without shoulder momentum."
        ),
    },
    "Front Raise": {
        "upper": "FRONT RAISE",
        "short_desc": (
            "Track anterior deltoid shoulder flexion "
            "from hip level up to shoulder height."
        ),
        "button_text": "START FRONT RAISE",
        "ready_hint": "Keep hips, shoulders, and wrists visible in camera view.",
        "framing_missing_msg": "Step back so hips, shoulders, and wrists stay in frame.",
        "calibration_indices": [5, 6, 9, 10, 11, 12],
        "calibration_joint_label": "hips, shoulders, and wrists",
        "min_span_ratio": 0.12,
        "angle_direction": "abduction",
        "initial_peak": 0,
        "start_trigger_angle": 25,
        "reset_angle": 22,
        "correct_threshold": 75,
        "intermediate_threshold": 55,
        "instructions": (
            "1. Stand tall with dumbbells resting in front of your thighs, palms facing down.\n"
            "2. Brace your core and keep your torso upright without leaning back.\n"
            "3. Raise the dumbbells straight forward with a slight elbow bend to shoulder height.\n"
            "4. Pause at parallel (~75°–90° hip-shoulder-wrist angle).\n"
            "5. Lower slowly back to your thighs with control."
        ),
        "coaching_wrong_tip": (
            "Raise the dumbbells all the way to shoulder height (parallel to the floor) "
            "while keeping your torso upright."
        ),
    },
    "Shoulder Press": {
        "upper": "SHOULDER PRESS",
        "short_desc": (
            "Configure weight, sets, and reps, then "
            "launch live AI shoulder press form tracking."
        ),
        "button_text": "START SHOULDER PRESS",
        "ready_hint": "Keep shoulders, elbows, and wrists visible in camera view.",
        "framing_missing_msg": "Step back so shoulders, elbows, and wrists are visible.",
        "calibration_indices": [5, 6, 7, 8, 9, 10],
        "calibration_joint_label": "shoulders, elbows, and wrists",
        "min_span_ratio": 0.10,
        "angle_direction": "abduction",
        "initial_peak": 0,
        "start_trigger_angle": 110,
        "reset_angle": 100,
        "correct_threshold": 160,
        "intermediate_threshold": 140,
        "instructions": (
            "1. Hold dumbbells at shoulder height with palms facing forward.\n"
            "2. Keep your core tight and back straight.\n"
            "3. Press the dumbbells straight overhead until arms are extended.\n"
            "4. Lower the weights smoothly back to shoulder height.\n"
            "5. Avoid leaning backward during the press."
        ),
        "coaching_wrong_tip": (
            "Focus on pressing your arms to full overhead lockout at the top "
            "of each repetition before lowering back to shoulder level."
        ),
    },
    "Lateral Raise": {
        "upper": "LATERAL RAISE",
        "short_desc": (
            "Configure weight, sets, and reps, then "
            "launch live AI shoulder abduction tracking."
        ),
        "button_text": "START LATERAL RAISE",
        "ready_hint": "Keep hips, shoulders, and wrists visible in camera view.",
        "framing_missing_msg": "Step back so hips, shoulders, and wrists stay in frame.",
        "calibration_indices": [5, 6, 9, 10, 11, 12],
        "calibration_joint_label": "hips, shoulders, and wrists",
        "min_span_ratio": 0.12,
        "angle_direction": "abduction",
        "initial_peak": 0,
        "start_trigger_angle": 25,
        "reset_angle": 22,
        "correct_threshold": 75,
        "intermediate_threshold": 55,
        "instructions": (
            "1. Stand tall holding dumbbells at your sides with palms facing inward.\n"
            "2. Keep a slight bend in your elbows and brace your core.\n"
            "3. Raise both arms out to the sides until parallel with the floor.\n"
            "4. Pause briefly at shoulder height without shrugging.\n"
            "5. Lower the weights slowly back to your sides."
        ),
        "coaching_wrong_tip": (
            "Raise your arms all the way up to shoulder height (parallel to the floor) "
            "on each rep without swinging your torso."
        ),
    },
    "Squat": {
        "upper": "SQUAT",
        "short_desc": (
            "Bodyweight or goblet squat tracking using "
            "hip, knee, and ankle depth geometry."
        ),
        "button_text": "START SQUAT",
        "ready_hint": "Step back so hips, knees, and ankles are all visible in camera view.",
        "framing_missing_msg": "Step back so your full lower body (hips, knees, ankles) is visible.",
        "calibration_indices": [11, 12, 13, 14, 15, 16],
        "calibration_joint_label": "hips, knees, and ankles",
        "min_span_ratio": 0.16,
        "angle_direction": "flexion",
        "initial_peak": 180,
        "start_trigger_angle": 155,
        "reset_angle": 162,
        "correct_threshold": 95,
        "intermediate_threshold": 115,
        "instructions": (
            "1. Stand with feet shoulder-width apart (bodyweight or holding a dumbbell at chest).\n"
            "2. Keep your chest proud, core braced, and heels planted flat on the floor.\n"
            "3. Push your hips back and bend your knees until thighs reach parallel (<95° knee angle).\n"
            "4. Keep both knees tracking evenly over your toes without caving inward.\n"
            "5. Drive through your heels to stand tall back to full hip and knee extension."
        ),
        "coaching_wrong_tip": (
            "Descend deeper until your thighs are at least parallel to the floor "
            "(<95° knee angle) while keeping your heels planted."
        ),
    },
}

EXERCISE_NAMES = list(EXERCISES.keys())


# =========================================================
# GEOMETRY & POSE EVALUATION HELPERS
# =========================================================

def calculate_angle(point1, point2, point3):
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


def compute_exercise_angles(exercise_name, points):
    """Returns (left_angle, right_angle) in degrees for the given exercise."""
    if exercise_name in ("Lateral Raise", "Front Raise"):
        # hip -> shoulder -> wrist abduction / flexion angle
        left_angle = calculate_angle(points[11], points[5], points[9])
        right_angle = calculate_angle(points[12], points[6], points[10])
    elif exercise_name == "Squat":
        # hip -> knee -> ankle flexion angle
        left_angle = calculate_angle(points[11], points[13], points[15])
        right_angle = calculate_angle(points[12], points[14], points[16])
    else:
        # shoulder -> elbow -> wrist flexion/extension angle
        left_angle = calculate_angle(points[5], points[7], points[9])
        right_angle = calculate_angle(points[6], points[8], points[10])
    return left_angle, right_angle


def evaluate_framing(result, exercise_name):
    """Checks whether required keypoints for the exercise are visible and well-framed."""
    cfg = EXERCISES.get(exercise_name)
    if cfg is None:
        return False, "Unsupported exercise."

    if result is None or result.keypoints is None:
        return False, "No person detected — step into camera view."

    keypoints = result.keypoints.xy
    if keypoints.shape[0] == 0:
        return False, "No person detected — step into camera view."

    points = keypoints[0].cpu().numpy()
    required_indices = cfg["calibration_indices"]
    joint_label = cfg["calibration_joint_label"]

    required_pts = points[required_indices]
    if not (required_pts > 0).all():
        return False, f"Step back so {joint_label} are visible."

    if result.keypoints.conf is not None and result.keypoints.conf.shape[0] > 0:
        confs = result.keypoints.conf[0].cpu().numpy()
        if (confs[required_indices] < 0.45).any():
            return False, f"Low confidence — improve lighting & keep {joint_label} clear."

    frame_h, frame_w = result.orig_shape
    xs = required_pts[:, 0]
    ys = required_pts[:, 1]
    margin_x = frame_w * 0.04
    margin_y = frame_h * 0.04

    if (
        xs.min() < margin_x
        or xs.max() > (frame_w - margin_x)
        or ys.min() < margin_y
        or ys.max() > (frame_h - margin_y)
    ):
        return False, "Center yourself inside the frame away from the edges."

    if exercise_name == "Squat":
        hip_y = (points[11][1] + points[12][1]) / 2.0
        ankle_y = (points[15][1] + points[16][1]) / 2.0
        leg_span = abs(ankle_y - hip_y)
        if leg_span < frame_h * cfg["min_span_ratio"]:
            return False, "Move slightly closer so your hips, knees, and ankles are clearly visible."
    else:
        shoulder_span = abs(points[6][0] - points[5][0])
        if shoulder_span < frame_w * cfg["min_span_ratio"]:
            return False, "Move slightly closer so your upper body fills more of the frame."

    return True, "Framing verified — hold steady!"


def evaluate_form_cue(exercise_name, points, left_angle, right_angle, pose_state):
    """Returns (cue_text, hex_color) for real-time coaching during active reps."""
    cfg = EXERCISES.get(exercise_name)
    if not cfg:
        return "Tracking active.", "#9EDBC0"

    # Symmetry check across all bilateral exercises
    if abs(left_angle - right_angle) > 26:
        if exercise_name == "Squat":
            return "Keep knees tracking evenly — avoid shifting to one side.", "#E6B566"
        return "Keep both arms moving evenly at the same pace.", "#E6B566"

    if exercise_name == "Bicep Curl":
        left_elbow_drift = abs(points[7][0] - points[5][0])
        right_elbow_drift = abs(points[8][0] - points[6][0])
        shoulder_span = max(1.0, abs(points[6][0] - points[5][0]))
        if max(left_elbow_drift, right_elbow_drift) > shoulder_span * 0.48:
            return "Pin your elbows closer to your torso — avoid swinging.", "#E6B566"
        if pose_state == "up" and (left_angle <= 55 and right_angle <= 55):
            return "Great peak curl! Lower slowly under control.", "#76C893"
        return "Good form — keep elbows tucked and curl smoothly.", "#9EDBC0"

    if exercise_name == "Hammer Curl":
        left_elbow_drift = abs(points[7][0] - points[5][0])
        right_elbow_drift = abs(points[8][0] - points[6][0])
        shoulder_span = max(1.0, abs(points[6][0] - points[5][0]))
        if max(left_elbow_drift, right_elbow_drift) > shoulder_span * 0.45:
            return "Lock your upper arms at your ribs — avoid swinging elbows forward.", "#E6B566"
        if pose_state == "up" and (left_angle <= 60 and right_angle <= 60):
            return "Strong neutral curl peak! Lower smoothly to full extension.", "#76C893"
        return "Good neutral grip form — isolate forearms & brachialis.", "#9EDBC0"

    if exercise_name == "Front Raise":
        hip_mid_x = (points[11][0] + points[12][0]) / 2.0
        shoulder_mid_x = (points[5][0] + points[6][0]) / 2.0
        shoulder_span = max(1.0, abs(points[6][0] - points[5][0]))
        if abs(shoulder_mid_x - hip_mid_x) > shoulder_span * 0.32:
            return "Brace core — avoid leaning your torso backward.", "#E6B566"
        if left_angle > 105 or right_angle > 105:
            return "Stop at shoulder height — avoid swinging weights overhead.", "#E6B566"
        if pose_state == "up" and (left_angle >= 75 and right_angle >= 75):
            return "Parallel shoulder height reached! Lower slowly.", "#76C893"
        return "Good posture — raise dumbbells smoothly to shoulder level.", "#9EDBC0"

    if exercise_name == "Shoulder Press":
        if pose_state == "up" and (left_angle >= 160 and right_angle >= 160):
            return "Full overhead lockout! Lower smoothly to shoulder level.", "#76C893"
        return "Keep core braced and press straight overhead.", "#9EDBC0"

    if exercise_name == "Lateral Raise":
        if left_angle > 105 or right_angle > 105:
            return "Stop at shoulder height — avoid raising arms too high.", "#E6B566"
        if pose_state == "up" and (left_angle >= 75 and right_angle >= 75):
            return "Parallel shoulder height reached! Lower slowly.", "#76C893"
        return "Keep torso upright and raise arms smoothly to shoulder level.", "#9EDBC0"

    if exercise_name == "Squat":
        knee_span = abs(points[14][0] - points[13][0])
        ankle_span = max(1.0, abs(points[16][0] - points[15][0]))
        if knee_span < ankle_span * 0.72:
            return "Push knees outward in line with toes — avoid knee valgus.", "#E6B566"
        if pose_state == "up" and (left_angle <= 95 and right_angle <= 95):
            return "Great parallel squat depth! Drive through heels to stand.", "#76C893"
        return "Keep chest proud, heels flat, and sit hips back.", "#9EDBC0"

    return "Good form — keep moving smoothly.", "#9EDBC0"