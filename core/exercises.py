import math

EXERCISES = {
    "Bicep Curl": {
        "name": "Bicep Curl",
        "upper": "BICEP CURL",
        "muscle_group": "Upper Body",
        "short_desc": "Configure weight, sets, and reps, then launch live AI bicep curl form tracking.",
        "button_text": "START BICEP CURL",
        "angle_joints": (5, 7, 9),        # shoulder -> elbow -> wrist
        "angle_direction": "flexion",     # down (>150°) -> up (<=30° peak)
        "start_trigger_angle": 140.0,
        "reset_angle": 150.0,
        "correct_threshold": 30.0,
        "intermediate_threshold": 50.0,
        "initial_peak": 180.0,
        "calibration_indices": [5, 6, 7, 8, 9, 10],
        "calibration_joints_desc": "shoulders, elbows & wrists",
        "framing_missing_msg": "Arms out of frame — step back so elbows & wrists show.",
        "ready_hint": "Position your shoulders, elbows & wrists in view.",
        "up_cue": "Curling up — squeeze at top (≤30°)",
        "down_cue": "Good posture",
        "check_elbow_drift": True,
        "symmetry_tolerance": 24.0,
        "instructions": (
            "BEFORE YOU BEGIN\n\n"
            "1. Stand in a stable position.\n\n"
            "2. Keep your torso controlled.\n\n"
            "3. Keep your upper arms reasonably steady.\n\n"
            "4. Curl the weights in a controlled way.\n\n"
            "5. Lower the weights slowly.\n\n"
            "6. Avoid swinging your body.\n\n"
            "7. Stop if you experience pain or unusual discomfort."
        ),
        "coaching_wrong_tip": (
            "Several reps did not reach full range of motion. Lower the "
            "dumbbells until your arms are nearly straight (>150°) and curl "
            "all the way up (≤30°) without swinging your elbows."
        ),
    },
    "Shoulder Press": {
        "name": "Shoulder Press",
        "upper": "SHOULDER PRESS",
        "muscle_group": "Upper Body",
        "short_desc": "Configure weight, sets, and reps, then launch live AI shoulder press form tracking.",
        "button_text": "START SHOULDER PRESS",
        "angle_joints": (5, 7, 9),        # shoulder -> elbow -> wrist
        "angle_direction": "extension",   # down (<125°) -> up (>=160° peak)
        "start_trigger_angle": 150.0,
        "reset_angle": 125.0,
        "correct_threshold": 160.0,
        "intermediate_threshold": 145.0,
        "initial_peak": 0.0,
        "calibration_indices": [5, 6, 7, 8, 9, 10],
        "calibration_joints_desc": "shoulders, elbows & wrists",
        "framing_missing_msg": "Arms out of frame — step back so elbows & wrists show.",
        "ready_hint": "Position your shoulders, elbows & wrists in view.",
        "up_cue": "Pressing overhead — extend to ≥160°",
        "down_cue": "Set at shoulder level",
        "check_elbow_drift": False,
        "symmetry_tolerance": 24.0,
        "instructions": (
            "BEFORE YOU BEGIN\n\n"
            "1. Stand with a stable stance.\n\n"
            "2. Keep your torso controlled.\n\n"
            "3. Avoid excessive backward leaning.\n\n"
            "4. Press in a comfortable range.\n\n"
            "5. Keep your wrists reasonably aligned over your elbows.\n\n"
            "6. Do not force your elbows or shoulders into a locked position.\n\n"
            "7. Stop if you experience pain or unusual discomfort."
        ),
        "coaching_wrong_tip": (
            "Several reps stopped short of full overhead extension. Press "
            "the dumbbells smoothly until your elbows reach ≥160° at the top "
            "and lower under control below 125°."
        ),
    },
    "Lateral Raise": {
        "name": "Lateral Raise",
        "upper": "LATERAL RAISE",
        "muscle_group": "Upper Body",
        "short_desc": "Configure weight, sets, and reps, then launch live AI shoulder abduction tracking.",
        "button_text": "START LATERAL RAISE",
        "angle_joints": (11, 5, 9),       # hip -> shoulder -> wrist
        "angle_direction": "abduction",   # down (<25°) -> up (>=75° peak)
        "start_trigger_angle": 35.0,
        "reset_angle": 25.0,
        "correct_threshold": 75.0,
        "intermediate_threshold": 55.0,
        "initial_peak": 0.0,
        "calibration_indices": [5, 6, 9, 10, 11, 12],
        "calibration_joints_desc": "hips, shoulders & wrists",
        "framing_missing_msg": "Hips or wrists out of frame — step back so waist-to-head shows.",
        "ready_hint": "Position your hips, shoulders & wrists in view.",
        "up_cue": "Raising — reach parallel (≥75°)",
        "down_cue": "Controlled stance",
        "check_elbow_drift": False,
        "symmetry_tolerance": 22.0,
        "instructions": (
            "BEFORE YOU BEGIN\n\n"
            "1. Stand tall facing the camera with feet shoulder-width apart.\n\n"
            "2. Keep your hips, shoulders, and wrists visible in frame.\n\n"
            "3. Maintain a slight, comfortable bend in your elbows.\n\n"
            "4. Raise both arms out to your sides until parallel with the floor.\n\n"
            "5. Avoid shrugging your shoulders or swinging your torso.\n\n"
            "6. Lower the weights slowly back to your sides with control.\n\n"
            "7. Stop if you experience shoulder pinching or discomfort."
        ),
        "coaching_wrong_tip": (
            "Several reps stopped below shoulder height. Raise both arms "
            "smoothly out to your sides until they reach parallel (≥75° "
            "abduction) and lower with control back to your sides (<25°)."
        ),
    },
}

EXERCISE_NAMES = list(EXERCISES.keys())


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
    cfg = EXERCISES.get(exercise_name)
    if not cfg:
        return None, None

    j1, j2, j3 = cfg["angle_joints"]
    # Right side COCO keypoints are +1 offset from left side keypoints
    left_angle = calculate_angle(points[j1], points[j2], points[j3])
    right_angle = calculate_angle(points[j1 + 1], points[j2 + 1], points[j3 + 1])
    return left_angle, right_angle


def evaluate_framing(result, exercise_name):
    cfg = EXERCISES.get(exercise_name)
    if not cfg:
        return False, "Unsupported exercise configuration."

    if result is None or result.keypoints is None:
        return False, "No person detected — step into camera view."

    keypoints_xy = result.keypoints.xy
    if keypoints_xy.shape[0] == 0:
        return False, "No person detected — step into camera view."

    points = keypoints_xy[0].cpu().numpy()

    confs = None
    if getattr(result.keypoints, "conf", None) is not None:
        if result.keypoints.conf.shape[0] > 0:
            confs = result.keypoints.conf[0].cpu().numpy()

    req_indices = cfg["calibration_indices"]
    joint_desc = cfg["calibration_joints_desc"]

    for idx in req_indices:
        x_val, y_val = points[idx]
        if x_val <= 0 or y_val <= 0:
            return False, f"Framing check: keep {joint_desc} fully in frame."
        if confs is not None and confs[idx] < 0.50:
            return (
                False,
                f"Low keypoint confidence — improve lighting or step back ({joint_desc})."
            )

    shoulder_span = math.hypot(
        float(points[5][0] - points[6][0]),
        float(points[5][1] - points[6][1])
    )
    if shoulder_span < 45:
        return False, "Too far from camera — step closer so joints track accurately."
    if shoulder_span > 460:
        return False, "Too close to camera — step back so full arm range fits in frame."

    return True, "Framing locked — hold steady..."


def evaluate_form_cue(exercise_name, points, left_angle, right_angle, pose_state):
    cfg = EXERCISES.get(exercise_name)
    if not cfg:
        return f"Tracked • L: {int(left_angle)}° | R: {int(right_angle)}°", "#9EDBC0"

    if cfg.get("check_elbow_drift"):
        shoulder_span = max(
            1.0,
            math.hypot(
                float(points[5][0] - points[6][0]),
                float(points[5][1] - points[6][1])
            )
        )
        left_drift = abs(float(points[7][0] - points[5][0])) / shoulder_span
        right_drift = abs(float(points[8][0] - points[6][0])) / shoulder_span
        if left_drift > 0.42 or right_drift > 0.42:
            return (
                "Keep elbows tucked close to your sides — avoid swinging.",
                "#E6B566"
            )

    angle_diff = abs(left_angle - right_angle)
    if angle_diff > cfg.get("symmetry_tolerance", 24.0):
        return (
            f"Even out both sides (L: {int(left_angle)}° vs R: {int(right_angle)}°).",
            "#E6B566"
        )

    prefix = cfg["up_cue"] if pose_state == "up" else cfg["down_cue"]
    return f"{prefix} • L: {int(left_angle)}° | R: {int(right_angle)}°", "#9EDBC0"