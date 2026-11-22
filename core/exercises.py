import math
import cv2
import numpy as np


# =========================================================
# EXERCISE REGISTRY & BIOMECHANICAL RULES
# =========================================================
# COCO 17-keypoint indices used by YOLOv8-pose:
#   0: nose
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
            "Supinated bicep curl tracking (1 or 2 dumbbells; front, left, or right view) "
            "with elbow-pin verification."
        ),
        "button_text": "START BICEP CURL",
        "ready_hint": "Keep shoulder, elbow, and wrist visible (works with 1 or 2 dumbbells).",
        "framing_missing_msg": "Keep shoulder, elbow, and wrist visible in camera view.",
        "calibration_indices": [5, 6, 7, 8, 9, 10],
        "left_indices": [5, 7, 9],
        "right_indices": [6, 8, 10],
        "calibration_joint_label": "shoulders, elbows, and wrists",
        "min_span_ratio": 0.07,
        "angle_direction": "flexion",
        "initial_peak": 180,
        "start_trigger_angle": 144,
        "reset_angle": 152,
        "correct_threshold": 64,
        "intermediate_threshold": 90,
        "supports_arm_mode": True,
        "instructions": (
            "1. Select 2 ARMS, 1 ARM (AUTO switch), LEFT ARM, or RIGHT ARM.\n"
            "2. Stand or sit tall with palms facing forward (supinated grip).\n"
            "3. Pin your elbows close to your ribs and curl toward your shoulders.\n"
            "4. Lower slowly back to full arm extension without swinging."
        ),
        "coaching_wrong_tip": (
            "Curl all the way up toward your shoulders while keeping elbows "
            "pinned to your sides."
        ),
        "guide": {
            "setup": [
                "Choose 2 ARMS for dual dumbbells or 1 ARM (AUTO) to work one arm or switch hands mid-set.",
                "Grip dumbbells with palms facing forward and pin elbows to your ribs."
            ],
            "execution": [
                "Exhale and curl smoothly toward your shoulders (~60° elbow angle).",
                "Lower over 2–3 seconds to full extension without torso sway."
            ],
            "mistakes": [
                "Swinging hips or letting elbows drift forward away from the torso.",
                "Stopping halfway down instead of extending arms fully between reps."
            ]
        },
    },
    "Hammer Curl": {
        "upper": "HAMMER CURL",
        "short_desc": (
            "Neutral-grip brachialis curl tracking (1 or 2 dumbbells) — supports "
            "inward cross-chest or straight neutral curling paths."
        ),
        "button_text": "START HAMMER CURL",
        "ready_hint": "Neutral palms facing inward; curl thumbs up toward chest/front delts.",
        "framing_missing_msg": "Keep shoulder, elbow, and wrist visible in camera view.",
        "calibration_indices": [5, 6, 7, 8, 9, 10],
        "left_indices": [5, 7, 9],
        "right_indices": [6, 8, 10],
        "calibration_joint_label": "shoulders, elbows, and wrists",
        "min_span_ratio": 0.07,
        "angle_direction": "flexion",
        "initial_peak": 180,
        "start_trigger_angle": 144,
        "reset_angle": 152,
        "correct_threshold": 74,
        "intermediate_threshold": 98,
        "supports_arm_mode": True,
        "instructions": (
            "1. Hold 1 or 2 dumbbells with palms facing inward (neutral hammer grip).\n"
            "2. Keep elbows pinned close to your ribs.\n"
            "3. Curl thumbs upward toward your front shoulders without flaring wrists wide.\n"
            "4. Lower under control back to full extension."
        ),
        "coaching_wrong_tip": (
            "Keep a neutral hammer grip curling upward toward your chest/front shoulder "
            "with elbows pinned—avoid flaring wrists wide outside your shoulders."
        ),
        "guide": {
            "setup": [
                "Select 2 ARMS or 1 ARM (AUTO) if curling one dumbbell at a time.",
                "Hold dumbbells with palms facing inward toward your body and elbows tucked."
            ],
            "execution": [
                "Drive thumbs upward toward your chest/front delts.",
                "Keep wrists stacked within shoulder width—do not flare wide.",
                "Lower with a controlled 2-second eccentric back to full extension."
            ],
            "mistakes": [
                "Flaring wrists wide outside the shoulders like a wide supinated curl.",
                "Swinging elbows forward or leaning back at the top."
            ]
        },
    },
    "Front Raise": {
        "upper": "FRONT RAISE",
        "short_desc": (
            "Anterior deltoid front-plane raise tracking (1 or 2 dumbbells; "
            "calibrated for front, left-side, and right-side camera views)."
        ),
        "button_text": "START FRONT RAISE",
        "ready_hint": "Front or side view: keep hips, shoulders, elbows, and wrists visible.",
        "framing_missing_msg": "Step back so hips, shoulders, elbows, and wrists stay in frame.",
        "calibration_indices": [5, 6, 7, 8, 9, 10, 11, 12],
        "left_indices": [11, 5, 9],
        "right_indices": [12, 6, 10],
        "calibration_joint_label": "hips, shoulders, elbows, and wrists",
        "min_span_ratio": 0.08,
        "angle_direction": "abduction",
        "initial_peak": 0,
        "start_trigger_angle": 28,
        "reset_angle": 22,
        "correct_threshold": 62,
        "intermediate_threshold": 45,
        "supports_arm_mode": True,
        "instructions": (
            "1. Stand tall (front or side view) holding 1 or 2 dumbbells in front of thighs.\n"
            "2. Keep elbows nearly straight (fixed micro-bend) throughout the lift.\n"
            "3. Raise the dumbbell(s) straight FORWARD to shoulder height.\n"
            "4. Lower slowly back to thigh level without leaning back."
        ),
        "coaching_wrong_tip": (
            "Raise the dumbbell straight forward to shoulder height with a straight arm—"
            "avoid bending your elbow like a curl."
        ),
        "guide": {
            "setup": [
                "Works with 2 dumbbells together or 1 dumbbell alternating arms.",
                "Keep a rigid micro-bend in the elbow and brace your core."
            ],
            "execution": [
                "Raise arm(s) straight forward in front of your chest up to shoulder level.",
                "Lower smoothly back to thigh level without torso swing."
            ],
            "mistakes": [
                "Bending the elbow sharply mid-lift like a bicep curl.",
                "Swinging the torso backward to heave weights up."
            ]
        },
    },
    "Shoulder Press": {
        "upper": "SHOULDER PRESS",
        "short_desc": (
            "Overhead dumbbell press tracking (1 or 2 dumbbells; front or side view) "
            "with perspective-calibrated lockout detection."
        ),
        "button_text": "START SHOULDER PRESS",
        "ready_hint": "Front or side view: keep shoulders, elbows, and wrists visible.",
        "framing_missing_msg": "Keep shoulders, elbows, and wrists visible in camera view.",
        "calibration_indices": [5, 6, 7, 8, 9, 10],
        "left_indices": [5, 7, 9],
        "right_indices": [6, 8, 10],
        "calibration_joint_label": "shoulders, elbows, and wrists",
        "min_span_ratio": 0.07,
        "angle_direction": "abduction",
        "initial_peak": 0,
        "start_trigger_angle": 100,
        "reset_angle": 92,
        "correct_threshold": 140,
        "intermediate_threshold": 120,
        "supports_arm_mode": True,
        "instructions": (
            "1. Hold 1 or 2 dumbbells at shoulder height with palms facing forward.\n"
            "2. Brace your core and keep your torso upright.\n"
            "3. Press straight overhead until arm(s) extend near your ears.\n"
            "4. Lower smoothly back to shoulder height."
        ),
        "coaching_wrong_tip": (
            "Press the dumbbell all the way overhead until your elbow reaches full "
            "extension before lowering back to shoulder level."
        ),
        "guide": {
            "setup": [
                "Select 2 ARMS or 1 ARM (AUTO) for single-arm overhead pressing.",
                "Position dumbbell(s) at shoulder level with forearm vertical."
            ],
            "execution": [
                "Exhale and drive weight(s) straight overhead until wrist stacks above shoulder.",
                "Lower smoothly back to shoulder height with control."
            ],
            "mistakes": [
                "Stopping halfway up before reaching full overhead extension.",
                "Overarching the lower back during the press."
            ]
        },
    },
    "Lateral Raise": {
        "upper": "LATERAL RAISE",
        "short_desc": (
            "Side-plane deltoid abduction tracking (1 or 2 dumbbells) — calibrated "
            "for outward arm elevation and natural elbow micro-bend."
        ),
        "button_text": "START LATERAL RAISE",
        "ready_hint": "Face camera with hips, shoulders, elbows, and wrists in view.",
        "framing_missing_msg": "Step back so hips, shoulders, elbows, and wrists stay in frame.",
        "calibration_indices": [5, 6, 7, 8, 9, 10, 11, 12],
        "left_indices": [11, 5, 9],
        "right_indices": [12, 6, 10],
        "calibration_joint_label": "hips, shoulders, elbows, and wrists",
        "min_span_ratio": 0.08,
        "angle_direction": "abduction",
        "initial_peak": 0,
        "start_trigger_angle": 28,
        "reset_angle": 22,
        "correct_threshold": 62,
        "intermediate_threshold": 45,
        "supports_arm_mode": True,
        "instructions": (
            "1. Stand tall facing the camera holding 1 or 2 dumbbells at your sides.\n"
            "2. Keep a slight, fixed micro-bend in your elbow(s) throughout the lift.\n"
            "3. Raise arm(s) OUT TO THE SIDE until parallel with the floor.\n"
            "4. Lower slowly back to your side."
        ),
        "coaching_wrong_tip": (
            "Sweep your arm out to the side up to shoulder height with a fixed micro-bend—"
            "avoid bending your elbow like a curl."
        ),
        "guide": {
            "setup": [
                "Stand tall facing the webcam with 1 or 2 dumbbells at your sides.",
                "Maintain a fixed micro-bend in the elbow and keep chest lifted."
            ],
            "execution": [
                "Sweep arm(s) outward to the side up to shoulder level (~70°–90°).",
                "Lead with the elbow and lower slowly over 2–3 seconds."
            ],
            "mistakes": [
                "Raising arm straight forward in front of the chest (Front Raise motion).",
                "Bending the elbow sharply like a curl during the raise."
            ]
        },
    },
    "Squat": {
        "upper": "SQUAT",
        "short_desc": (
            "Adaptive full-body (front & side view) AND desktop upper-body "
            "vertical squat tracking with full skeletal overlay."
        ),
        "button_text": "START SQUAT",
        "ready_hint": "Full-body (front/side) OR desktop view (hips & shoulders visible).",
        "framing_missing_msg": "Keep hips & shoulders (or full legs) visible in camera view.",
        "calibration_indices": [5, 6, 11, 12],
        "left_indices": [11, 13, 15],
        "right_indices": [12, 14, 16],
        "calibration_joint_label": "hips and shoulders (or full legs)",
        "min_span_ratio": 0.08,
        "angle_direction": "flexion",
        "initial_peak": 180,
        "start_trigger_angle": 152,
        "reset_angle": 160,
        "correct_threshold": 100,
        "intermediate_threshold": 122,
        "supports_arm_mode": False,
        "instructions": (
            "1. Works in FULL-BODY view (front or left/right side) OR DESKTOP view (hips & shoulders).\n"
            "2. Stand with feet shoulder-width apart and brace your core.\n"
            "3. Sit hips back and descend until thighs reach parallel.\n"
            "4. Drive through heels to stand tall back to your starting height."
        ),
        "coaching_wrong_tip": (
            "Squat deeper until thighs reach parallel to the floor before "
            "standing back up to full extension."
        ),
        "guide": {
            "setup": [
                "Full-body mode: stand back (front or 90° side profile) with hips, knees, and ankles visible.",
                "Desktop mode: stand so shoulders and hips are visible — vertical squat drop is tracked automatically."
            ],
            "execution": [
                "Push hips back and bend knees smoothly until thighs reach parallel.",
                "Keep chest proud and drive evenly back up to standing posture."
            ],
            "mistakes": [
                "Cutting depth shallow before reaching parallel.",
                "Letting knees cave inward on the ascent."
            ]
        },
    },
}

EXERCISE_NAMES = list(EXERCISES.keys())


# =========================================================
# GENTLE LOW-LIGHT ENHANCEMENT
# =========================================================

_CLAHE_CACHE = None


def enhance_frame_for_pose(frame_bgr):
    """
    Applies gentle LAB-space CLAHE contrast recovery ONLY when the room is genuinely
    dark (mean luminance < 68). Leaves normal/bright rooms untouched.
    """
    global _CLAHE_CACHE
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))

    if mean_luma < 68.0:
        if _CLAHE_CACHE is None:
            _CLAHE_CACHE = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_chan = _CLAHE_CACHE.apply(l_chan)
        return cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    return frame_bgr


# =========================================================
# GEOMETRY, ORIENTATION & BIOMECHANICAL PLANE VALIDATION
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


def _triplet_valid(points, confs, indices, min_conf=0.22):
    pts = points[indices]
    if not (pts > 0).all():
        return False, 0.0
    if confs is None:
        return True, 1.0
    sub_conf = confs[indices]
    mean_c = float(np.mean(sub_conf))
    min_c = float(np.min(sub_conf))
    return (min_c >= min_conf), mean_c


def _best_hip_for_side(points, confs, side="LEFT"):
    """
    In side profiles (especially LEFT SIDE), YOLOv8 often assigns higher confidence
    to the opposite hip keypoint because both hips overlap in 2D. Returns the best
    visible hip coordinate (or a vertical plumb point below the shoulder if hips
    are occluded) so Front Raise / Lateral Raise never fail on Left Side view.
    """
    primary_idx = 11 if side == "LEFT" else 12
    secondary_idx = 12 if side == "LEFT" else 11
    sh_idx = 5 if side == "LEFT" else 6

    p_ok = (points[primary_idx] > 0).all()
    s_ok = (points[secondary_idx] > 0).all()
    p_conf = float(confs[primary_idx]) if (confs is not None and p_ok) else (1.0 if p_ok else 0.0)
    s_conf = float(confs[secondary_idx]) if (confs is not None and s_ok) else (1.0 if s_ok else 0.0)

    if p_ok and p_conf >= 0.20:
        return points[primary_idx], True, p_conf
    if s_ok and s_conf >= 0.20:
        return points[secondary_idx], True, s_conf
    if (points[sh_idx] > 0).all():
        # Vertical torso plumb fallback directly below shoulder
        plumb = np.array([points[sh_idx][0], points[sh_idx][1] + 120.0], dtype=np.float32)
        return plumb, True, 0.35
    return np.array([0.0, 0.0], dtype=np.float32), False, 0.0


def get_body_scale_and_view(points, confs=None):
    """
    Computes an orientation-invariant body scale and detects camera view orientation
    ('FRONT', 'LEFT SIDE', 'RIGHT SIDE').
    """
    l_sh_ok, l_sh_c = _triplet_valid(points, confs, [5, 7], min_conf=0.22)
    r_sh_ok, r_sh_c = _triplet_valid(points, confs, [6, 8], min_conf=0.22)

    shoulder_span = (
        abs(float(points[6][0] - points[5][0]))
        if (points[5][0] > 0 and points[6][0] > 0)
        else 0.0
    )

    torso_heights = []
    if points[5][1] > 0 and points[11][1] > 0:
        torso_heights.append(abs(float(points[11][1] - points[5][1])))
    if points[6][1] > 0 and points[12][1] > 0:
        torso_heights.append(abs(float(points[12][1] - points[6][1])))
    torso_h = sum(torso_heights) / len(torso_heights) if torso_heights else 0.0

    arm_lens = []
    if points[5][0] > 0 and points[7][0] > 0:
        arm_lens.append(math.hypot(points[7][0] - points[5][0], points[7][1] - points[5][1]))
    if points[6][0] > 0 and points[8][0] > 0:
        arm_lens.append(math.hypot(points[8][0] - points[6][0], points[8][1] - points[6][1]))
    upper_arm = sum(arm_lens) / len(arm_lens) if arm_lens else 40.0

    body_scale = max(shoulder_span, torso_h * 0.58, upper_arm * 1.15, 25.0)

    if l_sh_ok and not r_sh_ok:
        view_mode = "LEFT SIDE"
    elif r_sh_ok and not l_sh_ok:
        view_mode = "RIGHT SIDE"
    elif torso_h > 20.0 and shoulder_span < torso_h * 0.34:
        view_mode = "LEFT SIDE" if l_sh_c >= r_sh_c else "RIGHT SIDE"
    else:
        view_mode = "FRONT"

    return body_scale, view_mode


def get_full_arm_reach_px(points):
    """Estimates total upper-arm + forearm pixel length for lateral/front spread normalization."""
    reaches = []
    if (points[[5, 7, 9]] > 0).all():
        u = math.hypot(points[7][0] - points[5][0], points[7][1] - points[5][1])
        f = math.hypot(points[9][0] - points[7][0], points[9][1] - points[7][1])
        reaches.append(u + f)
    if (points[[6, 8, 10]] > 0).all():
        u = math.hypot(points[8][0] - points[6][0], points[8][1] - points[6][1])
        f = math.hypot(points[10][0] - points[8][0], points[10][1] - points[8][1])
        reaches.append(u + f)
    return (sum(reaches) / len(reaches)) if reaches else 80.0


def compute_desk_squat_pseudo_angle(points, confs, baseline_hip_y=None):
    """
    Computes a pseudo knee-angle equivalent (170° standing -> 85° deep squat) using
    vertical shoulder/hip descent normalized by body scale so Squats work accurately
    from a FRONT angle (where 2D knee flexion foreshortens) AND on a desktop webcam
    where knees/ankles are below the frame.
    """
    body_scale, _ = get_body_scale_and_view(points, confs)

    hip_ys = []
    if points[11][1] > 0 and (confs is None or confs[11] >= 0.22):
        hip_ys.append(float(points[11][1]))
    if points[12][1] > 0 and (confs is None or confs[12] >= 0.22):
        hip_ys.append(float(points[12][1]))

    sh_ys = []
    if points[5][1] > 0 and (confs is None or confs[5] >= 0.22):
        sh_ys.append(float(points[5][1]))
    if points[6][1] > 0 and (confs is None or confs[6] >= 0.22):
        sh_ys.append(float(points[6][1]))

    if not hip_ys and not sh_ys:
        return 170.0, None, False

    if hip_ys and sh_ys:
        anchor_y = 0.65 * (sum(hip_ys) / len(hip_ys)) + 0.35 * (sum(sh_ys) / len(sh_ys))
    elif hip_ys:
        anchor_y = sum(hip_ys) / len(hip_ys)
    else:
        anchor_y = sum(sh_ys) / len(sh_ys)

    ref_y = baseline_hip_y if baseline_hip_y is not None else anchor_y
    drop_px = max(0.0, anchor_y - ref_y)
    drop_ratio = drop_px / max(1.0, body_scale)

    # Map normalized vertical drop: 0.0 -> 170° (standing), 0.70 -> 93° (parallel squat)
    pseudo_angle = max(65.0, min(175.0, 170.0 - (drop_ratio * 110.0)))
    return pseudo_angle, anchor_y, True


def compute_exercise_angles(
    exercise_name,
    points,
    confs=None,
    baseline_squat_y=None,
    preferred_view="AUTO",
    arm_mode="2 ARMS",
):
    """
    Returns (left_angle, right_angle, active_angle, tracking_mode, active_side).
    """
    cfg = EXERCISES.get(exercise_name)
    _, auto_view = get_body_scale_and_view(points, confs)
    pref = (preferred_view or "AUTO").upper()
    a_mode = (arm_mode or "2 ARMS").upper()

    if cfg is None:
        l_ang = calculate_angle(points[5], points[7], points[9])
        r_ang = calculate_angle(points[6], points[8], points[10])
        return l_ang, r_ang, (l_ang + r_ang) / 2.0, auto_view, "BOTH"

    l_idx = cfg["left_indices"]
    r_idx = cfg["right_indices"]

    # For Front Raise & Lateral Raise, use side-resilient hip lookup so Left Side view
    # works identically to Right Side view even when the far hip keypoint is occluded
    if exercise_name in ("Front Raise", "Lateral Raise"):
        l_sh_w_ok, l_sw_c = _triplet_valid(points, confs, [5, 9], min_conf=0.20)
        r_sh_w_ok, r_sw_c = _triplet_valid(points, confs, [6, 10], min_conf=0.20)
        l_hip_pt, l_hip_ok, l_h_c = _best_hip_for_side(points, confs, "LEFT")
        r_hip_pt, r_hip_ok, r_h_c = _best_hip_for_side(points, confs, "RIGHT")

        l_ok = l_sh_w_ok and l_hip_ok
        r_ok = r_sh_w_ok and r_hip_ok
        l_conf = (l_sw_c + l_h_c) / 2.0
        r_conf = (r_sw_c + r_h_c) / 2.0

        left_angle = (
            calculate_angle(l_hip_pt, points[5], points[9])
            if l_ok
            else 0.0
        )
        right_angle = (
            calculate_angle(r_hip_pt, points[6], points[10])
            if r_ok
            else 0.0
        )
    else:
        l_ok, l_conf = _triplet_valid(points, confs, l_idx, min_conf=0.20)
        r_ok, r_conf = _triplet_valid(points, confs, r_idx, min_conf=0.20)

        left_angle = (
            calculate_angle(points[l_idx[0]], points[l_idx[1]], points[l_idx[2]])
            if (points[l_idx] > 0).all()
            else 180.0
        )
        right_angle = (
            calculate_angle(points[r_idx[0]], points[r_idx[1]], points[r_idx[2]])
            if (points[r_idx] > 0).all()
            else 180.0
        )

    # Special Squat handling:
    # - In DESK MODE (ankles/knees cropped), use vertical hip/shoulder drop.
    # - In FRONT VIEW (where 2D knee flexion foreshortens toward camera), combine 2D knee
    #   angle with vertical hip drop via min(knee_angle, pseudo_angle) so front-facing squats
    #   count and grade just as reliably as side-angle squats!
    if exercise_name == "Squat":
        pseudo_ang, _, desk_ok = compute_desk_squat_pseudo_angle(
            points,
            confs,
            baseline_hip_y=baseline_squat_y,
        )
        if not (l_ok or r_ok):
            if desk_ok:
                label_view = auto_view if pref == "AUTO" else pref
                return pseudo_ang, pseudo_ang, pseudo_ang, f"DESK ({label_view})", "BOTH"

        eff_view = auto_view if pref == "AUTO" else pref
        if eff_view == "FRONT" and desk_ok and baseline_squat_y is not None:
            if l_ok and r_ok:
                raw_knee = (left_angle * l_conf + right_angle * r_conf) / max(0.01, l_conf + r_conf)
            else:
                raw_knee = left_angle if l_ok else right_angle
            hybrid_ang = min(raw_knee, pseudo_ang)
            return left_angle, right_angle, hybrid_ang, "FRONT", "BOTH"

    is_flexion = cfg["angle_direction"] == "flexion"
    supports_arms = cfg.get("supports_arm_mode", False)

    # Explicit single-arm lock (either via View selector or Arm selector)
    if pref == "LEFT SIDE" or (supports_arms and a_mode == "LEFT ARM"):
        tag = "LEFT SIDE" if pref == "LEFT SIDE" else f"{auto_view} • L-ARM"
        return left_angle, right_angle, left_angle, tag, "LEFT"

    if pref == "RIGHT SIDE" or (supports_arms and a_mode == "RIGHT ARM"):
        tag = "RIGHT SIDE" if pref == "RIGHT SIDE" else f"{auto_view} • R-ARM"
        return left_angle, right_angle, right_angle, tag, "RIGHT"

    # 1 ARM (AUTO): dynamically follow whichever arm is actively flexing/raising
    if supports_arms and a_mode == "1 ARM (AUTO)":
        base_v = auto_view if pref == "AUTO" else pref
        if l_ok and r_ok:
            if is_flexion:
                if left_angle <= right_angle - 8.0:
                    return left_angle, right_angle, left_angle, f"{base_v} • 1-ARM (L)", "LEFT"
                if right_angle <= left_angle - 8.0:
                    return left_angle, right_angle, right_angle, f"{base_v} • 1-ARM (R)", "RIGHT"
                active_ang = min(left_angle, right_angle)
                side = "LEFT" if left_angle <= right_angle else "RIGHT"
                return left_angle, right_angle, active_ang, f"{base_v} • 1-ARM", side
            else:
                if left_angle >= right_angle + 8.0:
                    return left_angle, right_angle, left_angle, f"{base_v} • 1-ARM (L)", "LEFT"
                if right_angle >= left_angle + 8.0:
                    return left_angle, right_angle, right_angle, f"{base_v} • 1-ARM (R)", "RIGHT"
                active_ang = max(left_angle, right_angle)
                side = "LEFT" if left_angle >= right_angle else "RIGHT"
                return left_angle, right_angle, active_ang, f"{base_v} • 1-ARM", side
        if l_ok:
            return left_angle, right_angle, left_angle, f"{base_v} • 1-ARM (L)", "LEFT"
        if r_ok:
            return left_angle, right_angle, right_angle, f"{base_v} • 1-ARM (R)", "RIGHT"

    # Standard 2-Arm / Bilateral or Auto-Side view
    if pref == "FRONT":
        if l_ok and r_ok:
            total_c = max(0.01, l_conf + r_conf)
            weighted_ang = (left_angle * l_conf + right_angle * r_conf) / total_c
            return left_angle, right_angle, weighted_ang, "FRONT", "BOTH"
        if l_ok:
            return left_angle, right_angle, left_angle, "FRONT (L-VIS)", "LEFT"
        if r_ok:
            return left_angle, right_angle, right_angle, "FRONT (R-VIS)", "RIGHT"
        return left_angle, right_angle, (left_angle + right_angle) / 2.0, "FRONT", "BOTH"

    # AUTO view selection
    if l_ok and r_ok:
        total_c = max(0.01, l_conf + r_conf)
        weighted_ang = (left_angle * l_conf + right_angle * r_conf) / total_c
        return left_angle, right_angle, weighted_ang, auto_view, "BOTH"

    if l_ok and not r_ok:
        return left_angle, right_angle, left_angle, "LEFT SIDE", "LEFT"
    if r_ok and not l_ok:
        return left_angle, right_angle, right_angle, "RIGHT SIDE", "RIGHT"

    if l_conf >= r_conf:
        return left_angle, right_angle, left_angle, "LEFT SIDE", "LEFT"
    return left_angle, right_angle, right_angle, "RIGHT SIDE", "RIGHT"


def validate_exercise_form_gate(
    exercise_name,
    points,
    confs,
    pose_state,
    tracking_mode="FRONT",
    active_side="BOTH",
    active_angle=None,
):
    """
    Mirror-invariant biomechanical form & movement-plane validation.
    """
    if points is None:
        return True, None

    body_scale, view_mode = get_body_scale_and_view(points, confs)
    arm_reach = get_full_arm_reach_px(points)
    is_side = "SIDE" in tracking_mode or "SIDE" in view_mode

    l_arm_ok, _ = _triplet_valid(points, confs, [5, 7, 9], min_conf=0.22)
    r_arm_ok, _ = _triplet_valid(points, confs, [6, 8, 10], min_conf=0.22)

    check_left = l_arm_ok and active_side in ("BOTH", "LEFT")
    check_right = r_arm_ok and active_side in ("BOTH", "RIGHT")

    if points[5][0] > 0 and points[6][0] > 0:
        torso_center_x = (float(points[5][0]) + float(points[6][0])) / 2.0
    elif points[5][0] > 0:
        torso_center_x = float(points[5][0])
    else:
        torso_center_x = float(points[6][0])

    # 1. HAMMER CURL: Only penalize if wrist flares outside the SHOULDER line
    # (so 2-arm neutral/cross-chest hammer curls never get falsely flagged)
    if exercise_name == "Hammer Curl":
     if not is_side:
         if check_left:
             l_sh_out = abs(float(points[5][0]) - torso_center_x)
             l_wrist_out = abs(float(points[9][0]) - torso_center_x)
             if (l_wrist_out - l_sh_out) > body_scale * 0.28:
                 return (
                     False,
                     "Wrists flared wide outside shoulders — curl upward in a neutral hammer grip."
                 )
         if check_right:
             r_sh_out = abs(float(points[6][0]) - torso_center_x)
             r_wrist_out = abs(float(points[10][0]) - torso_center_x)
             if (r_wrist_out - r_sh_out) > body_scale * 0.28:
                 return (
                     False,
                     "Wrists flared wide outside shoulders — curl upward in a neutral hammer grip."
                 )

     if check_left and abs(float(points[7][0] - points[5][0])) > body_scale * 0.58:
         return False, "Keep elbow pinned to your ribs — avoid swinging upper arm."
     if check_right and abs(float(points[8][0] - points[6][0])) > body_scale * 0.58:
         return False, "Keep elbow pinned to your ribs — avoid swinging upper arm."

    elif exercise_name == "Bicep Curl":
        if check_left and abs(float(points[7][0] - points[5][0])) > body_scale * 0.58:
            return False, "Pin your elbow closer to your torso — avoid swinging."
        if check_right and abs(float(points[8][0] - points[6][0])) > body_scale * 0.58:
            return False, "Pin your elbow closer to your torso — avoid swinging."

    # 2. FRONT RAISE & LATERAL RAISE:
    # Only enforce straight-arm check (< 105° elbow bend) and check lateral spread ONLY
    # near peak elevation (eff_angle >= 52°) in FRONT view so transition frames never fail!
    # Inside validate_exercise_form_gate() -> Front Raise / Lateral Raise & Shoulder Press:
    elif exercise_name in ("Front Raise", "Lateral Raise"):
        elbow_angles = []
        if check_left:
            elbow_angles.append(calculate_angle(points[5], points[7], points[9]))
        if check_right:
            elbow_angles.append(calculate_angle(points[6], points[8], points[10]))

        min_elbow_deg = 75.0 if (exercise_name == "Front Raise" and not is_side) else 105.0
        if elbow_angles and min(elbow_angles) < min_elbow_deg:
            return (
                False,
                "Keep arm extended with only a slight micro-bend — do not curl the weight."
            )

        eff_ang = active_angle if active_angle is not None else 0.0
        if (
            exercise_name == "Lateral Raise"
            and pose_state == "up"
            and eff_ang >= 52.0
            and not is_side
        ):
            spreads = []
            if check_left:
                spreads.append(abs(float(points[9][0] - points[5][0])) / max(1.0, arm_reach))
            if check_right:
                spreads.append(abs(float(points[10][0] - points[6][0])) / max(1.0, arm_reach))

            if spreads and (sum(spreads) / len(spreads)) < 0.34:
                return (
                    False,
                    "Sweep arm OUT to the side — avoid raising straight forward."
                )

    elif exercise_name == "Shoulder Press":
        eff_ang = active_angle if active_angle is not None else 0.0
        if pose_state == "up" and eff_ang >= 125.0:
            l_lifted = check_left and (points[9][1] < (points[5][1] - body_scale * 0.20))
            r_lifted = check_right and (points[10][1] < (points[6][1] - body_scale * 0.20))
            if (check_left or check_right) and not (l_lifted or r_lifted):
                return False, "Press dumbbell higher overhead above shoulder level."

    return True, None


def evaluate_framing(result, exercise_name, preferred_view="AUTO", arm_mode="2 ARMS"):
    """
    Checks whether required keypoints for the exercise, view mode, and arm mode
    are visible and well-framed.
    """
    cfg = EXERCISES.get(exercise_name)
    if cfg is None:
        return False, "Unsupported exercise."

    if result is None or result.keypoints is None:
        return False, "No person detected — step into camera view."

    keypoints = result.keypoints.xy
    if keypoints.shape[0] == 0:
        return False, "No person detected — step into camera view."

    points = keypoints[0].cpu().numpy()
    confs = (
        result.keypoints.conf[0].cpu().numpy()
        if (result.keypoints.conf is not None and result.keypoints.conf.shape[0] > 0)
        else None
    )

    pref = (preferred_view or "AUTO").upper()
    a_mode = (arm_mode or "2 ARMS").upper()
    l_idx = cfg["left_indices"]
    r_idx = cfg["right_indices"]
    joint_label = cfg["calibration_joint_label"]

    if exercise_name in ("Front Raise", "Lateral Raise"):
        l_sw_ok, _ = _triplet_valid(points, confs, [5, 9], min_conf=0.22)
        r_sw_ok, _ = _triplet_valid(points, confs, [6, 10], min_conf=0.22)
        _, l_h_ok, _ = _best_hip_for_side(points, confs, "LEFT")
        _, r_h_ok, _ = _best_hip_for_side(points, confs, "RIGHT")
        l_ok = l_sw_ok and l_h_ok
        r_ok = r_sw_ok and r_h_ok
    else:
        l_ok, _ = _triplet_valid(points, confs, l_idx, min_conf=0.24)
        r_ok, _ = _triplet_valid(points, confs, r_idx, min_conf=0.24)

    desk_squat_ok = False
    if exercise_name == "Squat" and not (l_ok or r_ok):
        _, _, desk_squat_ok = compute_desk_squat_pseudo_angle(points, confs)
        if not desk_squat_ok:
            return False, "Keep shoulders & hips (or full legs) visible in camera view."
    else:
        need_left = (pref == "LEFT SIDE") or (cfg.get("supports_arm_mode") and a_mode == "LEFT ARM")
        need_right = (pref == "RIGHT SIDE") or (cfg.get("supports_arm_mode") and a_mode == "RIGHT ARM")

        if need_left and not l_ok:
            return False, f"LEFT ARM/SIDE selected — show your left {joint_label}."
        if need_right and not r_ok:
            return False, f"RIGHT ARM/SIDE selected — show your right {joint_label}."
        if pref == "FRONT" and a_mode == "2 ARMS" and not (l_ok and r_ok):
            return False, f"FRONT + 2 ARMS selected — show both {joint_label}."
        if not (l_ok or r_ok):
            return False, f"Step back so {joint_label} are visible."

    if desk_squat_ok:
        vis_list = [i for i in [5, 6, 11, 12] if points[i][0] > 0 and points[i][1] > 0]
        visible_pts = points[vis_list]
    elif pref == "LEFT SIDE" or a_mode == "LEFT ARM":
        vis_list = [i for i in l_idx if points[i][0] > 0 and points[i][1] > 0]
        visible_pts = points[vis_list] if vis_list else points[[5, 9]]
    elif pref == "RIGHT SIDE" or a_mode == "RIGHT ARM":
        vis_list = [i for i in r_idx if points[i][0] > 0 and points[i][1] > 0]
        visible_pts = points[vis_list] if vis_list else points[[6, 10]]
    else:
        raw_indices = (
            (l_idx + r_idx) if (l_ok and r_ok)
            else (l_idx if l_ok else r_idx)
        )
        vis_list = [i for i in raw_indices if points[i][0] > 0 and points[i][1] > 0]
        visible_pts = points[vis_list]

    frame_h, frame_w = result.orig_shape
    xs = visible_pts[:, 0]
    ys = visible_pts[:, 1]
    margin_x = frame_w * 0.02
    margin_y = frame_h * 0.02

    if (
        xs.min() < margin_x
        or xs.max() > (frame_w - margin_x)
        or ys.min() < margin_y
        or ys.max() > (frame_h - margin_y)
    ):
        return False, "Center yourself inside the frame away from the edges."

    body_scale, auto_view = get_body_scale_and_view(points, confs)
    if body_scale < frame_w * cfg["min_span_ratio"]:
        return False, "Move slightly closer so your body fills more of the frame."

    active_label = auto_view if pref == "AUTO" else pref
    mode_tag = f"DESK ({active_label})" if desk_squat_ok else f"{active_label} VIEW"
    return True, f"Framing verified ({mode_tag}) — hold steady!"


def evaluate_form_cue(
    exercise_name,
    points,
    left_angle,
    right_angle,
    pose_state,
    tracking_mode="FRONT",
    active_angle=None,
    confs=None,
    active_side="BOTH",
):
    """Returns (cue_text, hex_color) for real-time coaching during active reps."""
    cfg = EXERCISES.get(exercise_name)
    if not cfg:
        return "Tracking active.", "#9EDBC0"

    form_ok, violation_msg = validate_exercise_form_gate(
        exercise_name,
        points,
        confs,
        pose_state,
        tracking_mode=tracking_mode,
        active_side=active_side,
        active_angle=active_angle,
    )
    if not form_ok and violation_msg:
        return violation_msg, "#E6B566"

    eff_angle = (
        active_angle
        if active_angle is not None
        else (left_angle + right_angle) / 2.0
    )

    if active_side == "BOTH" and "DESK" not in tracking_mode and abs(left_angle - right_angle) > 36:
        if exercise_name == "Squat":
            return "Keep knees tracking evenly — avoid shifting to one side.", "#E6B566"
        return "Keep both arms moving evenly at the same pace.", "#E6B566"

    if exercise_name == "Bicep Curl":
        if pose_state == "up" and eff_angle <= cfg["correct_threshold"]:
            return "Great peak curl! Lower slowly under control.", "#76C893"
        return "Good supinated curl form — keep elbow tucked.", "#9EDBC0"

    if exercise_name == "Hammer Curl":
        if pose_state == "up" and eff_angle <= cfg["correct_threshold"]:
            return "Strong neutral hammer peak! Lower smoothly to full extension.", "#76C893"
        return "Good neutral hammer path — curl thumb upward toward chest.", "#9EDBC0"

    if exercise_name == "Front Raise":
        if eff_angle > 108:
            return "Stop at shoulder height — avoid swinging overhead.", "#E6B566"
        if pose_state == "up" and eff_angle >= cfg["correct_threshold"]:
            return "Shoulder height reached! Lower slowly.", "#76C893"
        return "Good forward raise path — lift smoothly to shoulder level.", "#9EDBC0"

    if exercise_name == "Shoulder Press":
        if pose_state == "up" and eff_angle >= cfg["correct_threshold"]:
            return "Full overhead lockout! Lower smoothly to shoulder level.", "#76C893"
        return "Keep core braced and press straight overhead.", "#9EDBC0"

    if exercise_name == "Lateral Raise":
        if eff_angle > 108:
            return "Stop at shoulder height — avoid raising too high.", "#E6B566"
        if pose_state == "up" and eff_angle >= cfg["correct_threshold"]:
            return "Parallel shoulder height reached! Lower slowly.", "#76C893"
        return "Good lateral sweep — raise arm to shoulder height.", "#9EDBC0"

    if exercise_name == "Squat":
        if pose_state == "up" and eff_angle <= cfg["correct_threshold"]:
            return "Great parallel squat depth! Drive through heels to stand.", "#76C893"
        return "Keep chest proud and sit hips back to parallel.", "#9EDBC0"

    return "Good form — keep moving smoothly.", "#9EDBC0"

def draw_pose_skeleton(frame_bgr, result, exercise_name, skeleton_color=(147, 200, 118), min_conf=0.20):
    """
    Draws resilient anatomical keypoints and bones for all exercises, including
    full-body and desktop-cropped Squat views.
    """
    if result is None or result.keypoints is None or result.keypoints.xy.shape[0] == 0:
        return frame_bgr

    points = result.keypoints.xy[0].cpu().numpy()
    confs = (
        result.keypoints.conf[0].cpu().numpy()
        if (result.keypoints.conf is not None and result.keypoints.conf.shape[0] > 0)
        else None
    )

    def _pt_ok(idx):
        if idx >= len(points) or points[idx][0] <= 0 or points[idx][1] <= 0:
            return False
        if confs is not None and float(confs[idx]) < min_conf:
            return False
        return True

    if exercise_name == "Squat":
        bones = [
            (5, 6), (5, 11), (6, 12), (11, 12),      # Shoulders & torso box (always shown, even in desk mode)
            (11, 13), (13, 15), (12, 14), (14, 16),  # Thighs & shins (drawn whenever visible)
        ]
        joint_ids = [5, 6, 11, 12, 13, 14, 15, 16]
    else:
        bones = [
            (5, 6), (5, 11), (6, 12), (11, 12),      # Torso frame
            (5, 7), (7, 9), (6, 8), (8, 10),         # Left & right arms
        ]
        joint_ids = [5, 6, 7, 8, 9, 10, 11, 12]

    for a, b in bones:
        if _pt_ok(a) and _pt_ok(b):
            pa = (int(points[a][0]), int(points[a][1]))
            pb = (int(points[b][0]), int(points[b][1]))
            cv2.line(frame_bgr, pa, pb, (18, 26, 22), 5, lineType=cv2.LINE_AA)
            cv2.line(frame_bgr, pa, pb, skeleton_color, 3, lineType=cv2.LINE_AA)

    for j in joint_ids:
        if _pt_ok(j):
            center = (int(points[j][0]), int(points[j][1]))
            cv2.circle(frame_bgr, center, 6, (18, 26, 22), -1, lineType=cv2.LINE_AA)
            cv2.circle(frame_bgr, center, 4, (247, 249, 248), -1, lineType=cv2.LINE_AA)

    return frame_bgr