import math
import time
import cv2
import numpy as np

from core.exercises import EXERCISES
from core.mannequin_3d import compute_body_proportions, compute_skeleton_3d, project_point_3d, rotate_point_3d


# BGR color palette matching RaiderTrainer UI
BGR_DARK = (14, 18, 16)
BGR_PANEL = (23, 30, 27)
BGR_BORDER = (52, 66, 60)
BGR_MINT = (192, 219, 158)      # #9EDBC0
BGR_GREEN = (147, 200, 118)     # #76C893
BGR_PRIMARY = (74, 107, 23)     # #176B4A
BGR_ORANGE = (102, 181, 230)    # #E6B566
BGR_WHITE = (248, 249, 247)     # #F7F9F8
BGR_GRAY = (171, 176, 166)      # #A6B0AB


def _get_joint_triplets(exercise_name):
    """Returns (left_triplet, right_triplet) of COCO keypoint indices."""
    if exercise_name in ("Lateral Raise", "Front Raise"):
        # hip -> shoulder -> wrist
        return (11, 5, 9), (12, 6, 10)
    if exercise_name == "Squat":
        # hip -> knee -> ankle
        return (11, 13, 15), (12, 14, 16)
    # shoulder -> elbow -> wrist (Bicep Curl, Hammer Curl, Shoulder Press)
    return (5, 7, 9), (6, 8, 10)


def _compute_rom_progress(exercise_name, left_angle, right_angle):
    """Computes normalized Range-of-Motion progress [0.0, 1.0] and zone status."""
    cfg = EXERCISES.get(exercise_name, {})
    is_flex = cfg.get("angle_direction") == "flexion"
    corr = float(cfg.get("correct_threshold", 60))
    inter = float(cfg.get("intermediate_threshold", 85))
    start_ref = float(cfg.get("reset_angle", 160 if is_flex else 22))

    # Active peak angle across both sides
    active_angle = min(left_angle, right_angle) if is_flex else max(left_angle, right_angle)

    if is_flex:
        span = max(1.0, start_ref - corr)
        rom_pct = (start_ref - active_angle) / span
        in_correct = (left_angle <= corr or right_angle <= corr)
        in_inter = (left_angle <= inter or right_angle <= inter)
        inter_tick = max(0.05, min(0.95, (start_ref - inter) / span))
    else:
        span = max(1.0, corr - start_ref)
        rom_pct = (active_angle - start_ref) / span
        in_correct = (left_angle >= corr or right_angle >= corr)
        in_inter = (left_angle >= inter or right_angle >= inter)
        inter_tick = max(0.05, min(0.95, (inter - start_ref) / span))

    rom_pct = max(0.0, min(1.0, rom_pct))
    return rom_pct, in_correct, in_inter, inter_tick


def _draw_angle_arc_and_badge(frame, p1, vertex, p3, angle_deg, is_target_hit):
    """Draws a translucent angle sector arc and crisp degree badge at vertex."""
    vx, vy = int(vertex[0]), int(vertex[1])
    x1, y1 = float(p1[0]), float(p1[1])
    x3, y3 = float(p3[0]), float(p3[1])

    ang1 = math.degrees(math.atan2(y1 - vy, x1 - vx))
    ang3 = math.degrees(math.atan2(y3 - vy, x3 - vx))

    diff = (ang3 - ang1 + 360.0) % 360.0
    if diff > 180.0:
        start_ang = ang3
        sweep = 360.0 - diff
    else:
        start_ang = ang1
        sweep = diff

    arc_color = BGR_GREEN if is_target_hit else BGR_MINT
    radius = 30

    overlay = frame.copy()
    cv2.ellipse(
        overlay,
        (vx, vy),
        (radius, radius),
        0.0,
        start_ang,
        start_ang + sweep,
        arc_color,
        -1
    )
    cv2.addWeighted(overlay, 0.26, frame, 0.74, 0, frame)

    cv2.ellipse(
        frame,
        (vx, vy),
        (radius, radius),
        0.0,
        start_ang,
        start_ang + sweep,
        arc_color,
        2,
        cv2.LINE_AA
    )

    # Degree readout badge offset cleanly beside vertex
    label = f"{int(round(angle_deg))} deg"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    bx = max(8, min(frame.shape[1] - tw - 18, vx + 16))
    by = max(th + 14, min(frame.shape[0] - 10, vy - 12))

    cv2.rectangle(
        frame,
        (bx - 6, by - th - 6),
        (bx + tw + 6, by + 5),
        BGR_DARK,
        -1
    )
    cv2.rectangle(
        frame,
        (bx - 6, by - th - 6),
        (bx + tw + 6, by + 5),
        arc_color,
        1
    )
    cv2.putText(
        frame,
        label,
        (bx, by),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        arc_color,
        2,
        cv2.LINE_AA
    )


def _draw_rom_gauge(frame, rom_pct, in_correct, in_inter, inter_tick):
    """Draws a vertical Range-of-Motion gauge bar along the right edge of the frame."""
    h, w = frame.shape[:2]
    bar_w = 22
    bar_h = int(h * 0.56)
    x0 = w - bar_w - 22
    y0 = int((h - bar_h) * 0.5)
    y1 = y0 + bar_h

    # Translucent dark housing
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0 - 10, y0 - 28), (x0 + bar_w + 10, y1 + 26), BGR_DARK, -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (x0 - 10, y0 - 28), (x0 + bar_w + 10, y1 + 26), BGR_BORDER, 1)

    cv2.putText(
        frame,
        "ROM",
        (x0 - 4, y0 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        BGR_MINT,
        1,
        cv2.LINE_AA
    )

    # Empty track
    cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y1), BGR_PANEL, -1)

    # Filled ROM level from bottom up
    fill_h = int(bar_h * rom_pct)
    fill_col = BGR_GREEN if in_correct else (BGR_ORANGE if in_inter else BGR_MINT)
    if fill_h > 0:
        cv2.rectangle(frame, (x0, y1 - fill_h), (x0 + bar_w, y1), fill_col, -1)

    # Target zone tick lines (Top = 100% Correct zone, inter_tick = Intermediate zone)
    cv2.line(frame, (x0 - 4, y0 + 2), (x0 + bar_w + 4, y0 + 2), BGR_GREEN, 2)
    inter_y = int(y1 - bar_h * inter_tick)
    cv2.line(frame, (x0 - 3, inter_y), (x0 + bar_w + 3, inter_y), BGR_ORANGE, 1)

    cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y1), BGR_BORDER, 1)

    pct_txt = f"{int(round(rom_pct * 100))}%"
    cv2.putText(
        frame,
        pct_txt,
        (x0 - 6, y1 + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        fill_col,
        1,
        cv2.LINE_AA
    )


def _draw_mini_form_reference(frame, exercise_name, body_profile):
    """Draws a live animated biomechanical form inset in the top-left corner."""
    h, w = frame.shape[:2]
    box_w, box_h = 175, 195
    x0, y0 = 16, 16
    x1, y1 = x0 + box_w, y0 + box_h

    if w < box_w + 80 or h < box_h + 60:
        return

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), BGR_DARK, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x1, y1), BGR_PRIMARY, 2)

    cv2.putText(
        frame,
        "FORM REF (LIVE)",
        (x0 + 10, y0 + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        BGR_MINT,
        1,
        cv2.LINE_AA
    )

    # Smooth 4.5s rep loop synced to wall clock
    t = (time.time() * 0.22) % 1.0
    if t < 0.42:
        rep_alpha = 0.5 - 0.5 * math.cos((t / 0.42) * math.pi)
    elif t < 0.58:
        rep_alpha = 1.0
    else:
        rep_alpha = 0.5 + 0.5 * math.cos(((t - 0.58) / 0.42) * math.pi)

    is_peak = rep_alpha >= 0.90
    props = compute_body_proportions(body_profile)
    joints, live_angle, _, _, _ = compute_skeleton_3d(exercise_name, rep_alpha, props)

    yaw = -45.0 if exercise_name in ("Bicep Curl", "Hammer Curl", "Front Raise", "Squat") else 0.0
    cx = x0 + box_w * 0.50
    floor_y = y0 + box_h - 22
    scale = 74.0

    def to_px(pt3d):
        rot = rotate_point_3d(pt3d, yaw, 10.0)
        sx, sy, _, _ = project_point_3d(rot, cx, floor_y, scale)
        return (int(round(sx)), int(round(sy)))

    p = {k: to_px(v) for k, v in joints.items()}

    # Floor line
    cv2.line(frame, (x0 + 20, floor_y), (x1 - 20, floor_y), BGR_BORDER, 1, cv2.LINE_AA)

    # Torso & lower body
    cv2.line(frame, p["l_hip"], p["l_knee"], BGR_GRAY, 2, cv2.LINE_AA)
    cv2.line(frame, p["l_knee"], p["l_ankle"], BGR_GRAY, 2, cv2.LINE_AA)
    cv2.line(frame, p["r_hip"], p["r_knee"], BGR_GRAY, 2, cv2.LINE_AA)
    cv2.line(frame, p["r_knee"], p["r_ankle"], BGR_GRAY, 2, cv2.LINE_AA)
    cv2.line(frame, p["mid_hip"], p["mid_sh"], BGR_WHITE, 3, cv2.LINE_AA)
    cv2.line(frame, p["l_sh"], p["r_sh"], BGR_WHITE, 3, cv2.LINE_AA)

    # Head
    cv2.circle(frame, p["head"], 9, BGR_WHITE, 2, cv2.LINE_AA)

    # Active limbs
    limb_col = BGR_GREEN if is_peak else BGR_MINT
    if exercise_name == "Squat":
        cv2.line(frame, p["l_hip"], p["l_knee"], limb_col, 3, cv2.LINE_AA)
        cv2.line(frame, p["l_knee"], p["l_ankle"], limb_col, 3, cv2.LINE_AA)
        cv2.line(frame, p["r_hip"], p["r_knee"], limb_col, 3, cv2.LINE_AA)
        cv2.line(frame, p["r_knee"], p["r_ankle"], limb_col, 3, cv2.LINE_AA)
    else:
        cv2.line(frame, p["l_sh"], p["l_el"], limb_col, 3, cv2.LINE_AA)
        cv2.line(frame, p["l_el"], p["l_wr"], limb_col, 3, cv2.LINE_AA)
        cv2.line(frame, p["r_sh"], p["r_el"], limb_col, 3, cv2.LINE_AA)
        cv2.line(frame, p["r_el"], p["r_wr"], limb_col, 3, cv2.LINE_AA)

    cv2.putText(
        frame,
        f"Target: {live_angle} deg",
        (x0 + 10, y1 - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        limb_col,
        1,
        cv2.LINE_AA
    )


def render_biomechanical_hud(
    frame,
    exercise_name,
    points,
    confs,
    left_angle,
    right_angle,
    show_mini_ref=True,
    body_profile=None
):
    """
    Draws custom glowing tracked joints, angle arcs, degree readouts,
    vertical ROM gauge, and optional mini form reference onto the BGR frame.
    """
    annotated = frame.copy()

    if show_mini_ref:
        _draw_mini_form_reference(annotated, exercise_name, body_profile or {})

    if points is None or (left_angle is None and right_angle is None):
        return annotated

    eff_left = left_angle if left_angle is not None else right_angle
    eff_right = right_angle if right_angle is not None else left_angle

    cfg = EXERCISES.get(exercise_name, {})
    is_flex = cfg.get("angle_direction") == "flexion"
    corr = float(cfg.get("correct_threshold", 60))

    left_hit = (eff_left <= corr) if is_flex else (eff_left >= corr)
    right_hit = (eff_right <= corr) if is_flex else (eff_right >= corr)

    left_trip, right_trip = _get_joint_triplets(exercise_name)

    for triplet, angle_val, hit in (
        (left_trip, left_angle, left_hit),
        (right_trip, right_angle, right_hit),
    ):
        if angle_val is None:
            continue
        i1, i2, i3 = triplet
        pts = [points[i1], points[i2], points[i3]]
        if not all(pt[0] > 0 and pt[1] > 0 for pt in pts):
            continue
        if confs is not None and any(confs[idx] < 0.35 for idx in triplet):
            continue

        p1 = (int(pts[0][0]), int(pts[0][1]))
        p2 = (int(pts[1][0]), int(pts[1][1]))
        p3 = (int(pts[2][0]), int(pts[2][1]))

        limb_color = BGR_GREEN if hit else BGR_MINT

        # Outer glow + inner crisp bone vector
        cv2.line(annotated, p1, p2, BGR_PRIMARY, 8, cv2.LINE_AA)
        cv2.line(annotated, p2, p3, BGR_PRIMARY, 8, cv2.LINE_AA)
        cv2.line(annotated, p1, p2, limb_color, 3, cv2.LINE_AA)
        cv2.line(annotated, p2, p3, limb_color, 3, cv2.LINE_AA)

        # Angle sector arc & degree readout at the primary joint (p2)
        _draw_angle_arc_and_badge(annotated, p1, p2, p3, angle_val, hit)

        # Glowing joint nodes on the 3 tracked joints only
        for idx, pt in enumerate((p1, p2, p3)):
            node_r = 9 if idx == 1 else 6
            cv2.circle(annotated, pt, node_r + 4, BGR_PRIMARY, -1, cv2.LINE_AA)
            cv2.circle(annotated, pt, node_r, limb_color, -1, cv2.LINE_AA)
            cv2.circle(annotated, pt, 3, BGR_WHITE, -1, cv2.LINE_AA)

    rom_pct, in_correct, in_inter, inter_tick = _compute_rom_progress(
        exercise_name, eff_left, eff_right
    )
    _draw_rom_gauge(annotated, rom_pct, in_correct, in_inter, inter_tick)

    return annotated