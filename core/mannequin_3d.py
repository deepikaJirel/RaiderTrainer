import math


# =========================================================
# 3D VECTOR & PERSPECTIVE PROJECTION MATH
# =========================================================

def rotate_point_3d(pt, yaw_deg, pitch_deg):
    """Rotates a 3D point (x, y, z) around Y (yaw) then X (pitch)."""
    x, y, z = pt
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)

    # Rotate around Y axis (horizontal 360 orbit)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    x1 = x * cos_y + z * sin_y
    z1 = -x * sin_y + z * cos_y

    # Rotate around X axis (vertical camera tilt)
    cos_p, sin_p = math.cos(pitch), math.sin(pitch)
    y2 = y * cos_p - z1 * sin_p
    z2 = y * sin_p + z1 * cos_p

    return (x1, y2, z2)


def project_point_3d(pt, cx, floor_y, scale, cam_dist=4.2):
    """Projects rotated 3D coordinates onto 2D canvas pixels."""
    x, y, z = pt
    denom = max(0.8, cam_dist - z)
    persp = cam_dist / denom
    sx = cx + x * scale * persp
    sy = floor_y - y * scale * persp
    return sx, sy, z, persp


# =========================================================
# ANTHROPOMETRIC BODY PROFILE SCALING
# =========================================================

def compute_body_proportions(profile):
    """
    Converts user gender, height_cm, and weight_kg into realistic
    3D skeletal segment lengths and anatomical limb radii.
    """
    if not isinstance(profile, dict):
        profile = {}

    gender = str(profile.get("gender", "Male")).strip().title()
    if gender not in ("Male", "Female", "Neutral"):
        gender = "Male"

    try:
        height_cm = max(135.0, min(220.0, float(profile.get("height_cm", 175.0))))
    except (TypeError, ValueError):
        height_cm = 175.0

    try:
        weight_kg = max(40.0, min(200.0, float(profile.get("weight_kg", 75.0))))
    except (TypeError, ValueError):
        weight_kg = 75.0

    height_m = height_cm / 100.0
    bmi = weight_kg / (height_m * height_m)

    # Height scaling relative to 175 cm baseline
    h_scale = height_cm / 175.0
    # Mass/thickness factor driven by BMI (clamped smoothly)
    mass_factor = max(0.76, min(1.45, (bmi / 23.5) ** 0.55))

    if gender == "Male":
        shoulder_half_w = 0.215 * h_scale * (0.95 + 0.08 * mass_factor)
        hip_half_w = 0.145 * h_scale * (0.94 + 0.08 * mass_factor)
        chest_depth = 0.125 * mass_factor
        muscle_bias = 1.06
    elif gender == "Female":
        shoulder_half_w = 0.178 * h_scale * (0.95 + 0.06 * mass_factor)
        hip_half_w = 0.168 * h_scale * (0.94 + 0.10 * mass_factor)
        chest_depth = 0.112 * mass_factor
        muscle_bias = 0.94
    else:
        shoulder_half_w = 0.196 * h_scale * (0.95 + 0.07 * mass_factor)
        hip_half_w = 0.156 * h_scale * (0.94 + 0.09 * mass_factor)
        chest_depth = 0.118 * mass_factor
        muscle_bias = 1.00

    # Segment lengths (in normalized world meters, total height ~ 1.75 * h_scale)
    shin_len = 0.43 * h_scale
    thigh_len = 0.44 * h_scale
    torso_len = 0.52 * h_scale
    neck_len = 0.09 * h_scale
    head_r = 0.112 * (0.94 + 0.06 * h_scale)
    upper_arm_len = 0.30 * h_scale
    forearm_len = 0.27 * h_scale

    # Anatomical limb thicknesses
    r_scale = mass_factor * muscle_bias
    radii = {
        "head": head_r,
        "neck": 0.048 * r_scale,
        "chest_w": shoulder_half_w * 0.92,
        "waist_w": hip_half_w * 0.88,
        "chest_d": chest_depth,
        "upper_arm": 0.048 * r_scale,
        "forearm": 0.038 * r_scale,
        "thigh": 0.074 * r_scale,
        "shin": 0.052 * r_scale,
        "foot": 0.036 * r_scale,
    }

    stature_label = (
        "Short" if height_cm < 165
        else ("Tall" if height_cm > 183 else "Medium")
    )
    build_label = (
        "Lean" if bmi < 20.5
        else ("Heavy / Muscular" if bmi > 27.5 else "Athletic")
    )

    return {
        "gender": gender,
        "height_cm": height_cm,
        "weight_kg": weight_kg,
        "bmi": round(bmi, 1),
        "h_scale": h_scale,
        "stature_label": stature_label,
        "build_label": build_label,
        "shoulder_half_w": shoulder_half_w,
        "hip_half_w": hip_half_w,
        "shin_len": shin_len,
        "thigh_len": thigh_len,
        "torso_len": torso_len,
        "neck_len": neck_len,
        "upper_arm_len": upper_arm_len,
        "forearm_len": forearm_len,
        "radii": radii,
    }


# =========================================================
# 3D KINEMATIC POSE SOLVER PER EXERCISE
# =========================================================

def compute_skeleton_3d(exercise, rep_alpha, props):
    """
    Computes 3D joint positions (x: left/right, y: height from floor, z: forward/back)
    for the given exercise and rep progress alpha in [0.0, 1.0].
    """
    sh_w = props["shoulder_half_w"]
    hip_w = props["hip_half_w"]
    shin_l = props["shin_len"]
    thigh_l = props["thigh_len"]
    torso_l = props["torso_len"]
    neck_l = props["neck_len"]
    u_arm_l = props["upper_arm_len"]
    f_arm_l = props["forearm_len"]

    stance_w = hip_w * 1.15 if exercise == "Squat" else hip_w * 0.96
    ankle_y = 0.07 * props["h_scale"]

    l_ankle = (-stance_w, ankle_y, 0.0)
    r_ankle = (stance_w, ankle_y, 0.0)
    l_toe = (-stance_w * 1.08, 0.02, 0.16 * props["h_scale"])
    r_toe = (stance_w * 1.08, 0.02, 0.16 * props["h_scale"])

    dumbbell_axis_override = None

    if exercise == "Squat":
        # Knee flexes forward (+z) and down; hip drops back (-z) and down
        shin_tilt = math.radians(6.0 + rep_alpha * 22.0)  # forward from vertical
        knee_y = ankle_y + math.cos(shin_tilt) * shin_l
        knee_z = math.sin(shin_tilt) * shin_l
        knee_out = stance_w * (1.0 + 0.14 * rep_alpha)

        l_knee = (-knee_out, knee_y, knee_z)
        r_knee = (knee_out, knee_y, knee_z)

        # Thigh angle from vertical: 4 deg standing -> 86 deg parallel squat
        thigh_tilt = math.radians(4.0 + rep_alpha * 82.0)
        hip_y = knee_y + math.cos(thigh_tilt) * thigh_l
        hip_z = knee_z - math.sin(thigh_tilt) * thigh_l

        l_hip = (-hip_w, hip_y, hip_z)
        r_hip = (hip_w, hip_y, hip_z)

        # Torso leans forward slightly (+z) to keep center of mass over midfoot
        torso_tilt = math.radians(4.0 + rep_alpha * 26.0)
        sh_y = hip_y + math.cos(torso_tilt) * torso_l
        sh_z = hip_z + math.sin(torso_tilt) * torso_l

        l_sh = (-sh_w, sh_y, sh_z)
        r_sh = (sh_w, sh_y, sh_z)

        # Goblet dumbbell held securely in front of sternum
        l_el = (-sh_w * 0.78, sh_y - u_arm_l * 0.72, sh_z + 0.14 * props["h_scale"])
        r_el = (sh_w * 0.78, sh_y - u_arm_l * 0.72, sh_z + 0.14 * props["h_scale"])
        l_wr = (-0.07 * props["h_scale"], sh_y - 0.14 * props["h_scale"], sh_z + 0.28 * props["h_scale"])
        r_wr = (0.07 * props["h_scale"], sh_y - 0.14 * props["h_scale"], sh_z + 0.28 * props["h_scale"])

        live_angle = round(174 - rep_alpha * 84)
        focus_joint = r_knee
        dumbbell_mode = "goblet"
    else:
        # Standing upright athletic posture (soft knees, chest open, shoulders back)
        knee_y = ankle_y + shin_l
        hip_y = knee_y + thigh_l
        sh_y = hip_y + torso_l

        l_knee = (-stance_w, knee_y, 0.022 * props["h_scale"])
        r_knee = (stance_w, knee_y, 0.022 * props["h_scale"])
        l_hip = (-hip_w, hip_y, 0.0)
        r_hip = (hip_w, hip_y, 0.0)
        l_sh = (-sh_w, sh_y, -0.008)
        r_sh = (sh_w, sh_y, -0.008)

        if exercise == "Hammer Curl":
            # Exact neutral-grip Hammer Curl biomechanics:
            # 1. Upper arms stay pinned vertically right against the ribs (no swinging or flaring)
            # 2. Forearms hinge strictly in parallel sagittal (Y-Z) planes alongside the thighs/torso
            # 3. Neutral wrist lock: dumbbell axis stays perpendicular to forearm in Y-Z
            #    (front-to-back parallel to thighs at bottom -> vertical thumb-up at mid/top)
            el_z = 0.012 + rep_alpha * 0.016
            l_el = (-sh_w * 1.03, sh_y - u_arm_l, el_z)
            r_el = (sh_w * 1.03, sh_y - u_arm_l, el_z)

            curl_rad = math.radians(8.0 + rep_alpha * 128.0)  # 172 deg rest -> 44 deg peak
            l_wr = (
                l_el[0],
                l_el[1] - math.cos(curl_rad) * f_arm_l,
                l_el[2] + math.sin(curl_rad) * f_arm_l,
            )
            r_wr = (
                r_el[0],
                r_el[1] - math.cos(curl_rad) * f_arm_l,
                r_el[2] + math.sin(curl_rad) * f_arm_l,
            )
            live_angle = round(172 - rep_alpha * 128)
            focus_joint = r_el
            dumbbell_mode = "hammer"
            dumbbell_axis_override = (
                0.0,
                0.125 * math.sin(curl_rad),
                0.125 * math.cos(curl_rad),
            )

        elif exercise == "Bicep Curl":
            # Supinated curl: palms forward, dumbbell bar horizontal along X-axis
            l_el = (-sh_w * 1.05, sh_y - u_arm_l, 0.02)
            r_el = (sh_w * 1.05, sh_y - u_arm_l, 0.02)

            curl_rad = math.radians(8.0 + rep_alpha * 130.0)
            l_wr = (
                l_el[0] * 0.95,
                l_el[1] - math.cos(curl_rad) * f_arm_l,
                l_el[2] + math.sin(curl_rad) * f_arm_l,
            )
            r_wr = (
                r_el[0] * 0.95,
                r_el[1] - math.cos(curl_rad) * f_arm_l,
                r_el[2] + math.sin(curl_rad) * f_arm_l,
            )
            live_angle = round(172 - rep_alpha * 130)
            focus_joint = r_el
            dumbbell_mode = "supinated"

        elif exercise == "Front Raise":
            # Straight-arm forward flexion from thigh (8 deg) to shoulder height (88 deg)
            raise_rad = math.radians(8.0 + rep_alpha * 80.0)
            elbow_bend = math.radians(12.0)

            l_el = (
                -sh_w * 1.02,
                sh_y - math.cos(raise_rad) * u_arm_l,
                math.sin(raise_rad) * u_arm_l,
            )
            r_el = (
                sh_w * 1.02,
                sh_y - math.cos(raise_rad) * u_arm_l,
                math.sin(raise_rad) * u_arm_l,
            )
            fore_rad = raise_rad + elbow_bend
            l_wr = (
                -sh_w * 0.96,
                l_el[1] - math.cos(fore_rad) * f_arm_l,
                l_el[2] + math.sin(fore_rad) * f_arm_l,
            )
            r_wr = (
                sh_w * 0.96,
                r_el[1] - math.cos(fore_rad) * f_arm_l,
                r_el[2] + math.sin(fore_rad) * f_arm_l,
            )
            live_angle = round(8 + rep_alpha * 80)
            focus_joint = r_sh
            dumbbell_mode = "pronated"

        elif exercise == "Lateral Raise":
            # Lateral abduction out to sides (X axis) from 10 deg to 88 deg
            abd_rad = math.radians(10.0 + rep_alpha * 78.0)
            l_el = (
                -sh_w - math.sin(abd_rad) * u_arm_l,
                sh_y - math.cos(abd_rad) * u_arm_l,
                0.03,
            )
            r_el = (
                sh_w + math.sin(abd_rad) * u_arm_l,
                sh_y - math.cos(abd_rad) * u_arm_l,
                0.03,
            )
            fore_abd = abd_rad + math.radians(8.0)
            l_wr = (
                l_el[0] - math.sin(fore_abd) * f_arm_l,
                l_el[1] - math.cos(fore_abd) * f_arm_l,
                0.05,
            )
            r_wr = (
                r_el[0] + math.sin(fore_abd) * f_arm_l,
                r_el[1] - math.cos(fore_abd) * f_arm_l,
                0.05,
            )
            live_angle = round(10 + rep_alpha * 78)
            focus_joint = r_sh
            dumbbell_mode = "hammer"

        else:
            # Shoulder Press: elbows start below/out from shoulders, press overhead
            upper_abd = math.radians(78.0 + rep_alpha * 76.0)  # 78 deg -> 154 deg
            l_el = (
                -sh_w - math.sin(upper_abd) * u_arm_l,
                sh_y - math.cos(upper_abd) * u_arm_l,
                0.04,
            )
            r_el = (
                sh_w + math.sin(upper_abd) * u_arm_l,
                sh_y - math.cos(upper_abd) * u_arm_l,
                0.04,
            )
            # Forearm stays nearly vertical, converging slightly at lockout
            inward_tilt = math.radians(4.0 + rep_alpha * 14.0)
            l_wr = (
                l_el[0] + math.sin(inward_tilt) * f_arm_l,
                l_el[1] + math.cos(inward_tilt) * f_arm_l,
                0.05,
            )
            r_wr = (
                r_el[0] - math.sin(inward_tilt) * f_arm_l,
                r_el[1] + math.cos(inward_tilt) * f_arm_l,
                0.05,
            )
            live_angle = round(84 + rep_alpha * 86)
            focus_joint = r_el
            dumbbell_mode = "supinated"

    mid_sh = ((l_sh[0] + r_sh[0]) / 2.0, (l_sh[1] + r_sh[1]) / 2.0, (l_sh[2] + r_sh[2]) / 2.0)
    mid_hip = ((l_hip[0] + r_hip[0]) / 2.0, (l_hip[1] + r_hip[1]) / 2.0, (l_hip[2] + r_hip[2]) / 2.0)

    # Neck and head follow torso inclination
    torso_dx = mid_sh[0] - mid_hip[0]
    torso_dy = mid_sh[1] - mid_hip[1]
    torso_dz = mid_sh[2] - mid_hip[2]
    t_mag = max(0.01, math.sqrt(torso_dx ** 2 + torso_dy ** 2 + torso_dz ** 2))
    ux, uy, uz = torso_dx / t_mag, torso_dy / t_mag, torso_dz / t_mag

    neck_top = (
        mid_sh[0] + ux * neck_l,
        mid_sh[1] + uy * neck_l,
        mid_sh[2] + uz * neck_l,
    )
    head_center = (
        neck_top[0] + ux * (props["radii"]["head"] * 0.85),
        neck_top[1] + uy * (props["radii"]["head"] * 0.85),
        neck_top[2] + uz * (props["radii"]["head"] * 0.85),
    )

    joints = {
        "l_ankle": l_ankle, "r_ankle": r_ankle,
        "l_toe": l_toe, "r_toe": r_toe,
        "l_knee": l_knee, "r_knee": r_knee,
        "l_hip": l_hip, "r_hip": r_hip,
        "l_sh": l_sh, "r_sh": r_sh,
        "l_el": l_el, "r_el": r_el,
        "l_wr": l_wr, "r_wr": r_wr,
        "mid_sh": mid_sh, "mid_hip": mid_hip,
        "neck_top": neck_top, "head": head_center,
    }

    return joints, live_angle, focus_joint, dumbbell_mode, dumbbell_axis_override


# =========================================================
# 3D DEPTH-SORTED ANATOMICAL CANVAS RENDERER
# =========================================================

def render_mannequin_3d(
    canvas,
    exercise,
    rep_alpha,
    yaw_deg,
    pitch_deg,
    body_profile,
    is_peak=False
):
    """Renders a 3D depth-sorted anatomical human figure onto a CTkCanvas."""
    canvas.delete("all")
    w = max(340, canvas.winfo_width())
    h = max(300, canvas.winfo_height())

    props = compute_body_proportions(body_profile)
    radii = props["radii"]
    joints, live_angle, focus_joint, db_mode, db_axis_override = compute_skeleton_3d(
        exercise, rep_alpha, props
    )

    cx = w * 0.50
    floor_y = h * 0.84
    scale = min(w, h) * 0.42

    def proj(pt3d):
        rot = rotate_point_3d(pt3d, yaw_deg, pitch_deg)
        return project_point_3d(rot, cx, floor_y, scale)

    # 1. Draw 3D perspective floor grid & compass ring
    grid_r = 0.68
    ring_pts = []
    for deg in range(0, 360, 15):
        rad = math.radians(deg)
        px, py, _, _ = proj((math.cos(rad) * grid_r, 0.0, math.sin(rad) * grid_r))
        ring_pts.extend([px, py])
    canvas.create_polygon(ring_pts, outline="#26352E", fill="#0B110E", width=2)

    # Forward direction indicator arrow on floor ("FRONT")
    f0 = proj((0.0, 0.0, 0.42))
    f1 = proj((0.0, 0.0, 0.66))
    canvas.create_line(f0[0], f0[1], f1[0], f1[1], fill="#176B4A", width=3, arrow="last")
    canvas.create_text(
        f1[0], f1[1] + 10, text="FRONT", fill="#5E756B", font=("Arial", 8, "bold")
    )

    # Project all joints
    p = {name: proj(pos) for name, pos in joints.items()}

    # Build depth-sorted draw primitives: (avg_z, draw_callable)
    draw_list = []

    def add_limb(j_a, j_b, r_px_base, fill_col, outline_col="#0E1512"):
        ax, ay, az, ap = p[j_a]
        bx, by, bz, bp = p[j_b]
        avg_z = (az + bz) * 0.5
        avg_p = (ap + bp) * 0.5
        width_px = max(4, int(r_px_base * 2.0 * scale * avg_p))

        def _draw():
            # Outer silhouette shadow for 3D depth separation
            canvas.create_line(
                ax, ay, bx, by,
                fill=outline_col,
                width=width_px + 4,
                capstyle="round"
            )
            # Inner anatomical limb body
            canvas.create_line(
                ax, ay, bx, by,
                fill=fill_col,
                width=width_px,
                capstyle="round"
            )
            # Subtle specular highlight stripe
            canvas.create_line(
                ax - 1.5, ay - 1.5, bx - 1.5, by - 1.5,
                fill="#B8EBD4" if fill_col == "#76C893" else "#D5E2DC",
                width=max(1, width_px // 4),
                capstyle="round"
            )

        draw_list.append((avg_z, _draw))

    def add_joint_sphere(j_name, r_m, fill_col):
        jx, jy, jz, jp = p[j_name]
        r_px = max(3, r_m * scale * jp)

        def _draw():
            canvas.create_oval(
                jx - r_px, jy - r_px, jx + r_px, jy + r_px,
                fill=fill_col, outline="#0B0F0E", width=2
            )

        draw_list.append((jz + 0.01, _draw))

    # Torso 3D Quad (pelvis to shoulders)
    torso_z = (p["l_sh"][2] + p["r_sh"][2] + p["l_hip"][2] + p["r_hip"][2]) * 0.25

    def _draw_torso():
        pts = [
            p["l_sh"][0], p["l_sh"][1],
            p["r_sh"][0], p["r_sh"][1],
            p["r_hip"][0], p["r_hip"][1],
            p["l_hip"][0], p["l_hip"][1],
        ]
        canvas.create_polygon(
            pts,
            fill="#1D2A24",
            outline="#76C893" if is_peak else "#8FA89D",
            width=3,
            smooth=False
        )
        # Centerline sternum & spine reference
        canvas.create_line(
            p["mid_sh"][0], p["mid_sh"][1],
            p["mid_hip"][0], p["mid_hip"][1],
            fill="#354B41",
            width=2,
            dash=(4, 3)
        )

    draw_list.append((torso_z, _draw_torso))

    # Neck & 3D Head
    add_limb("mid_sh", "neck_top", radii["neck"], "#B8C7C0")
    hx, hy, hz, hp = p["head"]
    hr = max(10, radii["head"] * scale * hp)

    def _draw_head():
        canvas.create_oval(
            hx - hr, hy - hr, hx + hr, hy + hr,
            fill="#23322B", outline="#E5EFEA", width=3
        )
        # Visor / nose direction indicator so user always sees facing direction
        nose_3d = (
            joints["head"][0],
            joints["head"][1] - 0.01,
            joints["head"][2] + radii["head"] * 0.95,
        )
        nx, ny, nz, _ = proj(nose_3d)
        if nz >= hz - 0.02:
            canvas.create_oval(
                nx - 3, ny - 3, nx + 3, ny + 3,
                fill="#9EDBC0", outline=""
            )

    draw_list.append((hz + 0.02, _draw_head))

    # Active primary limb highlight color
    leg_col = "#76C893" if (exercise == "Squat" and is_peak) else ("#9EDBC0" if exercise == "Squat" else "#7E8E87")
    arm_col = "#76C893" if (exercise != "Squat" and is_peak) else ("#9EDBC0" if exercise != "Squat" else "#7E8E87")

    # Lower body limbs
    add_limb("l_hip", "l_knee", radii["thigh"], leg_col)
    add_limb("r_hip", "r_knee", radii["thigh"], leg_col)
    add_limb("l_knee", "l_ankle", radii["shin"], leg_col)
    add_limb("r_knee", "r_ankle", radii["shin"], leg_col)
    add_limb("l_ankle", "l_toe", radii["foot"], "#5C6B64")
    add_limb("r_ankle", "r_toe", radii["foot"], "#5C6B64")

    # Upper body limbs
    add_limb("l_sh", "l_el", radii["upper_arm"], arm_col)
    add_limb("r_sh", "r_el", radii["upper_arm"], arm_col)
    add_limb("l_el", "l_wr", radii["forearm"], arm_col)
    add_limb("r_el", "r_wr", radii["forearm"], arm_col)

    # Joint articulation spheres
    for jn in ("l_sh", "r_sh", "l_el", "r_el", "l_hip", "r_hip", "l_knee", "r_knee"):
        add_joint_sphere(jn, 0.036, "#76C893" if is_peak else "#F7F9F8")

    # 3D Dumbbells attached to wrists (steel shaft + depth-sorted weighted hex heads)
    def add_dumbbell_3d(wrist_key, axis_vec):
        wx, wy, wz = joints[wrist_key]
        dx, dy, dz = axis_vec
        p1 = proj((wx - dx, wy - dy, wz - dz))
        p2 = proj((wx + dx, wy + dy, wz + dz))
        avg_z = (p1[2] + p2[2]) * 0.5 + 0.03

        def _draw_db():
            # Steel grip handle bar
            canvas.create_line(
                p1[0], p1[1], p2[0], p2[1],
                fill="#2B3B34", width=8, capstyle="round"
            )
            canvas.create_line(
                p1[0], p1[1], p2[0], p2[1],
                fill="#C8D6CF", width=4, capstyle="round"
            )
            # Depth-sort the two weighted dumbbell heads so the nearer head draws on top
            heads = sorted((p1, p2), key=lambda pt: pt[2])
            for hx_px, hy_px, _, hp_persp in heads:
                plate_r = max(6.0, 0.044 * scale * hp_persp)
                canvas.create_oval(
                    hx_px - plate_r,
                    hy_px - plate_r,
                    hx_px + plate_r,
                    hy_px + plate_r,
                    fill="#1D7A56" if not is_peak else "#76C893",
                    outline="#E5EFEA",
                    width=2,
                )

        draw_list.append((avg_z, _draw_db))

    if db_mode == "goblet":
        mid_wr = (
            (joints["l_wr"][0] + joints["r_wr"][0]) * 0.5,
            (joints["l_wr"][1] + joints["r_wr"][1]) * 0.5,
            (joints["l_wr"][2] + joints["r_wr"][2]) * 0.5,
        )
        p1 = proj((mid_wr[0], mid_wr[1] - 0.12, mid_wr[2]))
        p2 = proj((mid_wr[0], mid_wr[1] + 0.12, mid_wr[2]))

        def _draw_goblet():
            canvas.create_line(
                p1[0], p1[1], p2[0], p2[1],
                fill="#C8D6CF", width=6, capstyle="round"
            )
            for hx_px, hy_px, _, hp_persp in sorted((p1, p2), key=lambda pt: pt[2]):
                plate_r = max(7.0, 0.052 * scale * hp_persp)
                canvas.create_oval(
                    hx_px - plate_r,
                    hy_px - plate_r,
                    hx_px + plate_r,
                    hy_px + plate_r,
                    fill="#76C893",
                    outline="#E5EFEA",
                    width=2,
                )

        draw_list.append(((p1[2] + p2[2]) * 0.5 + 0.03, _draw_goblet))
    elif db_mode == "hammer":
        axis = db_axis_override if db_axis_override is not None else (0.0, 0.0, 0.12)
        add_dumbbell_3d("l_wr", axis)
        add_dumbbell_3d("r_wr", axis)
    else:
        add_dumbbell_3d("l_wr", (0.12, 0.0, 0.0))
        add_dumbbell_3d("r_wr", (0.12, 0.0, 0.0))

    # Painter's algorithm: sort back-to-front by Z depth
    draw_list.sort(key=lambda item: item[0])
    for _, fn in draw_list:
        fn()

    # Live Joint Angle HUD Badge near the active joint
    fx, fy, _, _ = proj(focus_joint)
    canvas.create_oval(fx - 12, fy - 12, fx + 12, fy + 12, outline="#76C893" if is_peak else "#9EDBC0", width=2)
    canvas.create_text(
        fx + 32,
        fy - 14,
        text=f"{live_angle}°",
        fill="#76C893" if is_peak else "#F7F9F8",
        font=("Arial", 13, "bold")
    )

    # Top-left anthropometric & camera telemetry overlay
    h_in_total = round(props["height_cm"] / 2.54)
    ft, inch = divmod(h_in_total, 12)
    w_lb = round(props["weight_kg"] * 2.20462)
    profile_summary = (
        f"{props['gender']} • {ft}'{inch}\" ({int(props['height_cm'])} cm) • "
        f"{w_lb} lb ({int(props['weight_kg'])} kg) • {props['stature_label']} / {props['build_label']}"
    )
    canvas.create_text(
        16,
        16,
        anchor="w",
        text=profile_summary,
        fill="#9EDBC0",
        font=("Arial", 10, "bold")
    )
    canvas.create_text(
        16,
        34,
        anchor="w",
        text=f"360° Camera Yaw: {int(yaw_deg)}°  •  Tilt: {int(pitch_deg)}°  (Drag canvas to rotate)",
        fill="#A6B0AB",
        font=("Arial", 9)
    )