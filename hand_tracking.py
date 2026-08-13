import cv2
import mediapipe as mp
import numpy as np
import math
import time
import random
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# SETTINGS
# ============================================================

WIDTH = 1280
HEIGHT = 720

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = str(BASE_DIR / "hand_landmarker (2).task")

SMOOTHING = 0.22


# ============================================================
# MEDIAPIPE
# ============================================================

BaseOptions = python.BaseOptions

options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)

landmarker = vision.HandLandmarker.create_from_options(options)


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

if not cap.isOpened():
    print("Camera could not be opened.")
    exit()


# ============================================================
# STATE
# ============================================================

left_smooth = None
right_smooth = None

previous_center = None

shape_rotation = 0.0
timestamp = 0


# ============================================================
# PARTICLES
# ============================================================

particles = []

for _ in range(180):

    particles.append({
        "x": random.uniform(0, WIDTH),
        "y": random.uniform(0, HEIGHT),
        "speed": random.uniform(0.2, 1.2),
        "size": random.choice([1, 1, 2])
    })


# ============================================================
# BASIC FUNCTIONS
# ============================================================

def smooth_point(old, new):

    if old is None:
        return new.copy()

    return old * (1 - SMOOTHING) + new * SMOOTHING


def distance(a, b):

    return math.hypot(
        a[0] - b[0],
        a[1] - b[1]
    )


def midpoint(a, b):

    return np.array([
        (a[0] + b[0]) / 2,
        (a[1] + b[1]) / 2
    ])


def rotate_point(point, center, angle):

    x = point[0] - center[0]
    y = point[1] - center[1]

    c = math.cos(angle)
    s = math.sin(angle)

    return np.array([
        center[0] + x * c - y * s,
        center[1] + x * s + y * c
    ])


# ============================================================
# GLOW
# ============================================================

def glow_line(layer, p1, p2, thickness=1):

    p1 = tuple(map(int, p1))
    p2 = tuple(map(int, p2))

    cv2.line(
        layer,
        p1,
        p2,
        (0, 255, 70),
        thickness * 7,
        cv2.LINE_AA
    )

    cv2.line(
        layer,
        p1,
        p2,
        (0, 255, 120),
        thickness * 3,
        cv2.LINE_AA
    )

    cv2.line(
        layer,
        p1,
        p2,
        (170, 255, 210),
        thickness,
        cv2.LINE_AA
    )


def glow_point(layer, point, radius=2):

    point = tuple(map(int, point))

    cv2.circle(
        layer,
        point,
        max(radius * 5, 5),
        (0, 200, 70),
        -1,
        cv2.LINE_AA
    )

    cv2.circle(
        layer,
        point,
        radius,
        (190, 255, 220),
        -1,
        cv2.LINE_AA
    )


# ============================================================
# GET PALM CENTER
# ============================================================

def get_palm(hand):

    return (
        hand[0]
        + hand[5]
        + hand[9]
        + hand[13]
        + hand[17]
    ) / 5


# ============================================================
# GEOMETRY 1 - TRIANGLE
# ============================================================

def create_triangle(
    left,
    right,
    fingers,
    center,
    size
):

    # Use thumb/index positions as control points

    top = midpoint(
        fingers[0][8],
        fingers[1][8]
    )

    top[1] -= size * 0.9

    p1 = np.array([
        center[0] - size,
        center[1] + size * 0.55
    ])

    p2 = np.array([
        center[0] + size,
        center[1] + size * 0.55
    ])

    p3 = top

    return [p1, p2, p3]


# ============================================================
# GEOMETRY 2 - SQUARE
# ============================================================

def create_square(
    center,
    size,
    angle
):

    points = [

        np.array([
            center[0] - size,
            center[1] - size
        ]),

        np.array([
            center[0] + size,
            center[1] - size
        ]),

        np.array([
            center[0] + size,
            center[1] + size
        ]),

        np.array([
            center[0] - size,
            center[1] + size
        ])
    ]

    return [
        rotate_point(
            p,
            center,
            angle
        )
        for p in points
    ]


# ============================================================
# GEOMETRY 3 - HEXAGON
# ============================================================

def create_polygon(
    center,
    size,
    sides,
    angle
):

    points = []

    for i in range(sides):

        a = (
            2 * math.pi * i / sides
            + angle
        )

        points.append(
            np.array([
                center[0] + math.cos(a) * size,
                center[1] + math.sin(a) * size * 0.65
            ])
        )

    return points


# ============================================================
# GEOMETRY 4 - PYRAMID
# ============================================================

def create_pyramid(
    center,
    size,
    angle
):

    base = create_square(
        center,
        size,
        angle
    )

    top = np.array([
        center[0],
        center[1] - size * 1.5
    ])

    return base, top


# ============================================================
# GEOMETRY 5 - ORBIT
# ============================================================

def create_orbits(
    center,
    radius,
    rotation
):

    rings = []

    for ring in range(3):

        points = []

        r = radius * (
            0.7 + ring * 0.28
        )

        for i in range(80):

            angle = (
                2 * math.pi * i / 80
                + rotation
                + ring * 0.5
            )

            x = (
                center[0]
                + math.cos(angle) * r
            )

            y = (
                center[1]
                + math.sin(angle)
                * r
                * (0.25 + ring * 0.12)
            )

            points.append(
                np.array([x, y])
            )

        rings.append(points)

    return rings


# ============================================================
# DETERMINE SHAPE FROM HAND POSITION
# ============================================================

def determine_shape(
    left,
    right,
    distance_between,
    fingers
):

    dx = right[0] - left[0]
    dy = right[1] - left[1]

    angle = abs(
        math.degrees(
            math.atan2(dy, dx)
        )
    )

    # --------------------------------------------------------
    # Vertical hands -> PYRAMID
    # --------------------------------------------------------

    if angle > 60:

        return "PYRAMID"

    # --------------------------------------------------------
    # Very close -> TRIANGLE
    # --------------------------------------------------------

    if distance_between < 180:

        return "TRIANGLE"

    # --------------------------------------------------------
    # Medium -> SQUARE
    # --------------------------------------------------------

    if distance_between < 380:

        return "SQUARE"

    # --------------------------------------------------------
    # Large -> ORBIT
    # --------------------------------------------------------

    return "ORBIT"


# ============================================================
# DRAW POLYGON
# ============================================================

def draw_polygon(
    glow,
    geometry,
    points
):

    for i in range(len(points)):

        p1 = points[i]

        p2 = points[
            (i + 1) % len(points)
        ]

        glow_line(
            glow,
            p1,
            p2,
            1
        )

        cv2.line(
            geometry,
            tuple(map(int, p1)),
            tuple(map(int, p2)),
            (70, 255, 140),
            1,
            cv2.LINE_AA
        )


# ============================================================
# DRAW PARTICLES
# ============================================================

def draw_particles(
    layer,
    center,
    influence
):

    for p in particles:

        p["y"] -= p["speed"]

        if p["y"] < 0:

            p["y"] = HEIGHT

            p["x"] = random.randint(
                0,
                WIDTH
            )

        dx = center[0] - p["x"]
        dy = center[1] - p["y"]

        d = math.hypot(dx, dy)

        if d < influence:

            p["x"] += dx * 0.003
            p["y"] += dy * 0.003

        cv2.circle(
            layer,
            (
                int(p["x"]),
                int(p["y"])
            ),
            p["size"],
            (0, 180, 80),
            -1,
            cv2.LINE_AA
        )


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(
        frame,
        1
    )

    frame = cv2.resize(
        frame,
        (WIDTH, HEIGHT)
    )

    # --------------------------------------------------------
    # MediaPipe image
    # --------------------------------------------------------

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp += 33

    result = landmarker.detect_for_video(
        mp_image,
        timestamp
    )

    # --------------------------------------------------------
    # Rendering layers
    # --------------------------------------------------------

    glow = np.zeros_like(frame)

    geometry = np.zeros_like(frame)

    particle_layer = np.zeros_like(frame)

    detected = []

    # ========================================================
    # EXTRACT HANDS
    # ========================================================

    if result.hand_landmarks:

        for hand_landmarks in result.hand_landmarks:

            hand = []

            for lm in hand_landmarks:

                hand.append(
                    np.array([
                        lm.x * WIDTH,
                        lm.y * HEIGHT
                    ])
                )

            detected.append(hand)

    # ========================================================
    # TWO HAND MODE
    # ========================================================

    if len(detected) >= 2:

        hand1 = detected[0]
        hand2 = detected[1]

        palm1 = get_palm(hand1)
        palm2 = get_palm(hand2)

        left_smooth = smooth_point(
            left_smooth,
            palm1
        )

        right_smooth = smooth_point(
            right_smooth,
            palm2
        )

        left = left_smooth
        right = right_smooth

        # ----------------------------------------------------
        # Distance
        # ----------------------------------------------------

        hand_distance = distance(
            left,
            right
        )

        # ----------------------------------------------------
        # Center
        # ----------------------------------------------------

        center = midpoint(
            left,
            right
        )

        # ----------------------------------------------------
        # Angle
        # ----------------------------------------------------

        target_angle = math.atan2(
            right[1] - left[1],
            right[0] - left[0]
        )

        shape_rotation += (
            target_angle
            - shape_rotation
        ) * 0.08

        # ----------------------------------------------------
        # Fingers
        # ----------------------------------------------------

        fingers = [
            hand1,
            hand2
        ]

        # ----------------------------------------------------
        # Shape
        # ----------------------------------------------------

        shape = determine_shape(
            left,
            right,
            hand_distance,
            fingers
        )

        # ----------------------------------------------------
        # Size
        # ----------------------------------------------------

        size = np.clip(
            hand_distance * 0.45,
            50,
            260
        )

        # ====================================================
        # TRIANGLE
        # ====================================================

        if shape == "TRIANGLE":

            points = create_triangle(
                left,
                right,
                fingers,
                center,
                size
            )

            draw_polygon(
                glow,
                geometry,
                points
            )

            # Extra inner triangles

            for layer in range(1, 5):

                factor = (
                    1 - layer * 0.16
                )

                inner = [
                    center
                    + (p - center) * factor
                    for p in points
                ]

                draw_polygon(
                    glow,
                    geometry,
                    inner
                )

        # ====================================================
        # SQUARE
        # ====================================================

        elif shape == "SQUARE":

            points = create_square(
                center,
                size * 0.7,
                shape_rotation
            )

            draw_polygon(
                glow,
                geometry,
                points
            )

            # Diagonals

            for i in range(4):

                glow_line(
                    glow,
                    points[i],
                    points[
                        (i + 2) % 4
                    ],
                    1
                )

        # ====================================================
        # PYRAMID
        # ====================================================

        elif shape == "PYRAMID":

            base, top = create_pyramid(
                center,
                size * 0.65,
                shape_rotation
            )

            draw_polygon(
                glow,
                geometry,
                base
            )

            for point in base:

                glow_line(
                    glow,
                    point,
                    top,
                    1
                )

        # ====================================================
        # ORBIT
        # ====================================================

        elif shape == "ORBIT":

            rings = create_orbits(
                center,
                size,
                time.time()
            )

            for ring in rings:

                for i in range(
                    len(ring) - 1
                ):

                    glow_line(
                        glow,
                        ring[i],
                        ring[i + 1],
                        1
                    )

        # ====================================================
        # CONNECTIONS FROM HANDS
        # ====================================================

        important_points = [
            0,
            4,
            8,
            12,
            16,
            20
        ]

        for index in important_points:

            p1 = hand1[index]
            p2 = hand2[index]

            glow_line(
                glow,
                p1,
                p2,
                1
            )

        # ====================================================
        # FINGER → GEOMETRY
        # ====================================================

        for hand in [
            hand1,
            hand2
        ]:

            for index in [
                4,
                8,
                12,
                16,
                20
            ]:

                finger = hand[index]

                glow_point(
                    glow,
                    finger,
                    2
                )

                # Connect finger to center

                glow_line(
                    glow,
                    finger,
                    center,
                    1
                )

        # ====================================================
        # CENTRAL CORE
        # ====================================================

        core = int(
            np.clip(
                hand_distance * 0.055,
                7,
                28
            )
        )

        glow_point(
            glow,
            center,
            core
        )

        # ====================================================
        # PARTICLES
        # ====================================================

        draw_particles(
            particle_layer,
            center,
            hand_distance * 1.4
        )

    else:

        left_smooth = None
        right_smooth = None

    # ========================================================
    # COMBINE
    # ========================================================

    blur1 = cv2.GaussianBlur(
        glow,
        (0, 0),
        20
    )

    blur2 = cv2.GaussianBlur(
        glow,
        (0, 0),
        7
    )

    output = cv2.addWeighted(
        frame,
        1.0,
        blur1,
        0.30,
        0
    )

    output = cv2.addWeighted(
        output,
        1.0,
        blur2,
        0.45,
        0
    )

    output = cv2.addWeighted(
        output,
        1.0,
        geometry,
        0.90,
        0
    )

    output = cv2.addWeighted(
        output,
        1.0,
        particle_layer,
        0.65,
        0
    )

    # ========================================================
    # GLITCH
    # ========================================================

    if len(detected) == 2:

        if random.random() < 0.035:

            shift = random.randint(
                -10,
                10
            )

            glitch = np.roll(
                output,
                shift,
                axis=1
            )

            y = random.randint(
                0,
                HEIGHT - 20
            )

            output[
                y:y + 10
            ] = glitch[
                y:y + 10
            ]

    # ========================================================
    # HUD
    # ========================================================

    cv2.putText(
        output,
        "HAND GEOMETRY ENGINE",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (120, 255, 170),
        2,
        cv2.LINE_AA
    )

    if len(detected) == 2:

        cv2.putText(
            output,
            f"SHAPE: {shape}",
            (30, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (150, 255, 190),
            1,
            cv2.LINE_AA
        )

    else:

        cv2.putText(
            output,
            "SHOW BOTH HANDS",
            (30, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (150, 255, 190),
            1,
            cv2.LINE_AA
        )

    cv2.putText(
        output,
        "MOVE YOUR HANDS TO SCULPT THE GEOMETRY",
        (30, HEIGHT - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (100, 220, 150),
        1,
        cv2.LINE_AA
    )

    # ========================================================
    # DISPLAY
    # ========================================================

    cv2.imshow(
        "Hand Imagination Geometry",
        output
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == ord("r"):

        left_smooth = None
        right_smooth = None
        shape_rotation = 0.0


# ============================================================
# CLEANUP
# ============================================================

cap.release()
landmarker.close()
cv2.destroyAllWindows()

print("Hand geometry system stopped.")