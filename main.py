import cv2
import mediapipe as mp
import time
import pyautogui
import numpy as np

pyautogui.FAILSAFE = False

# Screen size
screen_w, screen_h = pyautogui.size()

# ===== MediaPipe Setup =====
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

landmarker = HandLandmarker.create_from_options(options)

# ===== Hand Connections =====
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

# ===== Camera =====
cap = cv2.VideoCapture(0)

prev_x, prev_y = 0, 0

# Gesture states (prevent spam clicking)
left_pressed = False
right_pressed = False

def distance(p1, p2):
    return np.hypot(p2[0] - p1[0], p2[1] - p1[1])

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    timestamp = int(time.time() * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp)

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:

            points = []

            # ===== DRAW HAND =====q
            for lm in hand_landmarks:
                px, py = int(lm.x * w), int(lm.y * h)
                points.append((px, py))
                cv2.circle(frame, (px, py), 5, (0, 255, 0), -1)

            for connection in HAND_CONNECTIONS:
                cv2.line(frame, points[connection[0]], points[connection[1]], (0, 255, 0), 2)

            # ===== CURSOR CONTROL =====
            index_tip = hand_landmarks[8]
            cx, cy = int(index_tip.x * w), int(index_tip.y * h)
            cv2.circle(frame, (cx, cy), 10, (0, 0, 255), -1)

            # Reduce active area
            frame_margin = 0.1
            x_norm = min(max(index_tip.x, frame_margin), 1 - frame_margin)
            y_norm = min(max(index_tip.y, frame_margin), 1 - frame_margin)

            screen_x = int((x_norm - frame_margin) / (1 - 2 * frame_margin) * screen_w)
            screen_y = int((y_norm - frame_margin) / (1 - 2 * frame_margin) * screen_h)

            # Smooth movement
            alpha = 0.2
            curr_x = int(prev_x * (1 - alpha) + screen_x * alpha)
            curr_y = int(prev_y * (1 - alpha) + screen_y * alpha)

            # ===== CLICK GESTURES =====
            thumb = points[4]
            index = points[8]
            pinky = points[20]

            d_index_thumb = distance(thumb, index)
            d_pinky_thumb = distance(thumb, pinky)

            # Dynamic threshold
            pinch_threshold = int(0.05 * w)

            # ===== GESTURE LOGIC =====
            if d_index_thumb < pinch_threshold:
                # LEFT CLICK
                if not left_pressed:
                    pyautogui.click()
                    left_pressed = True
                    print("Left Click")
                right_pressed = False

            elif d_pinky_thumb < pinch_threshold:
                # RIGHT CLICK
                if not right_pressed:
                    pyautogui.rightClick()
                    right_pressed = True
                    print("Right Click")
                left_pressed = False

            else:
                # Reset states
                left_pressed = False
                right_pressed = False

                # Move cursor ONLY when not pinchingpo
                if abs(curr_x - prev_x) > 3 or abs(curr_y - prev_y) > 3:
                    pyautogui.moveTo(curr_x, curr_y)
                    prev_x, prev_y = curr_x, curr_y

    cv2.imshow("Gesture Mouse", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()