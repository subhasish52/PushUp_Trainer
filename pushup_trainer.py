import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180 else angle


# --- Setup ---
cap = cv2.VideoCapture(0)
frame_width, frame_height = 960, 540

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter('pushup_session_smart.avi', fourcc, 20.0, (frame_width, frame_height))

counter = 0
state = 'get_ready'
feedback = ''
last_rep_time = 0
progress = 0
fade_alpha = 1.0

# Buffers for smoothing
elbow_angles = deque(maxlen=5)
back_angles = deque(maxlen=5)
leg_angles = deque(maxlen=5)
prev_shoulder_y = None
vertical_movement = 0

# Default mode: Intermediate
mode = "INTERMEDIATE"

# Threshold sets per mode
thresholds = {
    "BEGINNER": {"on_ground": 0.25, "back": 125, "leg": 120, "motion": 0.010},
    "INTERMEDIATE": {"on_ground": 0.30, "back": 135, "leg": 130, "motion": 0.012},
    "PRO": {"on_ground": 0.35, "back": 145, "leg": 140, "motion": 0.015}
}

cv2.namedWindow('Smart Push-Up Trainer', cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty('Smart Push-Up Trainer', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

try:
    with mp_pose.Pose(min_detection_confidence=0.5,
                      min_tracking_confidence=0.5,
                      model_complexity=0) as pose:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (frame_width, frame_height))
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            progress = 0
            avg_elbow_angle, avg_back_angle, avg_leg_angle = 0, 0, 0

            try:
                lm = results.pose_landmarks.landmark
                def pt(p): return [lm[p].x, lm[p].y]

                # Landmarks
                l_shoulder, l_elbow, l_wrist = pt(mp_pose.PoseLandmark.LEFT_SHOULDER), pt(mp_pose.PoseLandmark.LEFT_ELBOW), pt(mp_pose.PoseLandmark.LEFT_WRIST)
                r_shoulder, r_elbow, r_wrist = pt(mp_pose.PoseLandmark.RIGHT_SHOULDER), pt(mp_pose.PoseLandmark.RIGHT_ELBOW), pt(mp_pose.PoseLandmark.RIGHT_WRIST)
                l_hip, r_hip = pt(mp_pose.PoseLandmark.LEFT_HIP), pt(mp_pose.PoseLandmark.RIGHT_HIP)
                l_knee, r_knee = pt(mp_pose.PoseLandmark.LEFT_KNEE), pt(mp_pose.PoseLandmark.RIGHT_KNEE)
                l_ankle, r_ankle = pt(mp_pose.PoseLandmark.LEFT_ANKLE), pt(mp_pose.PoseLandmark.RIGHT_ANKLE)

                # Angles
                elbow_angle = (calculate_angle(l_shoulder, l_elbow, l_wrist) + calculate_angle(r_shoulder, r_elbow, r_wrist)) / 2
                back_angle = (calculate_angle(l_shoulder, l_hip, l_ankle) + calculate_angle(r_shoulder, r_hip, r_ankle)) / 2
                leg_angle = (calculate_angle(l_hip, l_knee, l_ankle) + calculate_angle(r_hip, r_knee, r_ankle)) / 2

                elbow_angles.append(elbow_angle)
                back_angles.append(back_angle)
                leg_angles.append(leg_angle)

                avg_elbow_angle, avg_back_angle, avg_leg_angle = np.mean(elbow_angles), np.mean(back_angles), np.mean(leg_angles)

                # Positions
                shoulder_y = (l_shoulder[1] + r_shoulder[1]) / 2
                hip_y = (l_hip[1] + r_hip[1]) / 2
                knee_y = (l_knee[1] + r_knee[1]) / 2

                # Motion tracking
                if prev_shoulder_y is not None:
                    vertical_movement = abs(shoulder_y - prev_shoulder_y)
                prev_shoulder_y = shoulder_y

                # --- Mode thresholds ---
                mode_set = thresholds[mode]
                on_ground = shoulder_y > mode_set["on_ground"]
                body_straight = avg_back_angle > mode_set["back"] and avg_leg_angle > mode_set["leg"]
                significant_motion = vertical_movement > mode_set["motion"]

                # --- NEW: PLANK CHECK BEFORE ANY STATE ---
                plank_ready = on_ground and body_straight

                if not plank_ready:
                    feedback = "GET INTO PLANK POSITION"
                    state = "get_ready"
                    progress = 0
                    fade_alpha = max(0.4, fade_alpha - 0.05)
                else:
                    fade_alpha = 1.0

                    # --- Normal state machine only runs if plank is valid ---
                    if state == 'get_ready':
                        if avg_elbow_angle > 130:
                            state = 'ready'
                            feedback = "READY - START PUSH-UP"
                        else:
                            feedback = "GET INTO PLANK POSITION"

                    elif state == 'ready':
                        if avg_elbow_angle < 105:
                            state = 'down'
                            feedback = "DOWN!"

                    elif state == 'down':
                        if (avg_elbow_angle > 130 and significant_motion and (time.time() - last_rep_time) > 0.7):
                            counter += 1
                            last_rep_time = time.time()
                            state = 'ready'
                            feedback = "REP COUNTED!"
                        else:
                            feedback = "INVALID REP"

                    # Progress bar
                    progress = np.interp(avg_elbow_angle, [95, 150], [100, 0])
                    progress = np.clip(progress, 0, 100)

            except Exception:
                feedback = "NO BODY DETECTED"
                fade_alpha = max(0.4, fade_alpha - 0.05)

            # --- UI ---
            color = (0, 255, 0) if "COUNTED" in feedback else (0, 165, 255) if "INVALID" in feedback else (0, 0, 255)
            cv2.rectangle(image, (0, 0), (340, 73), (50, 50, 50), -1)
            cv2.putText(image, f'REPS: {counter}', (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(image, feedback, (360, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(image, f"MODE: {mode}", (770, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # --- Progress Bar (with fade) ---
            bar_x, bar_y, bar_w, bar_h = 100, frame.shape[0] - 80, 760, 25
            overlay = image.copy()
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + int(progress / 100 * bar_w), bar_y + bar_h), (0, 200, 255), -1)
            image = cv2.addWeighted(overlay, fade_alpha, image, 1 - fade_alpha, 0)
            cv2.putText(image, f"{int(progress)}%", (bar_x + 340, bar_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            if results.pose_landmarks:
                mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                          mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                                          mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2))

            out.write(image)
            cv2.imshow('Smart Push-Up Trainer', image)

            # --- Mode switching ---
            key = cv2.waitKey(5) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('1'):
                mode = "BEGINNER"
            elif key == ord('2'):
                mode = "INTERMEDIATE"
            elif key == ord('3'):
                mode = "PRO"

finally:
    cap.release()
    out.release()
    cv2.destroyAllWindows()
