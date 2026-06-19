import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# Use public mediapipe API (avoids ModuleNotFoundError on mediapipe.python.*)
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Screen size
screen_width, screen_height = pyautogui.size()

# Hand detector
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Camera
cap = cv2.VideoCapture(0)

# Disable pyautogui's built-in pause/failsafe delay for smoother movement
pyautogui.FAILSAFE = False

while True:

    success, frame = cap.read()

    if not success:
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Detect hand
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:

        for hand_landmarks in result.multi_hand_landmarks:

            # Palm center point
            palm = hand_landmarks.landmark[9]

            h, w, _ = frame.shape

            x = int(palm.x * w)
            y = int(palm.y * h)

            # Convert camera coordinate to screen
            screen_x = np.interp(
                x,
                [0, w],
                [0, screen_width]
            )

            screen_y = np.interp(
                y,
                [0, h],
                [0, screen_height]
            )

            # Move cursor
            pyautogui.moveTo(
                screen_x,
                screen_y
            )

            # Draw point
            cv2.circle(
                frame,
                (x, y),
                10,
                (0, 255, 0),
                -1
            )

            # Draw hand
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    cv2.imshow(
        "Palm Cursor AI Agent",
        frame
    )

    # ESC close
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()