"""PadelPOP - MediaPipe Pose webcam test.

Opens the default webcam, runs MediaPipe Pose on each frame, draws the full
skeleton overlay, and shows a live readout of the RIGHT WRIST landmark
(landmark index 16) in the top-left corner.

Run from the PROJECT ROOT:
    python scripts/test_pose_webcam.py

Press Q to quit.
"""

import cv2
import mediapipe as mp

# MediaPipe Pose solution + drawing helpers.
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Landmark index 16 == RIGHT WRIST.
RIGHT_WRIST = mp_pose.PoseLandmark.RIGHT_WRIST.value  # == 16

WINDOW_TITLE = "PadelPOP - Pose Test"


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open the default webcam (index 0).")

    pose = mp_pose.Pose(
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read a frame from the webcam.")
                break

            # Mirror the view so it feels like a mirror, then convert to RGB
            # because MediaPipe expects RGB input.
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = pose.process(rgb)

            h, w = frame.shape[:2]

            # Draw the full pose skeleton overlay.
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
                )

                wrist = results.pose_landmarks.landmark[RIGHT_WRIST]
                # Normalized coords -> pixel coords for a readable live readout.
                wx, wy = int(wrist.x * w), int(wrist.y * h)
                readout = f"Right Wrist (16): x={wx}, y={wy}"
            else:
                readout = "Right Wrist (16): not detected"

            # Live readout in the top-left corner.
            cv2.putText(
                frame,
                readout,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(WINDOW_TITLE, frame)

            # Exit cleanly on Q.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Always release the webcam and close windows, even on error.
        cap.release()
        cv2.destroyAllWindows()
        pose.close()


if __name__ == "__main__":
    main()
