"""PadelPOP - Live ball detection + MediaPipe Pose on the webcam.

Runs the trained YOLOv8 TFLite ball detector (exports/ball_detector_v1.tflite)
together with MediaPipe Pose on the same live webcam feed. Draws the pose
skeleton, green bounding boxes around detected balls, and a live stats panel
(FPS, ball count, top confidence) in the top-left corner.

Run from the PROJECT ROOT:
    .\\venv\\Scripts\\python.exe scripts/test_ball_webcam.py

Press Q to quit.

NOTE: This project's MediaPipe (0.10.35 on Python 3.13) no longer ships the
legacy mp.solutions API, so pose detection here uses the newer Tasks API
(PoseLandmarker). The skeleton is drawn manually from the standard 33-landmark
connection list. The existing test_pose_webcam.py (which uses mp.solutions) is
left untouched and is not compatible with this Python version.
"""

import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# --- Tunable detection threshold ------------------------------------------
# Only ball detections with confidence above this value are drawn/counted.
CONFIDENCE_THRESHOLD = 0.5

# --- File paths ------------------------------------------------------------
BALL_MODEL_PATH = "exports/ball_detector_v1.tflite"
POSE_MODEL_PATH = "models/pose_landmarker_lite.task"
WINDOW_TITLE = "PadelPOP — Ball + Pose Test"

# --- Standard MediaPipe Pose skeleton connections --------------------------
# Index pairs of the 33 pose landmarks that should be joined by a line.
# (mp.solutions.pose.POSE_CONNECTIONS is unavailable in this MediaPipe build,
# so the canonical connection list is defined here.)
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]


def load_ball_interpreter():
    """Load the TFLite ball detector, preferring tflite-runtime, falling back
    to the full tensorflow install (tflite-runtime has no Windows wheels)."""
    try:
        import tflite_runtime.interpreter as tflite
        interpreter = tflite.Interpreter(model_path=BALL_MODEL_PATH)
    except ImportError:
        import tensorflow as tf
        interpreter = tf.lite.Interpreter(model_path=BALL_MODEL_PATH)

    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    return interpreter, input_details, output_details


def detect_balls(interpreter, input_details, output_details, frame):
    """Run the ball detector on a BGR frame and return a list of
    (x1, y1, x2, y2, confidence) detections in pixel coordinates."""
    h, w = frame.shape[:2]
    in_h, in_w = input_details[0]["shape"][1], input_details[0]["shape"][2]

    # Preprocess: BGR->RGB, resize to the model's input size, scale to [0,1],
    # float32, and add a batch dimension -> shape [1, in_h, in_w, 3].
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (in_w, in_h))
    tensor = (resized.astype(np.float32) / 255.0)[np.newaxis, ...]

    # Run inference.
    interpreter.set_tensor(input_details[0]["index"], tensor)
    interpreter.invoke()

    # YOLOv8 single-class TFLite output is [1, 5, 8400] = (cx,cy,w,h,conf) per
    # anchor. Transpose to [8400, 5] so each row is one candidate box.
    output = interpreter.get_tensor(output_details[0]["index"])[0]
    if output.shape[0] < output.shape[1]:
        output = output.T  # -> [num_boxes, 5]

    # Split into box geometry (normalized 0-1, relative to full frame) and
    # confidence scores, then keep only candidates above the threshold.
    boxes_xywh = output[:, :4]
    scores = output[:, 4]
    keep = scores > CONFIDENCE_THRESHOLD
    boxes_xywh, scores = boxes_xywh[keep], scores[keep]

    if len(scores) == 0:
        return []

    # Convert normalized center-form boxes (cx,cy,bw,bh) to pixel corner boxes.
    cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
    x1 = (cx - bw / 2) * w
    y1 = (cy - bh / 2) * h
    x2 = (cx + bw / 2) * w
    y2 = (cy + bh / 2) * h

    # Non-Maximum Suppression to remove overlapping duplicate boxes.
    nms_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
    idxs = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), CONFIDENCE_THRESHOLD, 0.45)

    detections = []
    for i in np.array(idxs).flatten():
        detections.append((int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i]), float(scores[i])))
    return detections


def draw_pose(frame, pose_landmarks):
    """Draw the full pose skeleton (landmarks + connections) on the frame."""
    h, w = frame.shape[:2]
    # Convert normalized landmark coords to pixel positions.
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in pose_landmarks]
    # Draw each connection line.
    for a, b in POSE_CONNECTIONS:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, pts[a], pts[b], (245, 117, 66), 2)
    # Draw each landmark point.
    for p in pts:
        cv2.circle(frame, p, 3, (245, 66, 230), -1)


def main():
    # --- Open the default webcam ------------------------------------------
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open the default webcam (index 0).")

    # --- Load the TFLite ball detector ------------------------------------
    interpreter, input_details, output_details = load_ball_interpreter()

    # --- Create the MediaPipe Pose landmarker (Tasks API, VIDEO mode) ------
    base_options = mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH)
    pose_options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    landmarker = vision.PoseLandmarker.create_from_options(pose_options)

    # FPS bookkeeping.
    prev_time = time.time()
    fps = 0.0

    try:
        while True:
            # --- Grab a frame and mirror it for a natural webcam view ------
            ok, frame = cap.read()
            if not ok:
                print("Failed to read a frame from the webcam.")
                break
            frame = cv2.flip(frame, 1)

            # --- Run MediaPipe Pose and draw the skeleton ------------------
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(time.time() * 1000)
            pose_result = landmarker.detect_for_video(mp_image, timestamp_ms)
            if pose_result.pose_landmarks:
                draw_pose(frame, pose_result.pose_landmarks[0])

            # --- Run the ball detector and draw green boxes ----------------
            detections = detect_balls(interpreter, input_details, output_details, frame)
            for (x1, y1, x2, y2, conf) in detections:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # Confidence label above the box, e.g. "ball 0.87".
                cv2.putText(
                    frame, f"ball {conf:.2f}", (x1, max(y1 - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA,
                )

            # --- Update FPS (smoothed) -------------------------------------
            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else (1.0 / dt)

            # --- Draw the top-left stats panel -----------------------------
            num_balls = len(detections)
            top_conf = f"{max(d[4] for d in detections):.2f}" if detections else "—"
            stats = [
                f"FPS: {fps:.1f}",
                f"Balls: {num_balls}",
                f"Top conf: {top_conf}",
            ]
            for i, line in enumerate(stats):
                cv2.putText(
                    frame, line, (10, 30 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA,
                )

            # --- Show the frame; exit cleanly on Q -------------------------
            cv2.imshow(WINDOW_TITLE, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Always release the webcam and resources, even on error.
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
