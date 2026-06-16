import cv2
import mediapipe as mp
import numpy as np
import time
import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from torchvision.models import MobileNet_V2_Weights
from PIL import Image


EAR_THRESHOLD = 0.21
EYE_CLOSED_SECONDS = 1.5
MAR_THRESHOLD = 0.60
YAWN_SECONDS = 1.0
HEAD_DOWN_THRESHOLD = 0.30

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

MOUTH_UPPER = [13]
MOUTH_LOWER = [14]
MOUTH_LEFT = [78]
MOUTH_RIGHT = [308]
MOUTH_UPPER2 = [82]
MOUTH_LOWER2 = [87]

FOREHEAD = 10
NOSE_TIP = 1
CHIN = 152

COLOR_GREEN = (0, 255, 0)
COLOR_RED = (0, 0, 255)
COLOR_YELLOW = (0, 255, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_CYAN = (255, 255, 0)
COLOR_LANDMARK = (0, 255, 0)


def euclidean_distance(p1, p2):
    return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def get_point(landmarks, index, width, height):
    lm = landmarks.landmark[index]
    return int(lm.x * width), int(lm.y * height)


def eye_aspect_ratio(landmarks, eye_indices, width, height):
    p1 = get_point(landmarks, eye_indices[0], width, height)
    p2 = get_point(landmarks, eye_indices[1], width, height)
    p3 = get_point(landmarks, eye_indices[2], width, height)
    p4 = get_point(landmarks, eye_indices[3], width, height)
    p5 = get_point(landmarks, eye_indices[4], width, height)
    p6 = get_point(landmarks, eye_indices[5], width, height)

    vertical_1 = euclidean_distance(p2, p6)
    vertical_2 = euclidean_distance(p3, p5)
    horizontal = euclidean_distance(p1, p4)

    if horizontal == 0:
        return 0.0

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def mouth_aspect_ratio(landmarks, width, height):
    upper = get_point(landmarks, MOUTH_UPPER[0], width, height)
    lower = get_point(landmarks, MOUTH_LOWER[0], width, height)
    left = get_point(landmarks, MOUTH_LEFT[0], width, height)
    right = get_point(landmarks, MOUTH_RIGHT[0], width, height)
    upper2 = get_point(landmarks, MOUTH_UPPER2[0], width, height)
    lower2 = get_point(landmarks, MOUTH_LOWER2[0], width, height)

    vertical_1 = euclidean_distance(upper, lower)
    vertical_2 = euclidean_distance(upper2, lower2)
    horizontal = euclidean_distance(left, right)

    if horizontal == 0:
        return 0.0

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def estimate_head_down(landmarks, width, height):
    forehead = get_point(landmarks, FOREHEAD, width, height)
    nose = get_point(landmarks, NOSE_TIP, width, height)
    chin = get_point(landmarks, CHIN, width, height)

    nose_to_chin = euclidean_distance(nose, chin)
    forehead_to_chin = euclidean_distance(forehead, chin)

    if forehead_to_chin == 0:
        return 1.0

    return nose_to_chin / forehead_to_chin


def draw_landmarks(frame, landmarks, indices, width, height, color=COLOR_LANDMARK, radius=2):
    for idx in indices:
        point = get_point(landmarks, idx, width, height)
        cv2.circle(frame, point, radius, color, -1)


def draw_status_panel(frame, status, reason, ear, mar, head_ratio, dl_text, width):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 160), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    if status == "AWAKE":
        status_color = COLOR_GREEN
    elif status == "DROWSY ALERT":
        status_color = COLOR_RED
    else:
        status_color = COLOR_YELLOW

    cv2.putText(frame, f"Status: {status}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2)

    if reason:
        cv2.putText(frame, f"Reason: {reason}", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_RED, 2)

    cv2.putText(frame, f"EAR: {ear:.3f}", (10, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_CYAN, 1)
    cv2.putText(frame, f"MAR: {mar:.3f}", (200, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_CYAN, 1)
    cv2.putText(frame, f"Head Ratio: {head_ratio:.3f}", (390, 95),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_CYAN, 1)

    cv2.putText(frame, dl_text, (10, 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_YELLOW, 1)

    cv2.putText(frame, f"Thresholds | EAR<{EAR_THRESHOLD}  MAR>{MAR_THRESHOLD}  Head<{HEAD_DOWN_THRESHOLD}",
                (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_WHITE, 1)


def main():
    mp_face_mesh = mp.solutions.face_mesh

    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    dl_model = None
    model_path = "models/drowsiness_mobilenet.pt"

    dl_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    if os.path.exists(model_path):
        try:
            dl_model = models.mobilenet_v2(weights=None)
            dl_model.classifier[1] = nn.Linear(dl_model.last_channel, 2)
            dl_model.load_state_dict(torch.load(model_path, map_location=device))
            dl_model = dl_model.to(device)
            dl_model.eval()
            print(f"model loaded: {model_path}")
        except Exception as e:
            print(f"model load failed: {e}")
            dl_model = None
    else:
        print("no model found, running mediapipe only")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("cannot open webcam")
        return

    print("press 'q' to quit, 's' to screenshot")

    eye_closed_start = None
    yawn_start = None
    eyes_closed_duration = 0.0
    yawn_duration = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        status = "NO FACE DETECTED"
        reason = ""
        ear = 0.0
        mar = 0.0
        head_ratio = 0.0
        dl_text = "DL Model: Not Loaded"

        if results.multi_face_landmarks:  # type: ignore[union-attr]
            face_landmarks = results.multi_face_landmarks[0]  # type: ignore[index]

            xs = [lm.x for lm in face_landmarks.landmark]
            ys = [lm.y for lm in face_landmarks.landmark]
            x_min = max(0, int(min(xs) * width) - 20)
            x_max = min(width, int(max(xs) * width) + 20)
            y_min = max(0, int(min(ys) * height) - 20)
            y_max = min(height, int(max(ys) * height) + 20)

            dl_drowsy = False

            if dl_model is not None and x_max > x_min and y_max > y_min:
                face_crop = rgb_frame[y_min:y_max, x_min:x_max]
                try:
                    pil_img = Image.fromarray(face_crop)
                    input_tensor = dl_transforms(pil_img).unsqueeze(0).to(device)
                    with torch.no_grad():
                        outputs = dl_model(input_tensor)
                        probs = torch.nn.functional.softmax(outputs[0], dim=0)
                        awake_prob = probs[0].item()
                        drowsy_prob = probs[1].item()
                        if drowsy_prob > 0.70:
                            dl_drowsy = True
                            dl_text = f"DL Model: DROWSY ({drowsy_prob*100:.1f}%)"
                        else:
                            dl_text = f"DL Model: AWAKE ({awake_prob*100:.1f}%)"
                except Exception:
                    dl_text = "DL Model: Error"

            left_ear = eye_aspect_ratio(face_landmarks, LEFT_EYE, width, height)
            right_ear = eye_aspect_ratio(face_landmarks, RIGHT_EYE, width, height)
            ear = (left_ear + right_ear) / 2.0
            mar = mouth_aspect_ratio(face_landmarks, width, height)
            head_ratio = estimate_head_down(face_landmarks, width, height)

            if ear < EAR_THRESHOLD:
                if eye_closed_start is None:
                    eye_closed_start = time.time()
                eyes_closed_duration = time.time() - eye_closed_start
            else:
                eye_closed_start = None
                eyes_closed_duration = 0.0

            if mar > MAR_THRESHOLD:
                if yawn_start is None:
                    yawn_start = time.time()
                yawn_duration = time.time() - yawn_start
            else:
                yawn_start = None
                yawn_duration = 0.0

            drowsy_reasons = []
            if eyes_closed_duration >= EYE_CLOSED_SECONDS:
                drowsy_reasons.append("Eyes Closed")
            if yawn_duration >= YAWN_SECONDS:
                drowsy_reasons.append("Yawning")
            if head_ratio < HEAD_DOWN_THRESHOLD:
                drowsy_reasons.append("Head Down")
            if dl_drowsy:
                drowsy_reasons.append("DL Detect (Confidence > 70%)")

            if drowsy_reasons:
                status = "DROWSY ALERT"
                reason = " + ".join(drowsy_reasons)
            else:
                status = "AWAKE"

            draw_landmarks(frame, face_landmarks, LEFT_EYE, width, height, COLOR_GREEN, radius=2)
            draw_landmarks(frame, face_landmarks, RIGHT_EYE, width, height, COLOR_GREEN, radius=2)
            mouth_indices = MOUTH_UPPER + MOUTH_LOWER + MOUTH_LEFT + MOUTH_RIGHT + MOUTH_UPPER2 + MOUTH_LOWER2
            draw_landmarks(frame, face_landmarks, mouth_indices, width, height, (255, 255, 0), radius=2)
            draw_landmarks(frame, face_landmarks, [FOREHEAD, NOSE_TIP, CHIN], width, height, COLOR_WHITE, radius=3)

        else:
            eye_closed_start = None
            yawn_start = None
            eyes_closed_duration = 0.0
            yawn_duration = 0.0

        draw_status_panel(frame, status, reason, ear, mar, head_ratio, dl_text, width)

        if status == "DROWSY ALERT":
            cv2.rectangle(frame, (0, 160), (width - 1, height - 1), COLOR_RED, 3)
        elif status == "NO FACE DETECTED":
            cv2.rectangle(frame, (0, 160), (width - 1, height - 1), COLOR_YELLOW, 2)

        cv2.imshow("Driver Drowsiness Detection - Press 'q' to Quit", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            os.makedirs("screenshots", exist_ok=True)
            filename = f"screenshots/{status.lower().replace(' ', '_')}_{int(time.time())}.png"
            cv2.imwrite(filename, frame)
            print(f"screenshot saved: {filename}")

    cap.release()
    cv2.destroyAllWindows()
    face_mesh.close()


if __name__ == "__main__":
    main()
