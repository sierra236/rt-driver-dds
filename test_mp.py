import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=False,
    min_detection_confidence=0.5
)

dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
results = face_mesh.process(dummy_img)

print("Results:", results)
print("Type:", type(results))
print("Dir:", dir(results))
try:
    print(getattr(results, 'multi_face_landmarks', None))
except Exception as e:
    print("Error:", e)


dummy_img2 = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
results2 = face_mesh.process(dummy_img2)
print("Results2 dir:", dir(results2))
try:
    print(getattr(results2, 'multi_face_landmarks', None))
except Exception as e:
    print("Error:", e)
