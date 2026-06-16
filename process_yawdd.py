import os
import cv2
import mediapipe as mp
from glob import glob
from tqdm import tqdm

def process_yawdd_videos():
    input_dir = os.path.join("data", "yawdd")
    output_dir = os.path.join("data", "yawdd_processed")
    
    # Create output directories
    os.makedirs(os.path.join(output_dir, "awake"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "drowsy"), exist_ok=True)
    
    # Find all videos
    video_paths = glob(os.path.join(input_dir, "**", "*.avi"), recursive=True)
    video_paths += glob(os.path.join(input_dir, "**", "*.mp4"), recursive=True)
    
    if not video_paths:
        print(f"No videos found in {input_dir}. Please ensure YawDD is downloaded.")
        return
        
    print(f"Found {len(video_paths)} videos to process.")
    
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5
    )
    
    processed_count = 0
    skipped_count = 0
    
    for video_path in tqdm(video_paths, desc="Processing Videos"):
        filename = os.path.basename(video_path).lower()
        path_lower = video_path.lower()
        
        if "yawn" in path_lower:
            label = "drowsy"
        elif "normal" in path_lower:
            label = "awake"
        else:
            continue
            
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            continue
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0 # fallback
            
        frame_interval = int(fps) # 1 frame per second
        frame_idx = 0
        saved_frames = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_idx % frame_interval == 0:
                height, width, _ = frame.shape
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb_frame)
                
                if getattr(results, 'multi_face_landmarks', None):
                    face_landmarks = results.multi_face_landmarks[0]
                    xs = [lm.x for lm in face_landmarks.landmark]
                    ys = [lm.y for lm in face_landmarks.landmark]
                    
                    x_min = max(0, int(min(xs) * width) - 20)
                    x_max = min(width, int(max(xs) * width) + 20)
                    y_min = max(0, int(min(ys) * height) - 20)
                    y_max = min(height, int(max(ys) * height) + 20)
                    
                    if x_max > x_min and y_max > y_min:
                        face_crop = frame[y_min:y_max, x_min:x_max]
                        
                        vid_name = os.path.splitext(os.path.basename(video_path))[0]
                        out_name = f"{vid_name}_frame_{frame_idx}.jpg"
                        out_path = os.path.join(output_dir, label, out_name)
                        
                        cv2.imwrite(out_path, face_crop)
                        saved_frames += 1
                        processed_count += 1
                else:
                    skipped_count += 1
                    
            frame_idx += 1
            
        cap.release()
        
    face_mesh.close()
    print(f"\nProcessing complete!")
    print(f"Successfully extracted and cropped {processed_count} frames.")
    print(f"Frames saved to {output_dir}")

if __name__ == "__main__":
    process_yawdd_videos()
