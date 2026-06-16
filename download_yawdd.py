import kagglehub
import os
import shutil

print("Downloading YawDD dataset using kagglehub...")
path = kagglehub.dataset_download("enider/yawdd-dataset")
print("Path to dataset files:", path)

dest = os.path.join(os.getcwd(), 'data', 'yawdd')
if not os.path.exists(dest):
    print(f"Copying dataset from {path} to {dest}...")
    shutil.copytree(path, dest)
    print("Done!")
else:
    print(f"Destination {dest} already exists.")
