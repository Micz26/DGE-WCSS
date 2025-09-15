import os
import json
import numpy as np

# Ścieżka do katalogu ze zdjęciami i JSONem
data_dir = "460"  # zmień jeśli masz inny folder
json_path = os.path.join(data_dir, "transforms.json")
poses_dir = os.path.join(data_dir, "poses")

os.makedirs(poses_dir, exist_ok=True)

# Wczytanie JSONa
with open(json_path, "r") as f:
    data = json.load(f)

frames = data["frames"]

for frame in frames:
    file_name = os.path.basename(frame["file_path"])
    cam_idx = frame["camera_index"]

    # transform_matrix: 4x4
    T = np.array(frame["transform_matrix"])

    # Rozdzielenie rotacji i translacji
    R = T[:3, :3]
    t = T[:3, 3:]

    # Plik wyjściowy
    cam_file = os.path.join(poses_dir, f"cam_{cam_idx:03d}.txt")

    with open(cam_file, "w") as f:
        # Zakładamy standardową macierz kamery z fx, fy, cx, cy
        fx = frame["fl_x"]
        fy = frame["fl_y"]
        cx = frame["cx"]
        cy = frame["cy"]

        # Zapis macierzy K
        f.write(f"{fx} 0 {cx}\n")
        f.write(f"0 {fy} {cy}\n")
        f.write(f"0 0 1\n\n")

        # Zapis rotacji i translacji (R t)
        for row in R:
            f.write(" ".join(map(str, row)) + "\n")
        f.write(" ".join(map(str, t.flatten())) + "\n")

print(f"Gotowe! Pliki poses zapisane w: {poses_dir}")
