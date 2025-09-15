import json
import os

# Ścieżka do JSON-a z kamerami
json_path = "460/transforms.json"

# Folder, w którym zapiszą się pliki poses
poses_dir = "460/poses"
os.makedirs(poses_dir, exist_ok=True)

# Wczytanie danych z JSON
with open(json_path, "r") as f:
    data = json.load(f)

for frame in data["frames"]:
    camera_index = frame["camera_index"]
    file_name = os.path.basename(frame["file_path"])
    # Generujemy nazwę pliku pose np. 00000_00.json
    pose_file = os.path.splitext(file_name)[0] + ".json"
    pose_path = os.path.join(poses_dir, pose_file)

    # Dane kamery
    pose_data = {
        "transform_matrix": frame["transform_matrix"],
        "cx": frame["cx"],
        "cy": frame["cy"],
        "fl_x": frame["fl_x"],
        "fl_y": frame["fl_y"],
        "h": frame["h"],
        "w": frame["w"]
    }

    # Zapis do pliku
    with open(pose_path, "w") as f:
        json.dump(pose_data, f, indent=4)

print(f"Wygenerowano {len(data['frames'])} plików w folderze {poses_dir}")
