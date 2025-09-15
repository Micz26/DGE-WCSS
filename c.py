import os
import json
import numpy as np
import struct

def qvec_from_rotation_matrix(R):
    """Konwersja macierzy obrotu 3x3 do kwaternionu (COLMAP format)."""
    q = np.empty((4,))
    trace = np.trace(R)
    if trace > 0.0:
        s = np.sqrt(trace + 1.0)
        q[0] = 0.5 * s
        s = 0.5 / s
        q[1] = (R[2,1] - R[1,2]) * s
        q[2] = (R[0,2] - R[2,0]) * s
        q[3] = (R[1,0] - R[0,1]) * s
    else:
        i = np.argmax([R[0,0], R[1,1], R[2,2]])
        if i == 0:
            s = np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])
            q[1] = 0.5 * s
            s = 0.5 / s
            q[0] = (R[2,1] - R[1,2]) * s
            q[2] = (R[0,1] + R[1,0]) * s
            q[3] = (R[0,2] + R[2,0]) * s
        elif i == 1:
            s = np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2])
            q[2] = 0.5 * s
            s = 0.5 / s
            q[0] = (R[0,2] - R[2,0]) * s
            q[1] = (R[0,1] + R[1,0]) * s
            q[3] = (R[1,2] + R[2,1]) * s
        else:
            s = np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1])
            q[3] = 0.5 * s
            s = 0.5 / s
            q[0] = (R[1,0] - R[0,1]) * s
            q[1] = (R[0,2] + R[2,0]) * s
            q[2] = (R[1,2] + R[2,1]) * s
    return q / np.linalg.norm(q)

def write_cameras_bin(cameras, path):
    with open(path, "wb") as f:
        f.write(struct.pack("Q", len(cameras)))
        for cam_id, model, width, height, params in cameras:
            f.write(struct.pack("iiQQ", cam_id, model, width, height))
            f.write(struct.pack("%sd" % len(params), *params))

def write_images_bin(images, path):
    with open(path, "wb") as f:
        f.write(struct.pack("Q", len(images)))
        for (image_id, qvec, tvec, cam_id, name) in images:
            f.write(struct.pack("i", image_id))
            f.write(struct.pack("4d", *qvec))
            f.write(struct.pack("3d", *tvec))
            f.write(struct.pack("i", cam_id))
            f.write(name.encode("utf-8") + b"\0")
            f.write(struct.pack("Q", 0))  # brak 2D-3D point associations

def write_points3D_bin(points, path):
    with open(path, "wb") as f:
        f.write(struct.pack("Q", 0))  # brak punktów

def convert_transforms_to_colmap(input_json, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    with open(input_json, "r") as f:
        data = json.load(f)

    frames = data["frames"]

    # kamera (zakładamy że wszystkie mają te same intrinsics)
    f0 = frames[0]
    width, height = f0["w"], f0["h"]
    fx, fy, cx, cy = f0["fl_x"], f0["fl_y"], f0["cx"], f0["cy"]

    cam_id = 1
    # COLMAP model_id: 1 = PINHOLE
    cameras = [(cam_id, 1, width, height, [fx, fy, cx, cy])]

    # obrazy
    images = []
    for i, frame in enumerate(frames, start=1):
        T = np.array(frame["transform_matrix"], dtype=np.float64)
        R = T[:3, :3]
        t = T[:3, 3]

        # Uwaga: COLMAP zakłada konwencję "world to camera"
        # a NeRF-style często ma "camera to world".
        # Jeśli obraz jest odwrócony, spróbuj odwrócić macierz:
        R = R.T
        t = -R @ t

        qvec = qvec_from_rotation_matrix(R)
        images.append((i, qvec, t, cam_id, os.path.basename(frame["file_path"])))

    # zapis binarek
    write_cameras_bin(cameras, os.path.join(output_dir, "cameras.bin"))
    write_images_bin(images, os.path.join(output_dir, "images.bin"))
    write_points3D_bin([], os.path.join(output_dir, "points3D.bin"))

    print(f"Zapisano do {output_dir}")

# przykład użycia:
convert_transforms_to_colmap("460/transforms.json", "460/sparse/0")
