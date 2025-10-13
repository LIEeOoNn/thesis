import os
import shutil
import cv2
import numpy as np
import subprocess
from pathlib import Path
from helper import * 

def run_pipeline(input_dir, calib_file, intrinsic_dir, ): 

    cam_rotations = {}  # cam_id -> inverse rotation matrix
    rotated_images = []
    image_paths = sorted(Path(input_dir).glob("*.jpeg"))  # oder *.jpeg
    print(f"Found {len(image_paths)} images in {input_dir}")
    print("Rotating input images...")
    for img_path in image_paths:
        cam_id = get_cam_id(img_path.name)
        img = cv2.imread(str(img_path))
        rotated, rot_matrix = rotate_imagev2(img, cam_id, calib_file)
        #inv_matrix = invert_affine(rot_matrix)
        inv_matrix = cv2.invertAffineTransform(rot_matrix)
        rotated_images.append((cam_id, rotated, img_path.stem))  # ohne Suffix
        cam_rotations[cam_id] = inv_matrix

    rotated_dir = Path(input_dir).parent / "tmp_rotated"
    rotated_dir.mkdir(parents=True, exist_ok=True)  # ensure exists
    for cam_id, img, fname in rotated_images:
        cv2.imwrite(str(rotated_dir / f"{fname}.png"), img)
    
    exp_config = "/home/student-peplau/thesis/DSINE/projects/dsine/experiments/exp001_cvpr2024/dsine.txt"

    print("Running inference...")
    subprocess.run([
        "python", str(Path(__file__).parent / "DSINE/projects/dsine/test_minimal.py"),
        str(exp_config), # experiment config (positional arg)
        "--input_dir", str(rotated_dir),
        "--intrinsic_dir", str(intrinsic_dir),
    ], check=True)
    
    print("Transforming predicted normals...")

    # temp for saving unprocessed normal map 
    unprocessed_normals_dir = Path(input_dir).parent / "normal_dsine_unprocessed"
    unprocessed_normals_dir.mkdir(exist_ok=True)


    normals_dir = Path(input_dir).parent / "normal_dsine"
    normals_dir.mkdir(exist_ok=True)
    normals_paths = sorted(normals_dir.glob("*.png"))
    print(f"Found {len(normals_paths)} normal maps.")
    for normal_file in normals_paths:  # since normal prediction is saved as png
        cam_id = get_cam_id(normal_file.name)
        normal_img = cv2.imread(str(normal_file))
        inv_rot = cam_rotations[cam_id]
        world_normal = cv2.warpAffine(normal_img, inv_rot, (2664, 2304), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        cv2.imwrite(str(normal_file), world_normal) # overwrite the previous normal
        cv2.imwrite(str(unprocessed_normals_dir / normal_file.name), normal_img) # save the unprocessed normal map
    print("Pipeline complete ! Normals saved to:", normals_dir, "\n and tmp_rotated dir to be deleted.")
    # delete the tmp_rotated dir
    shutil.rmtree(rotated_dir, ignore_errors=True)


# Beispielaufruf
if __name__ == "__main__":
    #input_base_dir = Path("/home/student-peplau/thesis/vci_datasets/bonn_tele_bench_001")
    input_base_dir = Path("/home/student-peplau/thesis/vci_datasets/testing")

    for frame_dir in sorted(Path(input_base_dir).iterdir()):
        if frame_dir.is_dir():
            if frame_dir.name != "frame_00000":
                continue  
            input_dir_rgb = frame_dir / "rgb"
            print(f"Processing {frame_dir}...")
            run_pipeline(
                input_dir=str(input_dir_rgb),
                calib_file= "/home/student-peplau/thesis/vci_datasets/bonn_tele_bench_001/calibration_dome.json",
                intrinsic_dir= "/home/student-peplau/thesis/vci_datasets/intrinsics"
            )