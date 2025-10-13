import os
import shutil
import cv2
import numpy as np
import subprocess
from pathlib import Path
from helper import * 

def run_pipeline(input_dir, output_dir, calib_file, ensemble_size=3, denoise_steps=10, seed=0, domain="indoor", half_precision=False):

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    cam_rotations = {}  # cam_id -> inverse rotation matrix
    rotated_images = []
    image_paths = sorted(Path(input_dir).glob("*.jpeg"))  # oder *.png

    print("Rotating input images...")
    for img_path in image_paths:
        cam_id = get_cam_id(img_path.name)
        img = cv2.imread(str(img_path))
        rotated, rot_matrix = rotate_imagev2(img, cam_id, calib_file)
        inv_matrix = invert_affine(rot_matrix)
        rotated_images.append((cam_id, rotated, img_path.stem))  # ohne Suffix
        cam_rotations[cam_id] = inv_matrix

    # still a jpeg 
    rotated_dir = Path(output_dir) / "tmp_rotated"
    rotated_dir.mkdir(exist_ok=True)
    for cam_id, img, fname in rotated_images:
        cv2.imwrite(str(rotated_dir / f"{fname}.png"), img)

    print("Running inference...")
    subprocess.run([
        "python", str(Path(__file__).parent / "GeoWizard/geowizard/run_infer.py"),
        "--input_dir", str(rotated_dir),
        "--output_dir", str(output_dir),
        "--ensemble_size", str(ensemble_size),
        "--denoise_steps", str(denoise_steps),
        "--seed", str(seed),
        "--domain", domain,
        #"--half-precision", str(half_precision) # default is False
    ], check=True)

    normals_dir = Path(output_dir) / "normals_colored"
    # output_normals_dir = Path(output_dir) / "normal" 
    # output_normals_dir.mkdir(exist_ok=True)

    print("Transforming predicted normals...")
    for normal_file in sorted(normals_dir.glob("*.png")):  # since normal prediction is saved as png
        cam_id = get_cam_id(normal_file.name)
        normal_img = cv2.imread(str(normal_file))
        inv_rot = cam_rotations[cam_id]
        world_normal = cv2.warpAffine(normal_img, inv_rot, (2304, 2664), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        # png_out = output_normals_dir / normal_file.with_suffix(".png").name
        cv2.imwrite(str(normal_file), world_normal)  # overwrite the previous normal
    
    # delete the tmp_rotated dir and normals_colored dir
    shutil.rmtree(rotated_dir, ignore_errors=True)
    print("Pipeline complete! Normals saved to:", normals_dir)


# Beispielaufruf
if __name__ == "__main__":
    input_base_dir = Path("/home/student-peplau/thesis/vci_datasets/rest")
    
    for frame_dir in sorted(Path(input_base_dir).iterdir()):
        if frame_dir.is_dir():
            input_dir_rgb = frame_dir / "rgb"
            print(f"Processing {frame_dir}...")
            run_pipeline(
                input_dir=str(input_dir_rgb),
                output_dir=str(frame_dir), # will create a frame_dir/normal folder 
                calib_file= "/home/student-peplau/thesis/vci_datasets/bonn_tele_bench_001/calibration_dome.json",
                ensemble_size=3,
                denoise_steps=10,
                domain="indoor",
                half_precision=False,
            )
        # delete depth_colored depth_npy normal_npy tmp_rotated dirs 
        for subdir in ["depth_colored", "depth_npy", "normal_npy", "tmp_rotated"]:
            dir_to_remove = frame_dir / subdir
            if dir_to_remove.exists() and dir_to_remove.is_dir():
                print(f"Removing temporary directory {dir_to_remove}...")
                shutil.rmtree(dir_to_remove)

    # run_pipeline(
    #     input_dir="input/capturestage/frame_00001/rgb",
    #     output_dir="output/frame_00001_10_50_rgb",
    #     calib_file="calibrations.json",  # Pfad anpassen!
    #     ensemble_size=10,
    #     denoise_steps=30,
    #     domain="indoor",
    #     half_precision=False
    # )