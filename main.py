from helpersv2 import *
import sys, shutil 

def run_pipeline(input_dir, output_dir, calib_file, ensemble_size=3, denoise_steps=10, seed=0, domain="indoor"):
    print(f"Using Python executable: {sys.executable}\nWhich should be geowiz")

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_dir = Path(output_dir)

    cam_rotations = {}  # cam_id -> inverse rotation matrix
    rotated_images = []

    input_dir = Path(input_dir) / "rgb"
    image_paths = sorted(input_dir.glob("*.jpeg"))  # oder *.png

    print("Rotating input images...")
    for img_path in image_paths:
        cam_id = get_cam_id(img_path.name)
        img = cv2.imread(str(img_path))
        rotated, rot_matrix = rotate_imagev2(img, cam_id, calib_file)
        inv_matrix = invert_affine(rot_matrix)
        rotated_images.append((cam_id, rotated, img_path.stem))  # ohne Suffix
        cam_rotations[cam_id] = inv_matrix

    # still a png 
    rotated_dir = Path(output_dir) / "tmp_rotated"
    rotated_dir.mkdir(exist_ok=True)
    for cam_id, img, fname in rotated_images:
        rotated = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        png_path = rotated_dir / f"{fname}.png"
        cv2.imwrite(str(png_path), rotated)

    print("Running inference...")
    subprocess.run([
        sys.executable, "GeoWizard/geowizard/run_infer.py",
        "--input_dir", str(rotated_dir.resolve()),
        "--output_dir", str(output_dir.resolve()),
        "--ensemble_size", str(ensemble_size),
        "--denoise_steps", str(denoise_steps),
        "--seed", str(seed),
        "--domain", domain
    ], check=True)

    normals_dir = Path(output_dir) / "normal_colored"

    output_normals_dir = Path(output_dir) / "normal"
    output_normals_dir.mkdir(exist_ok=True)

    print("Rotating predicted normals back to original orientation...")
    for normal_file in sorted(normals_dir.glob("*.png")):
        cam_id = get_cam_id(normal_file.name).split("_")[0]
        normal_img = cv2.imread(str(normal_file))
        inv_rot = cam_rotations[cam_id]
        reverted_normal = cv2.warpAffine(normal_img, inv_rot, (2664, 2304), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        jpeg_out = output_normals_dir / normal_file.with_suffix(".jpeg").name
        cv2.imwrite(str(jpeg_out), reverted_normal)

    print(f"Cleaning up ... ")
    if "tmp_rotated" in str(rotated_dir):
        shutil.rmtree(str(rotated_dir.resolve()))
    shutil.rmtree(str(output_dir / "depth_colored"))
    shutil.rmtree(str(output_dir / "normal_colored"))
    shutil.rmtree(str(output_dir / "depth_npy"))
    shutil.rmtree(str(output_dir / "normal_npy"))

    print("Pipeline complete! Normals saved to:", output_normals_dir)

calibration_dome = Path("vci_datasets/bonn_tele_bench_001/calibration_dome.json")
bonn_tele_bench_001 = Path("vci_datasets/bonn_tele_bench_001")
frame_dirs = sorted([d for d in bonn_tele_bench_001.iterdir() if d.is_dir() and d.name.startswith("frame_")])

# e.g.
if __name__ == "__main__":
    for frame in frame_dirs: 
        run_pipeline(
            input_dir=str(frame.resolve()),
            output_dir=str(frame.resolve()),
            calib_file=str(calibration_dome.resolve()),
            ensemble_size=3,
            denoise_steps=10,
            domain="indoor",
        )