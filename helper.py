from pickle import NONE
import cv2 
import numpy as np 
from matplotlib import pyplot as plt 
import logging
import os
from typing import Union, Any
import open3d as o3d
import json 
import re

# basicaly just the helper functions from the everything notebook 

def normalize_normal(normal_input) -> np.ndarray:
    """
    Normalizes a normal map from a file path (.png or .npy) or a NumPy array.

    Args:
        normal_input (str or np.ndarray): File path to a .png/.npy file or a NumPy array representing the normal map.

    Returns:
        np.ndarray: Normalized normal map with values scaled to [0, 1].

    Raises:
        ValueError: If the file extension is unsupported.
        TypeError: If the input is not a string or NumPy array.
    """
    if isinstance(normal_input, str):
        root, ext = os.path.splitext(normal_input)
        if ext == ".png":
            normal = cv2.imread(normal_input)
        elif ext == ".npy":
            normal = np.load(normal_input)
        else:
            logging.error(f"Unsupported file type: {normal_input}")
            raise ValueError("Unsupported file type")
    elif isinstance(normal_input, np.ndarray):
        normal = normal_input
    else:
        raise TypeError("Input must be a path or numpy array")

    normalized = (normal + 1) / 2
    return normalized


def imreaddir(path: str, normalize_npy: bool = True, imread_mode: int = cv2.IMREAD_COLOR_RGB) -> list[np.ndarray]:
    """
    Reads and loads all images from a given directory into a list of NumPy arrays.

    Args:
        path (str): Path to the directory containing image files.
        normalize_npy (bool, optional): Whether to normalize .npy files from [-1, 1] to [0, 1]. Defaults to True.
        imread_mode (int, optional): Flag that specifies the color type of the loaded images. Defaults to cv2.IMREAD_COLOR_RGB.

    Returns:
        list[np.ndarray]: List of loaded image arrays.

    Raises:
        SystemExit: If no images are found in the directory.
        Logs an error for unsupported file types.
    """
    images = []
    files = sorted(os.listdir(path))
    n_images = len(files)

    if n_images > 0:
        logging.info(f"Found {n_images} images")
    else: 
        logging.error("No image found")
        exit(1)

    for file in files: 
        full_path = os.path.join(path, file)
        ext = os.path.splitext(file)[1].lower()
        
        if ext in ['.png', '.jpg', '.jpeg']:
            images.append(cv2.imread(full_path, imread_mode))
        elif ext == ".npy":
            img = np.load(full_path)
            if normalize_npy:
                img = (img + 1) / 2 
            images.append(img)
        elif ext == ".bin":
            if 1:
                a=1
        else: 
            logging.error(f"Unsupported file type: {file}")
    return images


def plot_pred(rows: list[list[np.ndarray]], labels: list[str]):
    """
    Plots a grid of image predictions with row labels.

    Args:
        rows (list[list[np.ndarray]]): 2D list of images where each sublist represents a row of images.
        labels (list[str]): List of labels to display for each row.

    Returns:
        None
    """
    n_rows = len(rows)
    n_cols = len(rows[0])

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.5, n_rows * 2.5))
    
    for row in range(n_rows):
        for col in range(n_cols):
            ax = axes[row, col] if n_rows > 1 else axes[col]
            ax.imshow(rows[row][col])
            ax.axis("off")

    for i, label in enumerate(labels):
        ax = axes[i, 0]  # leftmost axis in the row
        pos = ax.get_position()  # get Bbox (x0, y0, x1, y1)
        fig.text(pos.x0 - 0.05, (pos.y0 + pos.y1) / 2, label,
                 va='center', ha='right', fontsize=14)

    plt.tight_layout()
    plt.subplots_adjust(left=0.1)
    plt.show()

def plot_pred_vertical_(input: list[np.ndarray], rows: list[list[np.ndarray]], labels: list[str]):
    """
    Plots a grid of image predictions with labels 
    
    Args:
        input (list[np.ndarray]): list of the input images 
        rows (list[list[np.ndarray]]): 2D list of images where each sublist represents a row of images.
        labels (list[str]): List of labels to display for each row.
    Returns: 
        None    
    """

def softmask_rgb(
    rgb_img: Union[str, np.ndarray],
    mask_img: Union[str, np.ndarray]
) -> np.ndarray:
    """
    Applies a soft mask to an RGB image using a grayscale mask.

    Args:
        rgb_img (str or np.ndarray): Path to the RGB input image or a loaded RGB ndarray.
        mask_img (str or np.ndarray): Path to the grayscale mask image or a loaded grayscale ndarray.

    Returns:
        np.ndarray: The masked RGB image where the mask is softly applied.
    """
    if isinstance(rgb_img, str):
        rgb = cv2.imread(rgb_img, cv2.IMREAD_COLOR_RGB)
    else:
        rgb = rgb_img
    if isinstance(mask_img, str):
        mask = cv2.imread(mask_img, cv2.IMREAD_GRAYSCALE)
    else:
        mask = mask_img
    # Normalize to [0,1]
    mask_soft = mask / 255.0
    # Convert mask to 3 channels if rgb is 3-channel
    if len(rgb.shape) == 3 and rgb.shape[2] == 3:
        if len(mask_soft.shape) == 2:
            mask_soft = np.repeat(mask_soft[:, :, np.newaxis], 3, axis=2)
    print(f"rgb shape: {rgb.shape} mask_soft: {mask_soft.shape}")
    soft_mask_rgb = (rgb * mask_soft).astype(np.uint8)

    return soft_mask_rgb

def softmask_dir(inputDir: str, outputDir: str, masksDir:str ,saveMode: int = 1):
    """
    Applies soft masking to all RGB images in a directory and saves the results.

    This function processes a directory of RGB images by applying a soft mask
    (via `softmask_rgb`) and saving the resulting images based on the specified mode.

    Args:
        inputDir (str): Path to the input directory containing RGB images and corresponding masks.
        outputDir (str): Path to the directory where the output should be saved.
        masksDir (str): Path to the directory where the masks to use are saved.
        saveMode (int, optional): Saving behavior:
            - 1: Save as PNG to `outputDir/`
            - 2: Save as NPY to `outputDir/`
            - 3: Save as PNG to `outputDir/` and NPY to `outputDir/npy/`
            Defaults to 1.

    Raises:
        ValueError: If `saveMode` is not one of {1, 2, 3}.

    Notes:
        - Images are saved using OpenCV (`cv2.imwrite`) for PNG, and NumPy (`np.save`) for NPY.
    """
    if saveMode not in {1, 2, 3}:
        raise ValueError("saveMode must be one of {1, 2, 3}")

    os.makedirs(outputDir, exist_ok=True)
    if saveMode == 3:
        npy_output_dir = os.path.join(outputDir, "npy")
        os.makedirs(npy_output_dir, exist_ok=True)

    images = imreaddir(inputDir)
    masks = imreaddir(masksDir) 
    files = sorted(os.listdir(inputDir))  

    for img, mask, file in zip(images, masks, files):
            softmask_img = softmask_rgb(img, mask) 
            softmask_bgr = cv2.cvtColor(softmask_img, cv2.COLOR_RGB2BGR)

            basename = os.path.splitext(file)[0]

            if saveMode == 1 or saveMode == 3:
                png_path = os.path.join(outputDir, basename + ".png")
                print(F"attempting to write image to {png_path}")
                cv2.imwrite(png_path, softmask_bgr)

            if saveMode == 2:
                npy_path = os.path.join(outputDir, basename + ".npy")
                np.save(npy_path, softmask_img)

            if saveMode == 3:
                npy_path = os.path.join(npy_output_dir, basename + ".npy")
                np.save(npy_path, softmask_img)


def plot_pred_vertical(
    input: list[np.ndarray],
    rows: list[list[np.ndarray]],
    col_labels: list[str],
    masked: list[np.ndarray] = [],
    title: str = "", 
    file: str = "output.pdf"
):
    """
    Plots input images, optional masked images, and predictions from one or more models in a vertical layout.

    Args:
        input (list[np.ndarray]): List of input images.
        rows (list[list[np.ndarray]]): List of N model prediction lists. Each inner list must have same length as input.
        col_labels (list[str]): list of column labels (e.g. ['Input', 'Masked', 'Model 1', ..., 'Model N']).
                                Must have length == 1 (+1 if masked) + len(rows)
        masked (list[np.ndarray]): Optional list of masked images.
        title (str): Optional title of plot 
    """
    n_imgs = len(input)
    n_models = len(rows)
    has_masked = len(masked) != 0
    n_cols = 1 + (1 if has_masked else 0) + n_models
    
    assert all(len(preds) == n_imgs for preds in rows), "Each model's prediction list must match input length."
    if has_masked:
        assert len(masked) == n_imgs, "Masked images list must match input length."
    assert len(col_labels) == n_cols, "Number of column labels must match number of columns."
    
    fig, axes = plt.subplots(
        nrows=n_imgs,
        ncols=n_cols,
        figsize=(n_cols * 3, n_imgs * 3),
        layout="constrained",
        gridspec_kw={'wspace': 0.05, 'hspace': 0.05}
    )
    
    if n_imgs == 1:
        axes = axes[np.newaxis, :]

    for i in range(n_imgs):
        images = [input[i]]
        
        images.extend(rows[m][i] for m in range(n_models))
        if has_masked:
            images.append(masked[i])
        
        for j in range(n_cols):
            ax = axes[i,j]
            ax.imshow(images[j])
            ax.axis("off")
            
            # Add column labels to first row
            if i == 0:
                ax.set_title(col_labels[j], fontsize=12, weight='bold')

    if title:
        plt.suptitle(title, fontsize=14, weight="bold")
    plt.savefig(file, bbox_inches='tight', dpi=500)
    #plt.show()

## implementing fusion 

# camera intrinsics 
def find_intrinsics(cam_id :str, file: str):
    with open(file, "r") as f:
        calib_data = json.load(f)

    # Find the camera with this id
    camera_matrix = []
    for camera in calib_data["cameras"]:
        if camera["camera_id"] == cam_id:
            camera_matrix = camera["intrinsics"]["camera_matrix"]
            break

    if camera_matrix is None:
        print(f"Camera ID {cam_id} not found.")
        return 
    return camera_matrix

# camera extrinsics 
def find_extrinsics(cam_id :str, file: str) -> Union[None, np.ndarray[Any, np.dtype[Any]]]:
    with open(file, "r") as f:
        calib_data = json.load(f)
    Union[str, np.ndarray]
    # Find the camera with this id
    view_matrix = []
    for camera in calib_data["cameras"]:
        if camera["camera_id"] == cam_id:
            view_matrix = camera["extrinsics"]["view_matrix"]
            break

    if view_matrix is None:
        print(f"Camera ID {cam_id} not found.")
        return 
    return np.array(view_matrix).reshape(4,4)

def make_pcd(rgb_image: Union[str, np.ndarray],
             depth_image: Union[str, np.ndarray], 
             cam_id: str,
             calib_file: str):
    # since normals are also represented in rgb i will do what he does 
    # use something like rgbd only that the rgb=normal i.e. normalD or something like that 

    # Read input
    if isinstance(rgb_image, str):
        rgb_img = cv2.imread(rgb_image, cv2.IMREAD_COLOR)
    else: 
        rgb_img = rgb_image
    if isinstance(depth_image, str):
        depth_img = cv2.imread(depth_image, cv2.IMREAD_UNCHANGED)
    else: 
        depth_img = depth_image

    # Resize for speed
    width = int(1024)
    height = int(3/4 * width)
    rgb_img = cv2.resize(rgb_img, (width, height), interpolation=cv2.INTER_AREA)
    depth_img = cv2.resize(depth_img, (width, height), interpolation=cv2.INTER_AREA)

    # Convert uint8 depth to meters
    min_depth = 0.6  # nearest possible object in meters
    max_depth = 4.0  # farthest object
    depth_normalized = depth_img.astype(np.float32) / 255.0
    depth_meters = min_depth + depth_normalized * (max_depth - min_depth)

    # Open3D images
    depth_o3d = o3d.geometry.Image(depth_meters)
    rgb_o3d = o3d.geometry.Image(rgb_img)

    # Create RGBD image
    rgbd_img = o3d.geometry.RGBDImage.create_from_color_and_depth(
        rgb_o3d, depth_o3d, convert_rgb_to_intensity=False
    )

    # Camera setup
    camera_matrix = find_intrinsics(cam_id, calib_file)
    # https://www.3dgep.com/understanding-the-view-matrix/
    view_matrix = find_extrinsics(cam_id, calib_file)
    fx, fy, cx, cy = camera_matrix[0], camera_matrix[4], camera_matrix[2], camera_matrix[5]
    camera_intrinsic = o3d.camera.PinholeCameraIntrinsic()
    camera_intrinsic.set_intrinsics(width, height, fx, fy, cx, cy)

    # Create & transform point cloud
    pcd_raw = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_img, camera_intrinsic)
    #pcd_raw.transform(view_matrix)
    return pcd_raw


#function to retrive the camera id form the files name 
def get_cam_id(file: str):
    basename = os.path.splitext(file)[0].upper()
    id = basename.split("_")[1]
    # look for "CXXXX" pattern
    if re.search(r"C\d{4}", id):
        return id
    # look for number and add 0's 
    if id.isdigit():
        return f"C{int(id):04d}"
    
    raise ValueError(f"Could not find camera ID from filename: {file}")


def get_image_plane_rotation(view_matrix):
    # Get rotation matrix from view_matrix
    rotation = view_matrix[:3, :3]

    # OpenCV camera coordinates: x = left, y = down, z = forward
    # We'll use the camera's "right" vector (i.e., X-axis in camera space)
    x_axis = rotation[:, 0]

    # Compute angle of the camera's X-axis in the world XY plane
    # y/x gives us in-plane rotation
    angle_rad = np.arctan2(x_axis[1], x_axis[0])
    angle_deg = round(np.degrees(angle_rad) / 90) * 90
    angle_deg += 90

    return -angle_deg 

def rotate_image(img, cam_id: str, file: str) -> np.ndarray:
    view_matrix = find_extrinsics(cam_id, file)
    angle = get_image_plane_rotation(view_matrix)

    if isinstance(img, str):
        img = cv2.imread(img, cv2.IMREAD_COLOR)

    h, w = img.shape[:2]
    center = (w / 2, h / 2)
    
    rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    # Compute new bounding dimensions
    # need to do this to preserve information
    new_w = 2304
    new_h = 2664
    # Adjus rotation matrix to account for translation
    rot_matrix[0, 2] += (new_w / 2) - center[0]
    rot_matrix[1, 2] += (new_h / 2) - center[1]

    # Perform actual rotation with expanded canvas
    rotated_img = cv2.warpAffine(img, rot_matrix, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    return rotated_img

def getRotationMatrix(cam_id: str, file: str, shape: tuple) -> np.ndarray:
    view_matrix = find_extrinsics(cam_id, file)
    angle = get_image_plane_rotation(view_matrix)

    h, w = shape[:2]
    center = (w / 2, h / 2)
    
    rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    new_w = 2304
    new_h = 2664
    rot_matrix[0, 2] += (new_w / 2) - center[0]
    rot_matrix[1, 2] += (new_h / 2) - center[1]

    return rot_matrix

def rotate_imagev2(img, cam_id: str, file: str) -> tuple[np.ndarray, np.ndarray]:

    if isinstance(img, str):
        img = cv2.imread(img, cv2.IMREAD_COLOR)

    rot_matrix = getRotationMatrix(cam_id, file, img.shape)

    rotated_img = cv2.warpAffine(img, rot_matrix, (2304, 2664), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    return rotated_img, rot_matrix

def invert_affine(rot_matrix: np.ndarray) -> np.ndarray:
    # Convert 2x3 affine to 3x3 matrix
    full_matrix = np.vstack([rot_matrix, [0, 0, 1]])
    inv_matrix = np.linalg.inv(full_matrix)
    return inv_matrix[:2, :]

def affine2d_to_rotation3d(affine2d: np.ndarray) -> np.ndarray:
    rotation3d = np.eye(3)
    rotation2d = affine2d[:, :2] # Extract 2x2 rotation part
    rotation3d[:2, :2] = rotation2d
    return rotation3d
