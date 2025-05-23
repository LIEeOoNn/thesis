import cv2 
import numpy as np 
from matplotlib import pyplot as plt 
import logging
import os
from typing import Union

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


def imreaddir(path: str, normalize_npy: bool = True) -> list[np.ndarray]:
    """
    Reads and loads all images from a given directory into a list of NumPy arrays.

    Args:
        path (str): Path to the directory containing image files.
        normalize_npy (bool, optional): Whether to normalize .npy files from [-1, 1] to [0, 1]. Defaults to True.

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
            images.append(cv2.imread(full_path, cv2.IMREAD_COLOR_RGB))
        elif ext == ".npy":
            img = np.load(full_path)
            if normalize_npy:
                img = (img + 1) / 2 
            images.append(img)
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
        #mask = cv2.imread(mask_img, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_img)
    else:
        mask = mask_img
    # Normalize to [0,1]
    mask_soft = mask / 255.0
    # Convert to 3-channel mask
    #mask_soft = np.repeat(mask_soft[:, :, np.newaxis], 3, axis=2)

    soft_mask_rgb = (rgb * mask_soft).astype(np.uint8)
    print("masked image")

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
    print("checked for output dir")
    if saveMode == 3:
        npy_output_dir = os.path.join(outputDir, "npy")
        os.makedirs(npy_output_dir, exist_ok=True)
    print("attempting to read directories") 
    images = imreaddir(inputDir)
    masks = imreaddir(masksDir) 
    files = sorted(os.listdir(inputDir))  

    '''for i, img in enumerate(images):
        for _, mask in enumerate(masks):'''
    for img, mask, file in zip(images, masks, files):
            softmask_img = softmask_rgb(img, mask) 
            softmask_bgr = cv2.cvtColor(softmask_img, cv2.COLOR_RGB2BGR)
            print(F"iteration {i}")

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
