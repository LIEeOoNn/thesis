import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt

def visualize_structured():
    h, w = 100, 100
    xx, yy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    zz = np.sin(xx**2 + yy**2)

    points = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    colors = (zz - zz.min()) / (zz.max() - zz.min())
    colors = np.tile(colors.reshape(-1, 1), (1, 3))
    pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.visualization.draw_geometries([pcd], window_name="Structured Point Cloud")

    return zz

def visualize_unstructured():
    num_points = 1000
    theta = np.random.rand(num_points) * 2 * np.pi
    phi = np.random.rand(num_points) * np.pi
    r = 1.0 + 0.1 * np.random.randn(num_points)

    x = r * np.sin(phi) * np.cos(theta)
    y = r * np.sin(phi) * np.sin(theta)
    z = r * np.cos(phi)

    points = np.stack([x, y, z], axis=1)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(np.random.rand(num_points, 3))

    o3d.visualization.draw_geometries([pcd], window_name="Unstructured Point Cloud")

def show_image_rep(depth_map):
    plt.figure(figsize=(6, 6))
    plt.imshow(depth_map, cmap='gray')
    plt.title("Image Representation (Depth Map)")
    plt.axis('off')

# Run everything
depth_map = visualize_structured()        # Structured point cloud
show_image_rep(depth_map)      # Grayscale image of the depth
visualize_unstructured()                  # Unstructured point cloud
