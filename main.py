import open3d as o3d
import numpy as np

# Load point cloud
path = "pcd_normal.ply"
pcd_raw = o3d.io.read_point_cloud(path)

print(f"Loaded {len(pcd_raw.points)} points")
print("Has colors:", pcd_raw.has_colors())
print("Has normals:", pcd_raw.has_normals())

if len(pcd_raw.points) == 0:
    print("⚠️ Point cloud is empty!")
    exit()

# Get bounding box 
bbox = pcd_raw.get_axis_aligned_bounding_box()
extent = bbox.get_extent()
#print("Bounding box extent (x, y, z):", extent)

# Downsample the point cloud
#pcd_down = pcd_raw.voxel_down_sample(voxel_size=0.0001)
#print(f"After downsampling: {len(pcd_down.points)} points")

#if len(pcd_down.points) == 0:
#    print("⚠️ All points removed ")
#    exit()

# Remove statistical outliers
pcd_clean, ind = pcd_raw.remove_statistical_outlier(nb_neighbors=20, std_ratio=1.0)
print(f"After outlier removal: {len(pcd_clean.points)} points")

if len(pcd_clean.points) == 0:
    print("⚠️ All points removed as outliers.")
    exit()

# Save cleaned point cloud
#o3d.io.write_point_cloud("normal_clean.ply", pcd_clean, print_progress=True)
print('written')
# Visualize 
#o3d.visualization.draw_geometries([pcd_clean])
# setting normals 
colors = np.asarray(pcd_clean.colors)
normals = (colors - 0.5) * 2.0 # range [0,1] to [-1,1]
normals = normals / np.linalg.norm(normals, axis=1, keepdims=True) # normalize 
pcd_clean.normals = o3d.utility.Vector3dVector(normals)
print("trying to visualize after adding normals")
#o3d.visualization.draw_geometries([pcd_clean])
aabb = pcd_clean.get_axis_aligned_bounding_box()
print(f'aabb values: {aabb}')
aabb.color = (1, 0, 0) # red
obb = pcd_clean.get_oriented_bounding_box()
obb.color = (0, 1, 0) # green 
o3d.visualization.draw_geometries([pcd_clean, aabb, obb])
# surface reconstruction 
mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd_clean, depth=9)
print('mesh erstellt')

o3d.visualization.draw_geometries([mesh], mesh_show_back_face=False)
# rotate the mesh
rotation = mesh.get_rotation_matrix_from_xyz((np.pi,0,0))
mesh.rotate(rotation, center=(0,0,0))
print("trying to visualize after building mesh")
o3d.visualization.draw_geometries([mesh], mesh_show_back_face=False)

mesh_uniform = mesh.paint_uniform_color([0.9, 0.8, 0.9])
mesh_uniform.compute_vertex_normals()
print("trying to visualize after building uniform mesh")
o3d.visualization.draw_geometries([mesh_uniform], mesh_show_back_face=False)
