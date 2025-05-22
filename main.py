from helpers import * 

### Creating masked Rgb for all images of frame_00001 dir 
input_dir = "/home/student-peplau/thesis/GeoWizard/geowizard/input/capturestage/frame_00001/rgb"
output_dir = "/home/student-peplau/thesis/GeoWizard/geowizard/input/capturestage/frame_00001/masked_rgb"
masks_dir = "/home/student-peplau/thesis/GeoWizard/geowizard/input/capturestage/frame_00001/mask" 
print(os.listdir(input_dir))
print(os.listdir(masks_dir))
softmask_dir(input_dir, output_dir, masks_dir)
print(os.listdir(output_dir))
