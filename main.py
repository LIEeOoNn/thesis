from helpers import * 

### Creating masked Rgb for all images of frame_00001 dir 
input_dir = "~/thesis/GeoWizard/geowizard/input/capturestage/frame_00001/rgb"
output_dir = "~/thesis/GeoWizard/geowizard/input/capturestage/frame_00001/masked_rgb"
softmask_dir(input_dir, output_dir)
print(os.listdir(output_dir))