#!/bin/bash

# Default values 
input_dir=""
output_dir=""
ensemble_size=3
denoise_steps=10
seed=0
domain="indoor"
drop="geowizOutputs"

# Parse arguments like in=..., out=..., ens=..., denoise=..., seed=..., domain=...
for arg in "$@"; do
    case $arg in
        in=*) input_dir="${arg#*=}" ;;
        out=*) output_dir="${arg#*=}" ;;
        ens=*) ensemble_size="${arg#*=}" ;;
        denoise=*) denoise_steps="${arg#*=}" ;;
        seed=*) seed="${arg#*=}" ;;
        domain=*) domain="${arg#*=}" ;;
        drop=*) drop="${arg#*=}" ;;
        *) echo "Warning: Unknown argument $arg" ;;
    esac
done

# mandatory inputs 
if [[ -z "$input_dir" ]]; then 
	echo "Error: input_dir (in=...) is missing"
	exit 1 
fi 
if [[ -z "$output_dir" ]]; then 
	echo "Error: input_dir (out=...) is missing"
	exit 1 
fi

# running python 
python run_infer.py \
    --input_dir "$input_dir" \
    --output_dir "$output_dir" \
    --ensemble_size "$ensemble_size" \
    --denoise_steps "$denoise_steps" \
    --seed "$seed" \
    --domain "$domain"

# Change to the output directory
cd "$output_dir" || { echo "Output dir not found!"; exit 1; }

# Rename the normals_colored directory
if [ -d "normals_colored" ]; then
  mv normals_colored normals
else
  echo "normals_colored directory not found!"
  exit 1
fi

# Convert all .png files in normals_jpeg to .jpeg
cd normals || { echo "Failed to enter normals!"; exit 1; }

for file in *.png; do
  [ -f "$file" ] || continue  # Skip if no .png files
  ffmpeg -y -i "$file" "${file%.png}.jpeg"
done


# deleting depth stuff because for now not needed 
# rm -rf "${output_dir}/depth_colored"
# rm -rf "${output_dir}/depth_npy"
# rm -rf "${output_dir}/normal_npy"

# upload the output
# rclone copy "${output_dir}/normal_colored" geowizDropbox:"${drop}" --progress 

# e.g. usage 
# ./make_infer.sh \
#   in=input/capturestage/frame_00001/rgb \
#   out=output/frame_00001_10_50_rgb \
#   ens=10 \
#   denoise=50 \
#   domain="indoor" \ 
#   drop=frame_00001_10_50_rgb \
