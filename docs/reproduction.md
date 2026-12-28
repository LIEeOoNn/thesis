# Reproducing the normal map experiments

[Project overview](../README.md)

These instructions describe the thesis setup on Ubuntu with an NVIDIA GPU. Start each command block at the repository root in a shell with Conda initialized. The exported environments reflect the original workstation. Check any local package paths and remove machine-specific prefix entries from your local copies if needed.

## 1. Prepare the data

Download [BonnTeleBench001](https://huggingface.co/datasets/LIEeOoNn/thesis/tree/main) into [vci_datasets](../vci_datasets) without overwriting existing calibration files. Keep the originals separate from inference outputs.

The examples below use absolute paths. Replace the sample paths with your own. Use a fresh directory for GeoWizard output.

```bash
export INPUT_DIR=/path/to/input/images
export INTRINSIC_DIR=/path/to/camera/intrinsics
export OUTPUT_DIR=/path/to/new/geowizard/output
```

## 2. Run a small sample

### DSINE

Follow the [DSINE instructions](../DSINE/README.md) to obtain the weights. Set the checkpoint path in [dsine.txt](../DSINE/projects/dsine/experiments/exp001_cvpr2024/dsine.txt) to your local copy. Pair each input PNG with a camera intrinsics file of the same stem, for example `0001.png` and `0001.txt`.

```bash
conda env create -f conda_environments/dsine_env.yml
conda activate dsine
cd DSINE/projects/dsine
python test_minimal.py ./experiments/exp001_cvpr2024/dsine.txt \
    --input_dir "$INPUT_DIR" --intrinsic_dir "$INTRINSIC_DIR"
```

### GeoWizard

See the [GeoWizard instructions](../GeoWizard/README.md) for model dependencies. The following settings are an example for indoor images.

```bash
conda env create -f conda_environments/geowiz_env.yml
conda activate geowiz
cd GeoWizard/geowizard
python run_infer.py --input_dir "$INPUT_DIR" --output_dir "$OUTPUT_DIR" \
    --ensemble_size 3 --denoise_steps 10 --seed 0 --domain indoor
```

## 3. Process multiple views

Review [run_dsine.py](../run_dsine.py), [run_geowiz.py](../run_geowiz.py) and [helper.py](../helper.py) before scaling up. Adjust input, temporary and output paths for your machine. Some steps delete directories, so point them only at disposable working data. Use the matching Conda environment for each model. Check one frame across cameras before processing the entire sequence.

## 4. Compare the results in RIFTCast

Install the native dependencies listed in the [RIFTCast guide](../vci/RIFTCast/README.md). Check that the dataset and predicted normal paths match your local layout. For a debug build, append `-DCMAKE_BUILD_TYPE=Debug` to the configure command.

```bash
conda env create -f conda_environments/riftcast_env.yml
conda activate riftcast
cd vci/RIFTCast
cmake -S . -B build
cmake --build build --parallel --target RIFTCast_app
./bin/RIFTCast_app
```

Press **N** in the viewer to switch between DSINE and GeoWizard normals.
