# Deep Normal Maps for the VCI Telepresence System

**Leon Peplau** · BSc Computer Science · University of Bonn · October 2025

Can we smooth the blocky shading on a reconstructed 3D subject without increasing the mesh resolution? For my bachelor's thesis, I integrated two pretrained surface normal estimators into RIFTCast and compared the resulting shading, angular error and processing time.

| Lambertian shading | Surface normals |
|:---:|:---:|
| ![Animated comparison of shading on a reconstructed subject](video/lambertFast.gif) | ![Animated comparison of surface normals on the same reconstruction](video/normalsFast.gif) |

## Results

Both models produced smoother shading than geometry-derived normals. **DSINE processed images about 12.2× faster than GeoWizard** with comparable angular accuracy against the geometry-derived reference.

| Model | Time per image | Time per 35-view frame |
|---|---:|---:|
| DSINE | 1.14 s | 39.9 s |
| GeoWizard | 13.95 s | ~8 min 8 s |

The benchmark covered 250 frames with 35 camera views each on Ubuntu with an NVIDIA GeForce RTX 3090 (24 GB). These are offline processing times from the thesis (Table 4.2). Even the faster model took nearly 40 seconds per frame, so live inference remains an open problem.

## My contribution

I adapted the input images and camera calibration for each model, aligned the predicted normals to a common coordinate convention and combined predictions across views for fragment shading in RIFTCast. This let me change how the surface responds to light while keeping the reconstructed mesh fixed.

| Pipeline stage | Where to look |
|---|---|
| Input preparation and batch inference | [Python helpers](helper.py) · [DSINE](run_dsine.py) · [GeoWizard](run_geowiz.py) |
| Loading the multi-view data | [DatasetImporter.cpp](vci/RIFTCast/RIFTCast/src/riftcast/_C/src/DatasetImporter.cpp) |
| Interactive comparison | [RIFTCast application](vci/RIFTCast/src/RIFTCast_app/source.cpp) |
| Experiments and analysis | [Research notebook](everything.ipynb) |

## Running the experiments

Start with the [reproduction guide](docs/reproduction.md) for environments, data, inference commands and viewer controls. The batch scripts contain workstation-specific paths and remove some working directories. **Use a separate working copy of the data** and check paths before running them.

## Credits

The project builds on [RIFTCast](vci/RIFTCast/README.md), [DSINE](DSINE/README.md) and [GeoWizard](GeoWizard/README.md). Their original authors developed the framework and models. See the [BibTeX references](docs/references.bib) and each project's licensing terms.
