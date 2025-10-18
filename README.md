## Abstract 
Telepresence relies on high-quality geometry and shading to convey realistic and immersive experiences. 
However, normals derived directly from reconstructed geometry, such as those from marching cubes, often produce blocky and unnatural shading. 
While increasing the mesh resolution can reduce these artifacts, it drastically increases computational cost, making it unsuitable for real-time systems such as RIFTCast.
<br><br>
This thesis explores the integration of learning-based normal prediction into the RIFTCast telepresence pipeline to improve shading realism. 
We compare two state-of-the-art approaches: GeoWizard, a generative foundation model for zero-shot geometry estimation, and DSINE, a task-specific neural network optimized for surface normal prediction. 
Predicted normal maps from both models are fused across multiple camera views and used to replace geometry-derived normals for fragment shading.
<br><br>
Quantitative and qualitative evaluations demonstrate that both models produce smoother and visually superior shading compared to geometry-derived normals. 
DSINE achieves comparable accuracy to GeoWizard while being over ten times faster, making it more suitable for real-time telepresence applications. 
The results highlight the potential of integrating learned surface normals into interactive telepresence systems, bridging the gap between geometric reconstruction and dynamic telepresence.

## Demo 
Smoother shading: <br>
![shading](video/lambertFast.gif)<br>
Normals comparison: <br>
![normals](video/normalsFast.gif)


## Setup  
We need three conda enviorments which are under [env](conda_environments)
### GeoWizard
```bash
conda env create -f geowiz_env.yml
conda activate geowiz
```
### DSINE
```bash
conda env create -f dsine_env.yml
conda activate geowiz
```
### RIFTCast
```bash
conda env create -f riftcast.yml
conda activate geowiz
```

### BonnTeleBench001 (dataset)
Downlaod the dataset from [here](https://huggingface.co/datasets/LIEeOoNn/thesis/tree/main) and move it to [vci_datasets](vci_datasets).

## Usage 
### GeoWizard
```bash
$ cd /thesis/GeoWizard/geowizard
$ python run_infer.py \
    --input_dir ${input path} \
    --output_dir ${output path} \
    --ensemble_size ${ensemble size} \
    --denoise_steps ${denoising steps} \
    --seed ${seed} \
    --domain ${data type}
```
### DSINE
```bash
$ cd /thesis/DSINE/projects/dsine/
$ python test_minimal.py \
    ./experiments/exp001_cvpr2024/dsine.txt \
    --input_dir ${input path} \
    --intrinsic_dir ${intrinsic_dir}
```

Someone can use the [run_dsine](run_dsine.py) or [run_geowiz](run_geowiz.py) file,
through changing the paths and parameters there. 
Make sure to use the right conda env.

### RIFTCast
```
$ cd /thesis/vci/RIFTCast 
$ cmake . -B build  or cmake -DCMAKE_BUILD_TYPE=Debug . -B build // debug info
$ cmake --build build --parallel --target RIFTCast_app
$ ./bin/RIFTCast_app
``` 
When running RIFTCast_app, pressing `N` switches between DSINE and GeoWizard normals.


## Citations 
@misc{geowiz,
      title={GeoWizard: Unleashing the Diffusion Priors for 3D Geometry Estimation from a Single Image}, 
      author={Xiao Fu and Wei Yin and Mu Hu and Kaixuan Wang and Yuexin Ma and Ping Tan and Shaojie Shen and Dahua Lin and Xiaoxiao Long},
      year={2024},
      eprint={2403.12013},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2403.12013}, 
} <br><br>
@misc{dsine,
      title={Rethinking Inductive Biases for Surface Normal Estimation}, 
      author={Gwangbin Bae and Andrew J. Davison},
      year={2024},
      eprint={2403.00712},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2403.00712}, 
} <br><br>
@inproceedings{riftcast,
    title = {RIFTCast: A {Template}-{Free} {End}-to-{End} {Multi}-{View} {Live} {Telepresence} {Framework} and {Benchmark}},
    author = {Zingsheim, Domenic and Plack, Markus and Dr{\" o}ge, Hannah and Pfeifer, Janelle and Stotko, Patrick and Hullin, Matthias B. and Klein, Reinhard},
    booktitle = {ACM {Multimedia}},
    year = {2025},
    month = {8},
    doi = {10.1145/3746027.3754789},
}