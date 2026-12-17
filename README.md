
# MHC-Flow
Structure-based Equivariant Flow Matching Models for cancer immunotherapy

## Overview

Equivariant Flow Matching Model for generating peptide-MHC structures.

Note: This project is under active development and is not yet production-ready.

This is a joint project between the labs of Erik Bekkers at the University of Amsterdam and Li Xue at Radboud University Medical Center (Radboudumc).

## Dataset
### 8K SwiftMHC dataset

```
wget -O /<repo/name>/data.tar.xz https://zenodo.org/records/14968656/files/swiftmhc-supplementary-data-8k-v1.tar.xz?download=1
tar -xvf /<repo/name>/data.tar.xz
```

### MHC-Diff 100K dataset

Place the downloaded [MHC-Diff 100K ZIP](https://doi.org/10.5281/zenodo.18456927)
in the repository root and run:

```sh
bash setup_mhc_flow_amd.sh --prepare-100k
```

The script extracts the release to `data/mhc-diff-100k-v1.0` and unpacks the
nested cluster 2 ZIP. Use `MHC_100K_ARCHIVE=/path/to/archive.zip` if the download
is elsewhere. The same step runs during the full AMD setup when the archive
is present. Both 100K configs read the extracted files directly. The loader
also accepts the older `100k_train.hdf5`, `100k_valid.hdf5`, and `100k_test.hdf5`
files.

The released recipe assigns 94,320 structures to training (clusters 1, 2, 5, 8, 9,
10), 2,415 to validation (cluster 7), and 4,007 to testing (clusters 3, 4, 6).
The test set includes 72 experimental structures. This is a G-domain-cluster
holdout. The upstream sample metadata assigns some of the same allele labels
to different clusters, including HLA-A*31:01 in both the training and test
splits. [Upstream sample-to-allele metadata](https://github.com/X-lab-3D/MHC-Diff/blob/main/data_processing/file_allele_gdomain_cluster_20250926_160505.tsv)

The supplied config runs Cα structure prediction with flow matching and EGNN.

```sh
python train.py --config configs/new_config_100k.yml
python test.py --config configs/new_config_100k.yml
```

## Standalone SwiftMHC training

```sh
python train_swiftmhc.py --config configs/swiftmhc_8k.yml
python train_swiftmhc.py --config configs/swiftmhc_100k.yml
```

These configs use the original SwiftMHC predictor, loss functions, and early
stopping rule. They train in float32 with Adam, a batch size of 16, a learning
rate of 0.001, and gradient clipping at 0.5. Phase 1 trains with binding affinity,
FAPE, and torsion losses for up to 1,000 epochs. Phase 2 starts from the best
validation weights and adds structural violations for up to 100 epochs. Each
phase has its own early stopping history and saves its best weights. The runner
evaluates the final selected checkpoint on the test split and saves it as
`best-predictor.pth`. [SwiftMHC training source](https://github.com/rooshutter/swiftmhc/tree/e2fd18ae3929eca82908cd016ccc89cda0ec42eb)

The 8K config uses SwiftMHC's zero-based folds and the original PANDORA training
and validation files under `preprocessed/`. Test evaluation uses the held-out
PANDORA and X-ray cluster. The 100K config uses the released MHC-Diff recipe.
Its raw X-ray records are converted to SwiftMHC inputs when loaded. These
records contribute structural targets only, and the original HLA-A*02:01
cross-attention mask is mapped onto their MHC sequence by alignment.

To evaluate a previously trained checkpoint, add `--test-only` and optionally
`--checkpoint path/to/model.pth` to the corresponding command.

## Installation

To set up the environment, please follow the instructions carefully. **Ensure that you install the packages in the correct versions and in the specified order. Installing them out of order can result in package conflict issues.**

1. **Create a new conda environment**:  
   ```sh
   conda create --yes --name mol python=3.10 numpy matplotlib
   conda activate mol
   ```

2. **Install PyTorch with CUDA support**:  
   ```sh
   conda install pytorch==1.13.1 pytorch-cuda=11.7 -c pytorch -c nvidia -y
   ```

3. **Install PyG (PyTorch Geometric)**:  
   ```sh
   conda install pyg==2.3.1 -c pyg -y
   ```

4. **Install additional PyG dependencies**:  
   ```sh
   pip3 install torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-1.13.1+cu117.html
   ```  
   (Note: This step may take some time.)

5. **Install other Python packages**:  
   ```sh
   pip3 install wandb
   pip install h5py
   pip3 install pytorch_lightning==1.8.6
   conda install -c conda-forge biopython=1.79
   pip install prody
   pip install pandas
   ```
6. **Install Openfold**
   ```
   git clone https://github.com/aqlaboratory/openfold.git

   cd openfold
   
   scripts/install_third_party_dependencies.sh
   #or 
   pip install --user --no-build-isolation .
   ```

## 📁 Configuration

All training and inference runs are controlled via YAML config files:

**1. MHC-Flow**
```
configs/flow_config.yml
```

**2. MHC-Diff**
```
configs/new_config.yml
```

The main file containing the Flow Matching code is:
```
model/flow_matching_model_all_atom.py
```

The key parameters are grouped as follows:

### 🔧 General Training Parameters

| Parameter     | Description                               |
| ------------- | ----------------------------------------- |
| `logdir`      | Output directory for logs and checkpoints |
| `project`     | Project name (e.g. for Weights & Biases)  |
| `run_name`    | Run identifier                            |
| `entity`      | WandB user or team                        |
| `num_epochs`  | Max number of training epochs             |
| `device`      | Device to train on (e.g. `cuda`)          |
| `gpus`        | Number of GPUs                            |
| `batch_size`  | Training batch size                       |
| `lr`          | Learning rate                             |
| `num_workers` | Data loading workers                      |

---

### 🧪 Task Configuration

| Parameter                      | Description                                        |
| ------------------------------ | -------------------------------------------------- |
| `task_params.features_fixed`   | Whether node features are fixed (True = fixed)     |
| `task_params.confidence_score` | Whether to compute a confidence score (False = no) |

---

### 📚 Dataset Configuration

| Parameter                     | Description                       |
| ----------------------------- | --------------------------------- |
| `data_dir`                    | Path to training/validation data  |
| `dataset`                     | Dataset identifier                |
| `dataset_params.num_atoms`    | Max number of atoms per structure |
| `dataset_params.num_residues` | Max number of residues            |
| `dataset_params.norm_values`  | Feature normalization factors     |

---

### 🌀 Generative Model Parameters

| Parameter                                       | Description                                               |
| ----------------------------------------------- | --------------------------------------------------------- |
| `generative_model`                              | Type of model (e.g. `flow_matching_all_atom`)              |
| `generative_model_params.timesteps`             | Number of steps                                 |
| `generative_model_params.position_encoding`     | Use positional encoding                                   |
| `generative_model_params.position_encoding_dim` | Dimensionality of PE                                      |
| `generative_model_params.com_handling`          | How to handle center-of-mass (`peptide`, `protein`, etc.) |
| `generative_model_params.sampling_stepsize`     | Step size for reverse sampling                            |
| `generative_model_params.noise_scaling`         | Optional custom noise schedule                            |
| `generative_model_params.high_noise_training`   | Enable training with more noise                           |

---

### 🧠 Architecture Parameters

| Parameter                                                 | Description                                       |
| --------------------------------------------------------- | ------------------------------------------------- |
| `architecture`                                            | Model type (e.g. `egnn`)                          |
| `network_params.conditioned_on_time`                      | Whether to use time embedding                     |
| `network_params.joint_dim`                                | Joint latent dim for ligand + protein             |
| `network_params.hidden_dim`                               | Hidden layer dim                                  |
| `network_params.num_layers`                               | Number of layers                                  |
| `network_params.edge_embedding_dim`                       | Dim of edge features                              |
| `network_params.edge_cutoff_ligand`                       | Cutoff for ligand-ligand edges                    |
| `network_params.edge_cutoff_pocket`                       | Cutoff for pocket-pocket edges                    |
| `network_params.edge_cutoff_interaction`                  | Cutoff for ligand-pocket edges                    |
| `network_params.attention`, `tanh`, `sin_embedding`, etc. | EGNN-specific flags                               |
| `network_params.aggregation_method`                       | Method for node aggregation (`sum`, `mean`, etc.) |
| `network_params.reflection_equivariant`                   | Toggle reflection equivariance                    |

---

### 📈 Evaluation and Sampling

| Parameter                | Description                               |
| ------------------------ | ----------------------------------------- |
| `checkpoint`             | Path to trained model checkpoint          |
| `num_samples`            | Number of samples per input               |
| `sample_batch_size`      | Batch size during sampling                |
| `sampling_without_noise` | If true, performs deterministic denoising |
| `sample_savepath`        | Output directory for sampled structures   |

---

## 🏋️ Training

To train locally:

```bash
python train.py --config configs/flow_config.yml
```

To train on a cluster using SLURM (e.g. in a job script):

```bash
srun python -u train.py --config /absolute/path/to/flow_config.yml
```

---

## 🧪 Inference / Structure Generation

To generate samples from a trained model:

```bash
python test.py --config configs/flow_config.yml
```

Or on a cluster:

```bash
srun python -u test.py --config /absolute/path/to/flow_config.yml
```

Note: this README is based on the README of MHC-Diff.
