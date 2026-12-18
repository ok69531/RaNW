# RaNW
Source code for RaNW, a self-explainable graph neural network with a Nadaraya-Watson prediction head, with pytorch and torch_geometric.

RaNW learns the importance of every edge, encodes the selected subgraph (the rationale), and predicts the label by kernel-weighted
voting over the rationales of labeled reference graphs. It supports single-label graph classification.


## Requirements & Installation
The code is written in Python 3.9. The experiments were run on Linux with CUDA 11.8.

1. Clone the Git repository.
2. Install a compatible version of Python and make an environment.
```
conda create -n ranw python=3.9
conda activate ranw
```
3. Install PyTorch, torch-scatter, and torch-sparse, then the other dependencies from the requirements file.
```
# CUDA 11.8
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
pip install torch_scatter==2.1.2 torch_sparse==0.6.18 -f https://data.pyg.org/whl/torch-2.0.1+cu118.html

# CPU
pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu
pip install torch_scatter==2.1.2 torch_sparse==0.6.18 -f https://data.pyg.org/whl/torch-2.0.1+cpu.html

pip install -r requirements.txt
```
Please follow the links below to install PyTorch, torch-scatter, and torch-sparse with other CUDA versions:
- https://pytorch.org/
- https://data.pyg.org/whl/

The baseline TopInG additionally needs `graph_tool` (`conda install -c conda-forge graph-tool`) and a C++ compiler; see
[toping/README.md](toping/README.md). The other models run without them.


## Basic Usage
### Datasets
All datasets are stored in `dataset/` (`--data_root`). Most of them are downloaded or generated on first use:

- Downloaded: MUTAG, Mutagenicity, NCI1, PROTEINS, DD, IMDB-BINARY, IMDB-MULTI, COLLAB, REDDIT-BINARY (TUDataset), benzene (GraphXAI)
- Generated: spmotif (`--bias` sets the spurious correlation), BA-HouseGrid, BA-HouseAndGrid, BA-HouseOrGrid
- BA-2motif must be downloaded manually:
```
mkdir -p dataset/BA-2motif/raw
curl -L -o dataset/BA-2motif/raw/BA-2motif.pkl https://raw.githubusercontent.com/flyingdoog/PGExplainer/master/dataset/BA-2motif.pkl
```

The datasets are split at random into 80 / 10 / 10 % by the run seed; spmotif has fixed splits.

### Training and evaluation
`ranw_main.py` trains RaNW with 10 seeds (`--num_runs`), keeps the checkpoint with the best validation accuracy, and reports the
test accuracy and, for datasets with a ground-truth rationale, the interpretation AUC (mean and standard deviation over seeds).
Run it from the repository root:
```
python ranw_main.py --dataset BA-2motif
python ranw_main.py --dataset spmotif --bias 0.5
```
The tuned hyperparameters of each dataset in [configs/ranw.py](configs/ranw.py) are applied automatically; command-line flags
override them. The main arguments of RaNW are
- `--num_reference_graphs`: reference graphs per training graph, drawn from the other graphs of the mini-batch (`all` = all of them)
- `--num_eval_references`: reference graphs of the validation / test graphs, drawn once from the training split
- `--kernel_tau`, `--kernel_output_dim`: bandwidth and output dimension of the Gaussian kernel
- `--nw_smoothing`: smoothing constant of the Nadaraya-Watson estimate
- `--prior_weight`, `--prior_loss_coef`: weight and coefficient of the mixture prior on the edge importance

More detailed arguments are summarized in [module/argument.py](module/argument.py) and
[module/ranw_argument.py](module/ranw_argument.py).

The checkpoints and per-seed results are saved in `saved_model/ranw_gin/<dataset>` (spmotif: `spmotif_bias<b>`):
```python
import torch
ckpt = torch.load('saved_model/ranw_gin/BA-2motif', map_location='cpu')
ckpt['test_accs'], ckpt['interp_aucs'], ckpt['params_dict']   # one entry per seed
```

### Baselines
The baselines are run from inside their own directory and save their checkpoints in `saved_model/<baseline>/`:
```
cd gsat
python gsat_main.py --dataset BA-2motif                    # 10 seeds
python gsat_one_run.py --dataset BA-2motif --run_seed 0    # a single seed
```
`gmt`, `dir`, `ciga`, `cal`, `cal_plus`, `icl`, and `toping` work the same way (`<name>_main.py`, `<name>_one_run.py`).

### Hyperparameter tuning
```
python ranw_tuning.py --dataset BA-2motif
```
This runs a [Weights & Biases](https://wandb.ai) sweep and needs an API key in `wandb_key.txt` at the repository root (ignored by
git). The criterion is the validation interpretation AUC for datasets with a ground-truth rationale and the validation accuracy
otherwise.

<!-- ### Reproducing the experimental results
- Benchmark datasets: `ranw_main.py` and `<baseline>_main.py` for every dataset.
- Context-swap simulation, number of reference graphs, head ablation (RaNW-MLP), frozen encoder:
  [simulation/README.md](simulation/README.md).
- Score distributions and hyperparameter sensitivity: [analysis/README.md](analysis/README.md).
- Drawings of the selected subgraphs: [visualization/README.md](visualization/README.md).

Runs with the same seed can differ slightly, because multi-threaded operations are not deterministic. Setting
`OMP_NUM_THREADS=1` made repeated CPU runs identical in our tests. -->


## Components
```
├── model
│   ├── ranw_model.py
│   ├── mlp_model.py
│   ├── xgnn.py
│   ├── encoder.py
│   └── conv_layers.py
├── module
│   ├── argument.py
│   ├── ranw_argument.py
│   ├── load_dataset.py
│   ├── interpretation.py
│   ├── zinc_interpretation.py
│   ├── feature_expansion.py
│   └── utils.py
├── configs
│   └── ranw.py
├── spmotif_gen
├── gsat, gmt, dir, ciga, cal, cal_plus, icl, toping
├── simulation
│   ├── data
│   ├── models
│   ├── metrics
│   ├── experiments
│   ├── tuning
│   ├── unsupervised
│   ├── plots
│   ├── tests
│   └── main.py
├── analysis
├── visualization
├── ranw_main.py
├── ranw_tuning.py
├── requirements.txt
├── README.md
└── .gitignore
```
- model/ranw_model.py: RaNW (edge importance, Gaussian kernel, Nadaraya-Watson head) and its training/evaluation functions
- model/mlp_model.py: RaNW-MLP, RaNW with an MLP classifier instead of the Nadaraya-Watson head (ablation)
- model/xgnn.py, encoder.py, conv_layers.py: edge-importance estimator, mixture prior, and GNN encoder used by RaNW
- module/argument.py, ranw_argument.py: set of arguments
- module/load_dataset.py: dataset loading and train/validation/test split
- module/interpretation.py, zinc_interpretation.py: interpretation metrics
- module/feature_expansion.py, utils.py: node features for datasets without them, seed and checkpoint utilities
- configs/ranw.py: tuned hyperparameters of RaNW per dataset
- spmotif_gen: generator of the SPMotif dataset
- gsat, gmt, dir, ciga, cal, cal_plus, icl, toping: baselines (GSAT, GMT, DIR, CIGA, CAL, CAL+, ICL, TopInG)
- simulation: context-swap simulation (data generation, training, tuning, metrics, figures, tests)
- analysis: score distributions and hyperparameter sensitivity
- visualization: drawings of the subgraphs selected by the models
- ranw_main.py: script for training and evaluating RaNW
- ranw_tuning.py: script for hyperparameter tuning of RaNW
- requirements.txt: dependencies for this repository
