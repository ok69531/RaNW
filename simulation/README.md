# Context-swap simulation

Does the learned rationale stay reliable when the context around it changes? Run all commands from the repository root.

## Data (`data/`)

Every graph is a **core motif** joined by one bridge edge to a **context graph** of 25 nodes. The label is the motif: House (0),
Cycle (1) or Crane (2). The ground-truth rationale is the set of core edges. Node features are constant.

* **Seen contexts** (training): ER, BA, WS. **Unseen contexts** (test only): Tree, random geometric graph (RGG), stochastic block
  model (SBM). All but the Tree have an average degree of about 4.
* In training and validation the context is correlated with the class: each class has its matched Seen context (House-ER, Cycle-BA,
  Crane-WS) with probability `rho = 0.9` and one of the other two with probability 0.05 each.
* Each of the 180 test cores is placed in all six contexts (1080 test graphs).
* The dataset depends on `--data_seed` only. It is built once, cached in `output/datasets/`, and shared by all models and seeds.
  `sanity_checks.py` verifies it before every training.

## Metrics (`metrics/`)

Reported separately for the Seen and the Unseen contexts, as mean and standard deviation over the training seeds.

* **Interpretation AUC**: per-graph ROC-AUC of the edge scores against the core edges, averaged over graphs.
* **Recall@k**: share of the core edges among the top-k edges of a graph, k = the number of core edges.
* **Consistent Recall@k**: share of the core edges that are among the top-k edges in all three contexts of a setting, averaged over the
  test cores. `evaluate_recall_consistency.py` also reports the pairwise variant.
* Accuracy and Context Sensitivity are saved as diagnostics.

The two directed copies of an edge are averaged, all edges of the graph compete for the top k, and ties are broken by a fixed
random permutation.

## Training and evaluation

```bash
python -m simulation.main --model ranw        # also: cal calplus ciga dir gmt gsat icl toping ranwmlp
python -m simulation.main --model toping --epochs 60 --batch_size 32
python -m simulation.main --model gsat --mode smoke      # pipeline check: tiny data, 1 seed, 3 epochs
```

Each model is trained with 10 seeds (`--num_runs`) and its tuned hyperparameters, `tuning/results/{model}/best_hparams.json`.
TopInG has no tuned file and runs with its own defaults; the second command gives the epochs and batch size used for it.

`--num_reference_graphs K` sets the number of reference graphs of RaNW (default: the tuned value, 64). For the reference-count
figure, train RaNW once per K:

```bash
for K in 2 4 8 16 32 64 128; do python -m simulation.main --model ranw --num_reference_graphs $K; done
```

## Figures and tables

```bash
python -m simulation.plot_context_swap                         # main figure and table, reference-count figure, example graph
python -m simulation.evaluate_recall_consistency --all-models  # Recall@k, Pairwise and Triple Consistent Recall@k
python -m simulation.compare_heads                             # RaNW against RaNW-MLP
python -m simulation.evaluate_ranw_accuracy                    # accuracy recomputed from the saved RaNW checkpoints
python -m simulation.reference_visualization                   # test graphs with their most similar reference graphs
python -m simulation.plot_tsne                                 # t-SNE of the graph embeddings, RaNW and RaNW-MLP
```

They read the results of `simulation.main`; models without results are skipped by `plot_context_swap`.

## Hyperparameter tuning (`tuning/`)

```bash
python -m simulation.tuning --model gsat --num_trials 30
python -m simulation.tuning --model gsat --num_trials 30 --backend wandb    # key in wandb_key.txt
python -m simulation.tuning --model ranwmlp --num_trials 30                 # after RaNW, whose encoder values it inherits
```

Random search over `tuning/spaces.py`. A trial is scored by the mean validation interpretation AUC over 3 seeds; the test graphs are
not used. The best trial replaces `tuning/results/{model}/best_hparams.json` if it beats the stored value; delete the file to
tune from scratch. This is required for `ciga` and `ranwmlp`, whose files hold the hyperparameters of the reported runs without a
tuning score.

## Frozen-encoder experiments (`unsupervised/`)

The GIN encoder is pre-trained as a graph autoencoder and frozen; only the edge importance and the head are trained. Run in this
order, after `simulation.main` for `ranw` and `ranwmlp`, whose saved configurations the tuning script reads:

```bash
python -m simulation.unsupervised.train                # graph autoencoder -> unsupervised/output/encoder.pt
python -m simulation.unsupervised.tuning               # grid search for both heads
python -m simulation.unsupervised.plot_tsne_frozen     # final runs and t-SNE figures
python -m simulation.unsupervised.oracle_analysis      # embeddings of full graphs, random subgraphs and true rationales
python -m simulation.analyze_odds                      # log-odds by class and context, end-to-end and frozen models
```

## Outputs

```
output/datasets/context_swap_seed{s}_{hash}.pt
output/context_swap/{model}/        RaNW: ranw/refs_{K}/, RaNW-MLP: ranw_mlp/
    raw_results.csv                 one row per seed
    summary.csv                     mean / std over seeds
    attribution_raw_test.pkl        edge scores of the test graphs
    configs/seed{S}.json, checkpoints/seed{S}.pt
output/context_swap/                context_swap_{summary,all_models_raw}.csv, context_swap_table.{tex,md}, figures/
```

## Tests

```bash
python -m simulation.tests.test_consistent_recall          # or any other module of simulation/tests
```
