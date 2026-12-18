# CIGA: Causality Inspired Invariant Graph LeArning

A port of [LFhase/CIGA](https://github.com/LFhase/CIGA) (Chen et al., NeurIPS 2022; `models/ciga.py`, `models/losses.py` and the
training objective of `main.py`, commit `454801108737`) to the datasets, splits and checkpoint format of this repository. Single-label graph classification only (`--task reg`
raises `NotImplementedError`). Run the scripts from inside `ciga/`.

    cd ciga
    python ciga_main.py    --dataset BA-2motif --contrast 4 --spu_coe 0          # CIGAv1: CE + contrastive
    python ciga_main.py    --dataset BA-2motif --contrast 4 --spu_coe 1          # CIGAv2: + hinge
    python ciga_one_run.py --dataset BA-2motif --run_seed 0                      # a single seed

## Method as implemented

1. **Featurizer / rationale.** `h = GNN(G)`; every directed edge entry gets the raw score `s = edge_att([h_u, h_v])` (an MLP, no sigmoid:
   the same kind of score as DIR's). The invariant subgraph `G_c` keeps the `ceil(r * #edges)` highest-scored edges of each graph
   (`--r`, 0.25 by default; `r < 0`: the whole graph), `G_s` is the rest.
2. **Classifier.** `y_c = f(G_c)`, where the message of every edge `e` is weighted by `sigmoid(s_e)` (PyG's explain mode: `set_masks`);
   the second head predicts `y_s` from the spurious subgraph (weights `sigmoid(-s_e)`; its representation is detached).
3. **Objective** (`ciga_model.ciga_loss`, the batch loss of `main.py`):

       L = CE(y_c, y) + contrast * L_contrast + spu_coe * L_hinge

   * `L_contrast` -- the supervised contrastive loss of the representations of the invariant subgraphs (`get_contrast_loss`, `mul`
     sampling; representations L2-normalised, temperature `--contrast_t`): the positives of a graph are the other graphs of the mini-batch
     with its label. `--contrast` is the alpha of the paper (CIGAv1).
   * `L_hinge` -- the mean of `CE(y_s, y)` over the graphs whose spurious-subgraph loss exceeds the loss of their invariant subgraph.
     `--spu_coe` is the beta of the paper (CIGAv2; `0` = off).

   The objectives of the comparison methods in the original `main.py` (IRM, V-REx, EIIL, DIR, GIB, ASAP, ERM) are not ported.
4. **Training / selection** (`ciga_train.train_one_seed`, the loop of `main.py`): Adam, `--epoch 400`, the validation accuracy after every
   epoch, the best-validation-accuracy checkpoint is kept (ties keep the earlier one); after `--pretrain` (20) epochs the run stops once
   `--early_stopping` (5) epochs pass without a better validation accuracy. The test set is evaluated once, with the restored checkpoint,
   and never takes part in the selection. The interpretation AUC uses the raw edge score `s` (`get_edge_importance`) against `edge_label`.

## Differences from the original (none adds or removes a term of the objective)

| | original | here |
|---|---|---|
| edge features, OGB / DrugOOD encoders | used for the molecule datasets | not used (`edge_dim = -1`: a message is `relu(x_j)`, as in the SPMotif runs); node features go through a linear layer |
| backbones | `gin`, `gcn`, `le` | `gin`, `gcn`; graph pooling `mean`, `sum`, `max` |
| `--contrast_rep feat` | the featurizer embeddings are selected with the edge index that has **already been renumbered**, so the pooled embeddings are those of the first nodes of the batch, not of the nodes of `G_c` | the embeddings of the nodes of `G_c` (the intended behaviour). `--contrast_rep rep` (the default) is not affected. The paper's SPMotif scripts use `feat` |
| PyG explain-mask API | `_explain` / `_edge_mask` attributes | the same, plus the `explain` property that PyG >= 2.3 requires (`ciga_utils.set_masks`) |
| contrastive loss of a batch without any same-label pair | `NaN` (mean over an empty set) | `0` |
| `log_sigmas` | an unused parameter | dropped |
| last single-graph batch | -- | dropped (`make_train_loader`; no pair, and batch norm needs > 1 node) |
| test accuracy | evaluated every epoch, the value of the best-validation epoch is reported | evaluated once with the restored best checkpoint (the same number) |

`simulation/tests/test_ciga.py` tests the objective against direct re-implementations.

## Arguments

Same names and defaults as the original `main.py`: `--batch_size 32`, `--epoch 400`, `--lr 1e-3`, `--pretrain 20`, `--early_stopping 5`,
`--emb_dim 32`, `--r 0.25`, `-c_dim/--classifier_emb_dim 32`, `-c_in/--classifier_input_feat raw|feat`, `--model gin|gcn`,
`--pooling mean`, `--num_layers 2`, `--dropout 0.5`, `--virtual_node`, `--contrast_t 1.0`, `--contrast 4` (alpha), `--not_norm`,
`-c_sam/--contrast_sampling mul|var|single`, `-c_rep/--contrast_rep rep|feat`, `-c_pool/--contrast_pooling add`,
`-s_rep/--spurious_rep rep|conv` (`conv` needs `-c_in feat`), `--spu_coe 0` (beta). Dataset / run arguments as in `dir/`:
`--dataset`, `--data_root`, `--num_runs 10`, `--run_seed`, `--train_frac`, `--val_frac`, `--bias`, `--num_classes`. An unknown flag is an error.

The SPMotif runs of the paper (`scripts/spmotif-struc.sh`) use, per setting,

    python ciga_main.py --dataset spmotif --bias 0.5 -c_in feat -c_rep feat --num_layers 3 --r 0.25 --model gcn --dropout 0. \
                        --contrast 4 --spu_coe 0          # CIGAv1;  CIGAv2: --spu_coe 1 (or 0.5, 2)

with `--contrast` searched in {0.5, 1, 2, 4, 8, 16, 32} and `--spu_coe` in {0.5, 1, 2} (the original's `scripts/README.md`). These are
the values of the original repository for its own SPMotif data.

## Output

`ciga_main.py` writes `../saved_model/ciga/<dataset>` (`spmotif`: `spmotif_bias<b>`): `params_dict` (one state dict per seed), `train_accs`,
`val_accs`, `test_accs`, `interp_aucs`, and the `args` the models were trained with (`visualization/` and `analysis/` rebuild the
architecture from them). `ciga_one_run.py` writes `../saved_model/ciga/<dataset>_seed<S>` (the result of `train_one_seed` plus `args`).
