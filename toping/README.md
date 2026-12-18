# TopInG

Port of [TopoEx](https://github.com/unlimitedshaver/TopoEx) (`src/baselines/lri_bern.py`, backbone `src/backbones/cinpp.py`) to the
datasets and splits of this repository. Run the scripts from inside `toping/`:

```bash
cd toping
python toping_main.py --dataset spmotif --bias 0.5
python toping_one_run.py --dataset MUTAG --run_seed 0
```

`toping_dataset.py` converts the graphs of `module.load_dataset.get_split` into cell complexes (nodes, edges, and rings of up to
`--max_ring_size` nodes), so the splits are those of the other models.

## Requirements

* `graph_tool` (not on PyPI): `conda install -c conda-forge graph-tool`
* `gudhi`, `joblib`, `ninja` (see `requirements.txt`); `ninja` must be on the `PATH`, i.e. activate the environment
* `torchPHext/`, the persistent-homology extension of TopoEx, is compiled on first import and needs a C++ compiler.

## Files

* `toping_{argument,dataset,model,train,main,one_run}.py`, `print_results.py`: code of this repository.
* `cell_mp.py`, `cell_mp_inspector.py`, `cell_complex.py`, `cell_utils.py`, `layers.py`, `cinpp.py`, `nn.py`, `model_utils.py`,
  `lri_bern.py`, `parallel.py`: adapted from TopoEx; changes are noted in the files.
* `torchPHext/`: copied from TopoEx.

Differences from TopoEx: `cell_utils.get_rings` supports the API of `graph_tool` >= 2.29, and `--embed_edge` defaults to `True`.
