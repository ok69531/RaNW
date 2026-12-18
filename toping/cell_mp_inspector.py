"""Vendored from unlimitedshaver/TopoEx (src/backbones/cell_mp_inspector.py),
itself based on PyTorch Geometric's message-passing inspector.
https://github.com/unlimitedshaver/TopoEx

MIT License
Copyright (c) 2020 Matthias Fey <matthias.fey@tu-dortmund.de>
Copyright (c) 2021 The CWN Project Authors
"""

import inspect
from collections import OrderedDict
from typing import Dict, Any, Callable
from torch_geometric.nn.conv.utils.inspector import Inspector


class CellularInspector(Inspector):
    """Wrapper of the PyTorch Geometric Inspector so to adapt it to our use cases."""

    def __implements__(self, cls, func_name: str) -> bool:
        if cls.__name__ == 'CochainMessagePassing':
            return False
        if func_name in cls.__dict__.keys():
            return True
        return any(self.__implements__(c, func_name) for c in cls.__bases__)

    def inspect(self, func: Callable, pop_first_n: int = 0) -> Dict[str, Any]:
        params = inspect.signature(func).parameters
        params = OrderedDict(params)
        for _ in range(pop_first_n):
            params.popitem(last=False)
        self.params[func.__name__] = params
