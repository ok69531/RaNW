# graph_tool (needed by TopInG) must be imported before torch, see toping/cell_utils.py
import sys as _sys

try:
    import graph_tool  # noqa: F401
except ImportError as _e:
    print(f'[simulation] graph_tool unavailable ({_e}); the Toping model will be excluded.', file=_sys.stderr)
