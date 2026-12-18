"""Import helpers. The scripts of every model import their sibling files as top-level modules, so the model directories are put
on sys.path.
"""

import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def add_repo_paths(*subdirs):
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    for d in subdirs:
        p = os.path.join(REPO_ROOT, d)
        if p not in sys.path:
            sys.path.insert(0, p)


def load_baseline_defaults(load_fn):
    """Calls a model's own `load_*_args()` with an empty command line, so that it returns the defaults of its argument file."""
    old_argv = sys.argv
    sys.argv = old_argv[:1]
    try:
        return load_fn()
    finally:
        sys.argv = old_argv
