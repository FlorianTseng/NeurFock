"""Where the cache and the configs live.

WORKSPACE holds the material cache the trainer builds on first use (cache/materials); training runs go to
runs/<run_name>/ in the repository unless the config sets run_dir. CONFIGS is this package's own configs/
(basis table, reference settings). Both can be overridden with environment variables, so moving to another
machine needs no code change:
  NEURFOCK_WORKSPACE  -> cache location
  NEURFOCK_CONFIGS    -> directory that holds configs/
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get('NEURFOCK_WORKSPACE', Path.home() / '.neurfock' / 'workspace'))
CONFIGS = Path(os.environ.get('NEURFOCK_CONFIGS', HERE))
