"""Five-method CDM-to-SIDM development project."""
from importlib.util import find_spec
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parent
SOURCE = PROJECT.parent / 'unified_darkmatter_all_redshifts'
sys.path.insert(0, str(SOURCE))
spec = find_spec('dmbench')
if spec is None or Path(spec.origin).resolve().parent != SOURCE/'dmbench':
    raise ImportError('Use the pinned research package next to darkmatter_final')
