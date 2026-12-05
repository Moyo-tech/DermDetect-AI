"""Explicit separately approved GPU route; safe under Python isolated mode."""
import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('cloud_ham_runner',Path(__file__).with_name('run_cloud_ham_evaluation.py'))
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
if __name__=='__main__':module.main('parity_gpu')
