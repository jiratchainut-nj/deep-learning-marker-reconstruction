"""Validate local data, model, and optional baseline paths before running notebooks.

Run: python check_paths.py
"""
from pathlib import Path
from project_paths import find_data_root, find_phase2_dir, find_osim_path, find_rscript, REPO_DIR

def report(label, fn):
    try:
        x = fn()
        print(f'[OK]   {label}: {x}')
        return x
    except FileNotFoundError as exc:
        print(f'[MISS] {label}: {exc}')
        return None

print('Repository:', REPO_DIR)
data = report('Raw Data_v3', find_data_root)
phase2 = report('Phase 2 output', find_phase2_dir)
if phase2:
    for name, path in [
        ('Phase 3 original BiGRU', phase2/'phase3_rebuilt_windows'/'best_BiGRU.pt'),
        ('Phase 6 fine-tuned BiGRU', phase2/'phase6_bigru_finetuning'/'best_BiGRU_finetuned.pt'),
        ('Validation window IDs', phase2/'phase3_rebuilt_windows'/'quick_validation_window_ids.csv'),
    ]:
        print(f'[{"OK" if path.is_file() else "MISS"}] {name}: {path}')
print('Optional Rscript:', find_rscript() or 'not detected')
print('Optional owner OpenSim model:', find_osim_path() or 'not detected')
