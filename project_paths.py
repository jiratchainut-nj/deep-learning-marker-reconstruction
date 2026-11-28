"""Portable path discovery for the optical-marker Deep Learning course project.

Keeps code/outputs separate from licensed motion-capture source data.
Searches the repository, its parent directories, and sibling Project/Data_v3
folders. Environment variables always override discovery.
"""
from __future__ import annotations
import os
import shutil
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent


def _bases():
    seen = set()
    for origin in (REPO_DIR, Path.cwd()):
        origin = origin.expanduser().resolve()
        for base in (origin, *origin.parents):
            if base in seen:
                continue
            seen.add(base)
            yield base
            # Limit to nearby project folders, not every folder on the disk.
            if base == Path.home().resolve():
                break


def _candidate_data_dirs():
    for base in _bases():
        yield base / 'Data_v3'
        yield base / 'Project' / 'Data_v3'
        yield base / 'Deep Learning' / 'Project' / 'Data_v3'
        yield base / 'Deep_Learning_Final_Project' / 'Project' / 'Data_v3'
        if base.name == 'Data_v3':
            yield base


def _explicit_candidates(env_key: str, manual=None):
    if manual is not None:
        yield Path(manual).expanduser()
    if os.getenv(env_key):
        yield Path(os.environ[env_key]).expanduser()


def find_data_root(manual=None) -> Path:
    """Locate the dataset root (not the generated phase2_outputs directory)."""
    for c in (*_explicit_candidates('DATA_V3_DIR', manual), *_candidate_data_dirs()):
        p = c.resolve()
        if p.is_dir() and (p / '02_markerbased_data').is_dir():
            return p
    raise FileNotFoundError(
        'Cannot locate Data_v3 with 02_markerbased_data. '
        'Set DATA_V3_DIR to the original Data_v3 folder. '
        'Example (PowerShell): $env:DATA_V3_DIR="C:\\path\\to\\Project\\Data_v3"')


def find_phase2_dir(manual=None) -> Path:
    """Locate existing generated Phase 2 artifacts, not raw participant files."""
    env_or_manual = list(_explicit_candidates('PHASE2_OUTPUT_DIR', manual))
    candidates = env_or_manual + [p / 'phase2_outputs' for p in _candidate_data_dirs()]
    candidates += [base / 'phase2_outputs' for base in _bases()]
    for c in candidates:
        p = c.resolve()
        if (p / 'window_manifest.csv').is_file() and (p / 'normalization_stats.npz').is_file():
            return p
    hints = ', '.join(str(p.resolve()) for p in env_or_manual) or '(not set)'
    raise FileNotFoundError(
        'Phase 2 outputs missing (requires window_manifest.csv and normalization_stats.npz). '
        f'Explicit paths: {hints}. Run notebook 02 first or set PHASE2_OUTPUT_DIR '
        'to the existing Data_v3/phase2_outputs folder. '
        'PowerShell: $env:PHASE2_OUTPUT_DIR="C:\\path\\to\\Project\\Data_v3\\phase2_outputs"')


def bundled_file(filename: str) -> Path:
    """Resolve an R/Python companion next to the GitHub checkout."""
    for p in (REPO_DIR / filename, Path.cwd() / filename):
        if p.is_file():
            return p.resolve()
    return (REPO_DIR / filename).resolve()


def find_osim_path(manual=None) -> Path | None:
    cands = list(_explicit_candidates('P4_OSIM_MODEL', manual))
    if os.getenv('P7_OSIM_PATH'):
        cands.insert(0, Path(os.environ['P7_OSIM_PATH']).expanduser())
    cands.append(REPO_DIR / '2392_2024_model.osim')
    for root in _candidate_data_dirs():
        cands += [root / '04_ code_and_model_data' / '04_ code_and_model_data' / '2392_2024_model.osim',
                  root / '04_ code_and_model_data' / '2392_2024_model.osim']
    for c in cands:
        if c.is_file():
            return c.resolve()
    return None


def find_rscript(explicit=None) -> str | None:
    for raw in (explicit, os.getenv('RSCRIPT_EXE')):
        if raw and (Path(raw).is_file() or shutil.which(str(raw))):
            return str(raw)
    for name in ('Rscript', 'Rscript.exe'):
        found = shutil.which(name)
        if found:
            return found
    if os.name == 'nt':
        for base in (Path(os.environ.get('ProgramFiles', r'C:\\Program Files')) / 'R',
                     Path(os.environ.get('ProgramFiles(x86)', r'C:\\Program Files (x86)')) / 'R'):
            for exe in sorted(base.glob('R-*/bin/Rscript.exe'), reverse=True):
                if exe.is_file():
                    return str(exe)
    return None
