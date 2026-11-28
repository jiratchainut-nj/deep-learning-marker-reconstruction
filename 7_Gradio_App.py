"""Phase 7 | Gradio demonstration for missing 3D optical marker reconstruction.

Input: Phase 2 OptiTrack validation windows (120 frames, 39 markers, meters).
Networks: Phase 3 pretrained BiGRU + Phase 6 fine-tuned BiGRU checkpoints.
Baselines: Python linear, native R imputeTS (4 algorithms), OpenSim-derived
same-body rigid reconstruction with coverage reporting (not full OpenSim IK).

No retraining, no access to the Test partition and no ground-truth data passed
into the networks at artificially hidden positions. Offline demonstration only.
"""

from __future__ import annotations
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from PIL import Image, ImageDraw, ImageFont

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

SEED = 42
GAP_FRAMES = {50: 6, 100: 12, 250: 30, 500: 60}
SCRIPT_DIR = Path(__file__).resolve().parent
from project_paths import find_phase2_dir, find_osim_path, find_rscript as find_rscript_portable
# Data discovery supports the repository located inside Deep_Learning_Final_Project.
DEFAULT_RSCRIPT = Path(os.environ.get('RSCRIPT_EXE') or ('Rscript.exe' if os.name == 'nt' else 'Rscript'))
# The owner's .osim is optional; do not require or distribute it.
R_METHOD_NAMES = {
    'imputeTS_linear': 'imputeTS Linear',
    'imputeTS_spline': 'imputeTS Spline',
    'imputeTS_kalman': 'imputeTS Kalman',
    'imputeTS_locf': 'imputeTS LOCF',
}
DL_METHODS = ('Original BiGRU', 'Fine-tuned BiGRU')
LINEAR_METHOD = 'Python Linear Interpolation'
OSIM_ONLY = 'OpenSim-guided Rigid-only'
OSIM_LINEAR = 'OpenSim Rigid + Linear Fallback'
OSIM_SPLINE = 'OpenSim Rigid + imputeTS Spline Fallback'
METHOD_NOTE = {
    'Original BiGRU': 'Pretrained PyTorch neural network',
    'Fine-tuned BiGRU': 'Fine-tuned PyTorch neural network',
    LINEAR_METHOD: 'Python piecewise linear interpolation (statistical baseline)',
    'imputeTS Linear': 'Native R imputeTS linear interpolation',
    'imputeTS Spline': 'Native R imputeTS spline interpolation',
    'imputeTS Kalman': 'Native R imputeTS Kalman smoother',
    'imputeTS LOCF': 'Native R imputeTS last observation carried forward',
    OSIM_ONLY: 'Rigid-body estimate derived from .osim marker geometry; not OpenSim IK',
    OSIM_LINEAR: 'Same-body OpenSim rigid estimate, Python linear fallback',
    OSIM_SPLINE: 'Same-body OpenSim rigid estimate, R imputeTS spline fallback',
}



# Anatomical location guide for the 39 markers in the accompanying OpenSim
# model (2392_2024_model.osim). These are approximate skin-surface landmarks;
# exact placement may vary by participant and the experimental protocol.
# Tuple: (body region, English description, Thai description).
MARKER_LOCATIONS = {
    # Head (4)
    'LFHD': ('Head', 'Left front head — forehead / temple region', 'ศีรษะด้านหน้าซ้าย บริเวณหน้าผากหรือขมับ'),
    'RFHD': ('Head', 'Right front head — forehead / temple region', 'ศีรษะด้านหน้าขวา บริเวณหน้าผากหรือขมับ'),
    'LBHD': ('Head', 'Left back of the head', 'ศีรษะด้านหลังซ้าย'),
    'RBHD': ('Head', 'Right back of the head', 'ศีรษะด้านหลังขวา'),
    # Torso (5)
    'C7': ('Torso', 'Spinous process of the seventh cervical vertebra, at the back of the neck', 'ปุ่มกระดูกสันหลังระดับ C7 บริเวณท้ายคอ'),
    'T10': ('Torso', 'Spinous process of the tenth thoracic vertebra, on the mid-back', 'ปุ่มกระดูกสันหลังระดับ T10 บริเวณกลางหลัง'),
    'CLAV': ('Torso', 'Front base of the neck, near the sternal notch', 'โคนคอด้านหน้า ใกล้รอยเว้าบนกระดูกหน้าอก'),
    'STRN': ('Torso', 'Lower sternum / breastbone region', 'บริเวณส่วนล่างของกระดูกหน้าอก'),
    'RBAK': ('Torso', 'Right posterior upper torso / scapular region', 'หลังส่วนบนด้านขวา ใกล้สะบัก'),
    # Upper limbs (14)
    'LSHO': ('Upper limbs', 'Left shoulder near the acromion', 'หัวไหล่ซ้าย บริเวณปุ่มกระดูกอะโครเมียน'),
    'RSHO': ('Upper limbs', 'Right shoulder near the acromion', 'หัวไหล่ขวา บริเวณปุ่มกระดูกอะโครเมียน'),
    'LUPA': ('Upper limbs', 'Left lateral upper arm', 'ด้านข้างต้นแขนซ้าย'),
    'RUPA': ('Upper limbs', 'Right lateral upper arm', 'ด้านข้างต้นแขนขวา'),
    'LELB': ('Upper limbs', 'Left elbow, lateral epicondyle region', 'ข้อศอกซ้ายด้านนอก'),
    'RELB': ('Upper limbs', 'Right elbow, lateral epicondyle region', 'ข้อศอกขวาด้านนอก'),
    'LFRM': ('Upper limbs', 'Left forearm', 'ท่อนแขนซ้าย'),
    'RFRM': ('Upper limbs', 'Right forearm', 'ท่อนแขนขวา'),
    'LWRA': ('Upper limbs', 'Left wrist, thumb-side landmark (A)', 'ข้อมือซ้ายฝั่งนิ้วโป้ง (A)'),
    'RWRA': ('Upper limbs', 'Right wrist, thumb-side landmark (A)', 'ข้อมือขวาฝั่งนิ้วโป้ง (A)'),
    'LWRB': ('Upper limbs', 'Left wrist, little-finger-side landmark (B)', 'ข้อมือซ้ายฝั่งนิ้วก้อย (B)'),
    'RWRB': ('Upper limbs', 'Right wrist, little-finger-side landmark (B)', 'ข้อมือขวาฝั่งนิ้วก้อย (B)'),
    'LFIN': ('Upper limbs', 'Left back of hand, near the middle-finger knuckle', 'หลังมือซ้าย ใกล้โคนนิ้วกลาง'),
    'RFIN': ('Upper limbs', 'Right back of hand, near the middle-finger knuckle', 'หลังมือขวา ใกล้โคนนิ้วกลาง'),
    # Pelvis (4)
    'LASI': ('Pelvis', 'Left anterior superior iliac spine — front of pelvis', 'ปุ่มกระดูกเชิงกรานด้านหน้าซ้าย (ASIS)'),
    'RASI': ('Pelvis', 'Right anterior superior iliac spine — front of pelvis', 'ปุ่มกระดูกเชิงกรานด้านหน้าขวา (ASIS)'),
    'LPSI': ('Pelvis', 'Left posterior superior iliac spine — back of pelvis', 'ปุ่มกระดูกเชิงกรานด้านหลังซ้าย (PSIS)'),
    'RPSI': ('Pelvis', 'Right posterior superior iliac spine — back of pelvis', 'ปุ่มกระดูกเชิงกรานด้านหลังขวา (PSIS)'),
    # Lower limbs (12)
    'LTHI': ('Lower limbs', 'Left lateral thigh', 'ด้านข้างต้นขาซ้าย'),
    'RTHI': ('Lower limbs', 'Right lateral thigh', 'ด้านข้างต้นขาขวา'),
    'LKNE': ('Lower limbs', 'Left lateral knee, near the lateral femoral epicondyle', 'เข่าซ้ายด้านนอก'),
    'RKNE': ('Lower limbs', 'Right lateral knee, near the lateral femoral epicondyle', 'เข่าขวาด้านนอก'),
    'LTIB': ('Lower limbs', 'Left shank / lateral shin', 'หน้าแข้งซ้ายด้านข้าง'),
    'RTIB': ('Lower limbs', 'Right shank / lateral shin', 'หน้าแข้งขวาด้านข้าง'),
    'LANK': ('Lower limbs', 'Left lateral ankle / lateral malleolus', 'ตาตุ่มด้านนอกของข้อเท้าซ้าย'),
    'RANK': ('Lower limbs', 'Right lateral ankle / lateral malleolus', 'ตาตุ่มด้านนอกของข้อเท้าขวา'),
    'LTOE': ('Lower limbs', 'Left forefoot, near the second metatarsal head', 'เท้าซ้ายส่วนหน้า ใกล้หัวกระดูกฝ่าเท้าที่สอง'),
    'RTOE': ('Lower limbs', 'Right forefoot, near the second metatarsal head', 'เท้าขวาส่วนหน้า ใกล้หัวกระดูกฝ่าเท้าที่สอง'),
    'LHEE': ('Lower limbs', 'Left heel / posterior calcaneus', 'ส้นเท้าซ้าย'),
    'RHEE': ('Lower limbs', 'Right heel / posterior calcaneus', 'ส้นเท้าขวา'),
}



# Dataset-matched 39-marker anatomical reference chart.
# Exact names verified against HighKnees.trc and 2392_2024_model.osim.
# The 2D points are schematic (not the measured subject coordinates).
MARKER_DIAGRAM_IMAGE = SCRIPT_DIR / 'Image' / 'marker_anatomy_front_back.png'
if not MARKER_DIAGRAM_IMAGE.is_file():
    MARKER_DIAGRAM_IMAGE = SCRIPT_DIR / 'marker_anatomy_front_back.png'

MARKER_REFERENCE_IMAGE_SIZE = (2880, 1740)
MARKER_REFERENCE_POINTS = {'LFHD': (726, 375), 'RFHD': (670, 375), 'LBHD': (2085, 373), 'RBHD': (2141, 373), 'C7': (2115, 456), 'T10': (2114, 638), 'CLAV': (694, 487), 'STRN': (696, 607), 'RBAK': (2182, 566), 'LSHO': (813, 511), 'RSHO': (579, 511), 'LUPA': (842, 601), 'RUPA': (551, 601), 'LELB': (876, 692), 'RELB': (522, 692), 'LFRM': (897, 766), 'RFRM': (493, 766), 'LWRA': (924, 842), 'RWRA': (469, 842), 'LWRB': (913, 853), 'RWRB': (455, 853), 'LFIN': (936, 901), 'RFIN': (434, 901), 'LASI': (760, 801), 'RASI': (638, 801), 'LPSI': (2056, 804), 'RPSI': (2174, 804), 'LTHI': (783, 943), 'RTHI': (613, 943), 'LKNE': (787, 1058), 'RKNE': (618, 1058), 'LTIB': (803, 1186), 'RTIB': (600, 1186), 'LANK': (807, 1353), 'RANK': (587, 1353), 'LTOE': (812, 1434), 'RTOE': (582, 1434), 'LHEE': (1999, 1424), 'RHEE': (2221, 1424)}

def _diagram_font(size: int, bold: bool = False):
    """Use common Windows/Linux fonts with a portable Pillow fallback."""
    names = (['arialbd.ttf', 'DejaVuSans-Bold.ttf'] if bold
             else ['arial.ttf', 'DejaVuSans.ttf'])
    names += ['/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold
              else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


@lru_cache(maxsize=40)
def marker_body_image(selected_marker: str | None) -> Image.Image:
    """Show the exact dataset's 39 codes on a schematic human body.

    The orange ring indicates the currently selected marker when the bundled
    2880x1740 chart is installed. Other images are displayed safely without
    implying marker coordinates on a differently-sized figure.
    """
    if not MARKER_DIAGRAM_IMAGE.is_file():
        empty = Image.new('RGB', (1000, 180), 'white')
        d = ImageDraw.Draw(empty)
        d.text((20, 32), 'Marker diagram not found.',
               fill='#253447', font=_diagram_font(25, True))
        d.text((20, 89), 'Copy Image/marker_anatomy_front_back.png beside the app.',
               fill='#526177', font=_diagram_font(19))
        return empty

    with Image.open(MARKER_DIAGRAM_IMAGE) as loaded:
        reference = loaded.convert('RGB')
    w, h = reference.size
    if (w, h) == MARKER_REFERENCE_IMAGE_SIZE and selected_marker in MARKER_REFERENCE_POINTS:
        x, y = MARKER_REFERENCE_POINTS[str(selected_marker)]
        d = ImageDraw.Draw(reference)
        # Bright orange ring around selected landmark (not new/moved marker).
        d.ellipse((x - 31, y - 31, x + 31, y + 31),
                  fill=None, outline='#FF6A00', width=9)
        d.ellipse((x - 18, y - 18, x + 18, y + 18),
                  fill=None, outline='#FFFFFF', width=4)

    is_big = w >= 2000
    banner_h = 142 if is_big else 115
    font_title = 34 if is_big else 22
    font_desc = 23 if is_big else 16
    font_note = 18 if is_big else 13
    y_1 = 20 if is_big else 11
    y_2 = 67 if is_big else 43
    y_3 = 110 if is_big else 80
    canvas = Image.new('RGB', (w, h + banner_h), '#ffffff')
    canvas.paste(reference, (0, 0))
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, h, w, h + banner_h), fill='#17283b')

    marker = str(selected_marker) if selected_marker else 'None'
    location = MARKER_LOCATIONS.get(marker)
    desc = location[1] if location else 'Select an eligible marker.'
    max_len = max(38, int(w / 20))
    if len(desc) > max_len:
        desc = desc[:max_len - 3].rstrip() + '...'
    d.text((24, h + y_1), f'Selected marker: {marker}',
           fill='#FFFFFF', font=_diagram_font(font_title, True))
    d.text((24, h + y_2), desc,
           fill='#DDE7F2', font=_diagram_font(font_desc))
    note = ('Orange ring = selected marker. Anatomical positions are schematic, not a measured 3D trajectory.'
            if (w, h) == MARKER_REFERENCE_IMAGE_SIZE else
            'Marker chart size differs from standard; selection ring not shown.')
    d.text((24, h + y_3), note,
           fill='#FBC38A', font=_diagram_font(font_note))
    return canvas

def describe_marker(marker_name: str | None) -> str:
    """Readable anatomy label that updates when the marker dropdown changes."""
    if not marker_name:
        return '_No eligible marker for this window and missing duration._'
    location = MARKER_LOCATIONS.get(str(marker_name))
    if location is None:
        return (f'**Selected marker:** `{marker_name}`  \n'
                'No anatomical description is available for this marker code.')
    region, en, th = location
    return (f'**Selected marker:** `{marker_name}` · **{region}**  \n'
            f'**Location:** {en}  \n'
            f'**ตำแหน่ง:** {th}')


def marker_reference_markdown(marker_names: list[str]) -> str:
    """Human-readable guide for the 39 landmark codes, grouped by body part."""
    regions = ['Head', 'Torso', 'Upper limbs', 'Pelvis', 'Lower limbs']
    lines = ['Marker placement follows anatomical landmarks; exact placement may vary.',
             '**L = left; R = right (from the participant’s perspective).**', '']
    for region in regions:
        group = [name for name in marker_names if MARKER_LOCATIONS.get(name, (None,))[0] == region]
        if not group:
            continue
        lines.extend([f'### {region} ({len(group)})', '', '| Marker | Anatomical location (EN) | ตำแหน่ง (TH) |', '|---|---|---|'])
        for name in group:
            lines.append(f'| `{name}` | {MARKER_LOCATIONS[name][1]} | {MARKER_LOCATIONS[name][2]} |')
        lines.append('')
    unknown = [name for name in marker_names if name not in MARKER_LOCATIONS]
    if unknown:
        lines.append(f'**Other markers without a location guide:** {", ".join(unknown)}')
    return '\n'.join(lines)


MARKER_INFO_CSS = """
/* Marker details appear as a floating information window. */
#marker-info-popup {
    position: fixed !important;
    z-index: 9999 !important;
    top: 50% !important;
    left: 50% !important;
    transform: translate(-50%, -50%) !important;
    width: min(860px, 92vw) !important;
    max-width: 92vw !important;
    max-height: 82vh !important;
    overflow-y: auto !important;
    padding: 20px !important;
    border: 1px solid var(--border-color-primary, #777) !important;
    border-radius: 14px !important;
    background: var(--body-background-fill, #fff) !important;
    box-shadow: 0 18px 65px rgba(0, 0, 0, 0.48) !important;
}
#marker-info-popup table { width: 100%; }
#marker-info-popup td, #marker-info-popup th { vertical-align: top; }
@media (max-width: 600px) {
  #marker-info-popup { padding: 12px !important; max-height: 88vh !important; }
}
"""


class BiGRU(nn.Module):
    """Exactly the Phase 3 and Phase 6 architecture and tensor conventions."""

    def __init__(self, marker_count: int, hidden_size: int):
        super().__init__()
        self.marker_count = marker_count
        self.gru = nn.GRU(
            input_size=marker_count * 4,
            hidden_size=hidden_size,
            num_layers=2,
            dropout=0.10,
            bidirectional=True,
            batch_first=True,
        )
        self.head = nn.Linear(2 * hidden_size, marker_count * 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, m, c = x.shape
        if m != self.marker_count or c != 4:
            raise ValueError(f'Expected [B,T,{self.marker_count},4], got {tuple(x.shape)}')
        h, _ = self.gru(x.reshape(b, t, m * 4))
        return self.head(h).reshape(b, t, m, 3)


def safe_name(s: str) -> str:
    return re.sub(r'[^A-Za-z0-9_-]+', '_', str(s))[:80]


def find_rscript(explicit: str | None = None) -> str | None:
    candidates = [explicit, os.environ.get('RSCRIPT_EXE'), str(DEFAULT_RSCRIPT), 'Rscript']
    for item in candidates:
        if item and (Path(str(item)).is_file() or shutil.which(str(item))):
            return str(item)
    return None


def _resolve_phase2_trial_array(phase2: Path, relative_path: str) -> Path:
    """Resolve Windows-style trial paths safely within the Phase 2 directory."""
    relative = PureWindowsPath(str(relative_path))
    if relative.is_absolute() or '..' in relative.parts or not relative.parts:
        raise ValueError(f'Unsafe relative trial-array path: {relative_path!r}')
    absolute = (phase2 / Path(*relative.parts)).resolve()
    try:
        absolute.relative_to(phase2.resolve())
    except ValueError as exc:
        raise ValueError(f'Trial array is outside Phase 2: {relative_path!r}') from exc
    return absolute


def _restore_demo_validation(phase2: Path, manifest: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Keep the Phase 3 frozen window IDs and metadata, without assuming a matching current manifest.

    If current Phase 2 splits differ, keep the cases accessible *only for a
    clearly labelled diagnostic demo*, not as verified independent validation.
    """
    frozen_path = phase2 / 'phase3_rebuilt_windows' / 'quick_validation_window_ids.csv'
    if not frozen_path.is_file():
        # Explicitly different from the original Phase 3 frozen selection.
        val = manifest.loc[manifest['split'].eq('val')].sort_values('window_id').head(60).reset_index(drop=True)
        note = ('**DIAGNOSTIC DEMO ONLY:** Frozen Phase 3 validation CSV is unavailable. '
                f'Using {len(val)} current-Phase-2 validation windows, not the original fixed selection.')
        return val, note

    frozen = pd.read_csv(frozen_path)
    needed = {'window_id', 'trial_id', 'subject_id', 'activity', 'split',
              'array_relative_path', 'start_frame_index', 'end_frame_index'}
    if 'window_id' not in frozen.columns or not frozen['window_id'].is_unique:
        raise ValueError('Frozen Phase 3 validation CSV has missing or duplicated window_id values.')
    if not needed.issubset(frozen.columns):
        # An IDs-only CSV is insufficient when current window IDs have changed.
        missing = sorted(needed - set(frozen.columns))
        raise ValueError('Frozen Phase 3 validation CSV lacks original metadata '
                         f'({missing}); cannot reconstruct missing IDs from current Phase 2.')
    if frozen.empty or not frozen['split'].eq('val').all():
        raise ValueError('Frozen Phase 3 CSV must contain only saved validation windows.')
    if frozen[['trial_id', 'start_frame_index', 'end_frame_index']].duplicated().any():
        raise ValueError('Frozen Phase 3 CSV contains duplicate physical windows.')
    if not (frozen['end_frame_index'] - frozen['start_frame_index']).eq(120).all():
        raise ValueError('Frozen Phase 3 windows do not all have 120 frames.')

    # Validate original trial files and frame ranges without changing the saved IDs.
    array_shapes: dict[Path, tuple[int, ...]] = {}
    for row in frozen.itertuples(index=False):
        absolute = _resolve_phase2_trial_array(phase2, row.array_relative_path)
        if not absolute.is_file():
            raise FileNotFoundError(f'Frozen Phase 3 trial array not found: {absolute}')
        if absolute not in array_shapes:
            array_shapes[absolute] = np.load(absolute, mmap_mode='r', allow_pickle=False).shape
        shape = array_shapes[absolute]
        if len(shape) != 3 or shape[-1] != 3:
            raise ValueError(f'Invalid trial array shape {shape}: {absolute}')
        if not (0 <= int(row.start_frame_index) < int(row.end_frame_index) <= shape[0]):
            raise ValueError(f'Frozen window {row.window_id} exceeds available frames in {absolute}')

    # Diagnose physical windows, not window IDs (which may refer to different frames).
    keys = ['trial_id', 'start_frame_index', 'end_frame_index']
    reference = manifest[keys + ['subject_id', 'split']].copy()
    if reference.duplicated(keys).any():
        raise ValueError('Current Phase 2 manifest contains duplicate trial/frame windows.')
    comparison = frozen.merge(reference, on=keys, how='left', validate='one_to_one',
                              suffixes=('_saved', '_current'), indicator=True)
    present = comparison['_merge'].eq('both')
    saved_subject = pd.to_numeric(comparison['subject_id_saved'], errors='coerce')
    current_subject = pd.to_numeric(comparison['subject_id_current'], errors='coerce')
    subject_mismatch = present & saved_subject.ne(current_subject).fillna(False)
    if subject_mismatch.any():
        raise ValueError('Saved validation subjects disagree with Phase 2 for the same trial/frame.')
    split_mismatch = present & comparison['split_saved'].ne(comparison['split_current']).fillna(False)
    absent_physical = int((~present).sum())
    changed_splits = int(split_mismatch.sum())

    val_subjects = set(pd.to_numeric(frozen['subject_id'], errors='raise').astype(int))
    current_train_subjects = set(pd.to_numeric(
        manifest.loc[manifest['split'].eq('train'), 'subject_id'], errors='raise').astype(int))
    current_overlap = sorted(val_subjects & current_train_subjects)

    # Original Phase 3 training selection is a more relevant leak check than
    # the regenerated current manifest; it still cannot prove checkpoint origin.
    saved_train_file = phase2 / 'phase3_rebuilt_windows' / 'quick_train_window_ids.csv'
    saved_train_verified = False
    if saved_train_file.is_file():
        saved_train = pd.read_csv(saved_train_file)
        if {'subject_id', 'split'}.issubset(saved_train.columns):
            if not saved_train['split'].eq('train').all():
                raise ValueError('Frozen Phase 3 training CSV includes non-training rows.')
            original_train_subjects = set(pd.to_numeric(
                saved_train['subject_id'], errors='raise').astype(int))
            overlapping_original = sorted(val_subjects & original_train_subjects)
            if overlapping_original:
                raise ValueError('Original saved Phase 3 train/validation subjects overlap: '
                                 f'{overlapping_original}')
            saved_train_verified = True

    diagnostics = (f'{absent_physical} physical windows absent from current manifest; '
                   f'{changed_splits} saved windows now assigned to a different split; '
                   f'validation subjects also in current train: {current_overlap or "none"}.')
    if absent_physical or changed_splits or current_overlap or not saved_train_verified:
        note = (f'**DIAGNOSTIC ONLY — frozen Phase 3 cases ({len(frozen)} windows).** '
                f'Current manifest differs: {diagnostics} '
                'Checkpoint training provenance and independent-validation status are NOT verified.')
    else:
        note = (f'Frozen Phase 3 cases: {len(frozen)} windows. Original saved train/val '
                'participants are disjoint; checkpoint/data provenance has not been independently audited.')
    return frozen.reset_index(drop=True), note


class DemoEngine:
    def __init__(
        self,
        phase2_dir: Path | str | None = None,
        phase3_checkpoint: Path | str | None = None,
        phase6_checkpoint: Path | str | None = None,
        rscript_exe: str | None = None,
        r_runner: Path | str | None = None,
        osim_path: Path | str | None = None,
        device: str | None = None,
    ):
        self.phase2 = find_phase2_dir(manual=phase2_dir)
        self.phase3_path = Path(phase3_checkpoint or os.environ.get('P7_PHASE3_CHECKPOINT',
            self.phase2 / 'phase3_rebuilt_windows' / 'best_BiGRU.pt')).expanduser().resolve()
        self.phase6_path = Path(phase6_checkpoint or os.environ.get('P7_PHASE6_CHECKPOINT',
            self.phase2 / 'phase6_bigru_finetuning' / 'best_BiGRU_finetuned.pt')).expanduser().resolve()
        self.rscript = find_rscript_portable(rscript_exe)
        self.r_runner = Path(r_runner or os.environ.get('P7_R_RUNNER',
            SCRIPT_DIR / 'Phase7_native_imputeTS_runner.R')).expanduser().resolve()
        osim_candidates = [
            osim_path,
            os.environ.get('P7_OSIM_PATH'),
            SCRIPT_DIR / '2392_2024_model.osim',
            find_osim_path(),
        ]
        self.osim_path = next(
            (Path(x).expanduser().resolve() for x in osim_candidates
             if x is not None and Path(x).expanduser().is_file()), None
        )
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.output_dir = self.phase2 / 'phase7_gradio_demo'
        self.output_dir.mkdir(parents=True, exist_ok=True)

        for p in [self.phase2 / 'window_manifest.csv', self.phase2 / 'normalization_stats.npz',
                  self.phase3_path, self.phase6_path]:
            if not p.is_file():
                raise FileNotFoundError(f'Required Phase 2/3/6 file not found: {p}')

        manifest = pd.read_csv(self.phase2 / 'window_manifest.csv')
        required = {'window_id', 'subject_id', 'activity', 'split', 'array_relative_path',
                    'start_frame_index', 'end_frame_index'}
        if not required.issubset(manifest.columns):
            raise ValueError(f'Phase 2 manifest missing: {sorted(required - set(manifest.columns))}')
        if not manifest.window_id.is_unique:
            raise ValueError('Duplicated Phase 2 window_id')
        if not manifest.groupby('subject_id').split.nunique().le(1).all():
            raise ValueError('Participant split leakage in Phase 2 manifest')
        # Restore frozen Phase 3 rows directly: old IDs may be missing from the
        # current Phase 2 manifest, even when their .npy data is still present.
        val, self.validation_note = _restore_demo_validation(self.phase2, manifest)
        if val.empty:
            raise ValueError('No saved validation windows are available')
        self.rows = {int(row['window_id']): row for row in val.to_dict('records')}
        self.row_choices = [(f"{row['activity']} | window {int(row['window_id'])}",
                             int(row['window_id'])) for row in val.to_dict('records')]

        with np.load(self.phase2 / 'normalization_stats.npz', allow_pickle=False) as stats:
            self.mean = stats['mean'].astype(np.float32)
            self.std = stats['std'].astype(np.float32)
            self.markers = stats['marker_names'].astype(str).tolist()
        self.m = len(self.markers)
        self.t = 120
        if self.mean.shape != (self.m, 3) or self.std.shape != (self.m, 3) or (self.std <= 0).any():
            raise ValueError('Invalid normalization_stats.npz (expected per-marker XYZ)')
        if not ((manifest.end_frame_index - manifest.start_frame_index).eq(self.t)).all():
            raise ValueError('Expected 120-frame Phase 2 windows')
        with (self.phase2 / 'phase2_config.json').open(encoding='utf-8') as f:
            self.phase2_cfg = json.load(f)
        self.hz = float(self.phase2_cfg.get('sampling_rate_assumption_hz', 120))
        if abs(self.hz - 120) > 0.001:
            raise ValueError('Gap duration mapping requires Phase 2 sampling rate 120 Hz')

        self.models = {
            'Original BiGRU': self._load_checkpoint(self.phase3_path),
            'Fine-tuned BiGRU': self._load_checkpoint(self.phase6_path),
        }
        self.r_available = self.rscript is not None and self.r_runner.is_file()
        # Optional OpenSim geometry baseline. This does NOT run the author's IK pipeline.
        self.osim = None
        self.osim_error = ''
        if self.osim_path is not None:
            try:
                from opensim_rigid_baseline import OpenSimRigidBaseline
                self.osim = OpenSimRigidBaseline(self.osim_path, self.markers)
            except Exception as exc:
                self.osim_error = str(exc)
        self.method_choices = list(DL_METHODS) + [LINEAR_METHOD]
        if self.r_available:
            self.method_choices += list(R_METHOD_NAMES.values())
        if self.osim is not None:
            self.method_choices += [OSIM_ONLY, OSIM_LINEAR]
            if self.r_available:
                self.method_choices.append(OSIM_SPLINE)
        print(f'Phase 7: {len(self.rows)} validation windows | {self.m} markers | Device={self.device}')
        print('Trained DL models: original and fine-tuned BiGRU (real checkpoints)')
        print('Native R imputeTS (4 methods):', 'available' if self.r_available else 'UNAVAILABLE')
        print('OpenSim-derived rigid geometry:', 'available' if self.osim is not None else f'UNAVAILABLE ({self.osim_error or "missing .osim"})')
        print(self.validation_note)

    def _load_checkpoint(self, path: Path) -> nn.Module:
        # Load only local checkpoints produced in the user's own trusted training environment.
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        if ckpt.get('model_name') != 'BiGRU':
            raise ValueError(f'Not a BiGRU checkpoint: {path}')
        if list(ckpt.get('markers', [])) != self.markers:
            raise ValueError(f'Marker order mismatch in: {path}')
        if int(ckpt.get('window_length', -1)) != self.t:
            raise ValueError(f'Window length mismatch in: {path}')
        model = BiGRU(self.m, int(ckpt['hidden_size'])).to(self.device)
        model.load_state_dict(ckpt['state_dict'], strict=True)
        model.eval()
        return model

    @lru_cache(maxsize=32)
    def _trial(self, path: str) -> np.ndarray:
        return np.load(path, mmap_mode='r', allow_pickle=False)

    @lru_cache(maxsize=96)
    def load_raw(self, window_id: int) -> np.ndarray:
        row = self.rows[int(window_id)]
        absolute = _resolve_phase2_trial_array(self.phase2, row['array_relative_path'])
        if not absolute.is_file():
            raise FileNotFoundError(f'Phase 2 trial array missing: {absolute}')
        start = int(row['start_frame_index'])
        end = int(row['end_frame_index'])
        raw = np.array(self._trial(str(absolute))[start:end], dtype=np.float32, copy=True)
        if raw.shape != (self.t, self.m, 3):
            raise ValueError(f'Unexpected 3D trajectory shape: {raw.shape}')
        return raw

    def possible_starts(self, raw: np.ndarray, marker_index: int, duration_ms: int) -> list[int]:
        frames = GAP_FRAMES[int(duration_ms)]
        valid = np.isfinite(raw[:, marker_index, :]).all(axis=-1)
        return [s for s in range(5, self.t - frames - 4) if valid[s-5:s+frames+5].all()]

    def eligible_markers(self, window_id: int, duration_ms: int) -> list[str]:
        raw = self.load_raw(int(window_id))
        return [name for j, name in enumerate(self.markers)
                if self.possible_starts(raw, j, int(duration_ms))]

    def _choose_start(self, raw: np.ndarray, marker_index: int, duration_ms: int) -> int:
        possible = self.possible_starts(raw, marker_index, duration_ms)
        if not possible:
            raise ValueError('This marker has no fully observed gap with five valid frames on both sides. '
                             'Choose another marker or window.')
        # Deterministic, approximately central gap, allowing easy interactive selection.
        duration = GAP_FRAMES[int(duration_ms)]
        return min(possible, key=lambda s: (abs((s + duration / 2) - self.t / 2), s))

    def _network_predictions(self, raw: np.ndarray, hidden: np.ndarray) -> dict[str, np.ndarray]:
        valid = np.isfinite(raw).all(axis=2)
        visible = valid & ~hidden
        normalized = (raw - self.mean[None]) / self.std[None]
        xyz = np.where(visible[:, :, None], normalized, 0.0).astype(np.float32)
        visibility = visible[..., None].astype(np.float32)
        features = np.concatenate([xyz, visibility], axis=2)
        if not np.isfinite(features).all():
            raise ValueError('Nonfinite network input after masking')
        if np.any(visible & hidden):
            raise AssertionError('Hidden ground truth leaked into network input')
        x = torch.from_numpy(features[None]).to(self.device)
        answers = {}
        with torch.inference_mode():
            for name, model in self.models.items():
                out_norm = model(x)[0].detach().cpu().numpy()
                answers[name] = (out_norm * self.std[None] + self.mean[None]).astype(np.float32)
        return answers

    @staticmethod
    def _python_linear(raw: np.ndarray, hidden: np.ndarray, marker_index: int) -> np.ndarray:
        """Interpolate from visible values only; never include hidden ground truth."""
        masked = raw[:, marker_index, :].astype(np.float64).copy()
        masked[hidden[:, marker_index], :] = np.nan
        timeline = np.arange(len(masked))
        result = np.full_like(masked, np.nan)
        for axis in range(3):
            valid = np.isfinite(masked[:, axis])
            if valid.sum() >= 2:
                result[:, axis] = np.interp(timeline, timeline[valid], masked[valid, axis])
        return result

    def _native_r_imputets(self, raw: np.ndarray, hidden: np.ndarray,
                          marker_index: int) -> tuple[dict[str, np.ndarray], str]:
        """Evaluate four native R imputeTS methods on the same masked XYZ sequence."""
        if not self.r_available:
            return {}, ('R imputeTS unavailable: install R package imputeTS, check Rscript.exe, '
                        'and keep Phase7_native_imputeTS_runner.R beside this app.')
        frames = np.flatnonzero(hidden[:, marker_index])
        masked = raw[:, marker_index, :].copy()
        masked[frames, :] = np.nan
        with tempfile.TemporaryDirectory(prefix='phase7_imputets_') as temp_dir:
            tmp = Path(temp_dir)
            p_in, p_out, p_diag = (tmp / name for name in ('input.csv', 'predictions.csv', 'diagnostics.csv'))
            with p_in.open('w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(['case_id', 'frame_index', 'x', 'y', 'z', 'hidden'])
                for frame in range(self.t):
                    w.writerow(['demo', frame,
                                *[float(v) if np.isfinite(v) else 'NA' for v in masked[frame]],
                                int(hidden[frame, marker_index])])
            try:
                completed = subprocess.run(
                    [self.rscript, str(self.r_runner), str(p_in), str(p_out), str(p_diag)],
                    capture_output=True, text=True, timeout=120, check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                return {}, f'R imputeTS could not run: {exc}'
            if completed.returncode != 0:
                return {}, f'R imputeTS failed: {(completed.stderr or completed.stdout).strip()[-700:]}'
            try:
                table = pd.read_csv(p_out)
                needed = {'case_id', 'method', 'frame_index', 'pred_x', 'pred_y', 'pred_z'}
                if not needed.issubset(table.columns):
                    raise ValueError(f'R output missing columns: {needed-set(table.columns)}')
                result: dict[str, np.ndarray] = {}
                for method_key, display_name in R_METHOD_NAMES.items():
                    rows = table.loc[table.method.eq(method_key)]
                    if len(rows) != len(frames) or not rows.case_id.eq('demo').all():
                        raise ValueError(f'R rows inconsistent for {method_key}')
                    idx = rows.frame_index.to_numpy(int)
                    if len(set(idx)) != len(idx) or set(idx) != set(frames.tolist()):
                        raise ValueError(f'R frame mismatch for {method_key}')
                    pred = np.full((self.t, 3), np.nan, np.float64)
                    pred[idx] = rows[['pred_x', 'pred_y', 'pred_z']].to_numpy(float)
                    result[display_name] = pred
                return result, 'Native R imputeTS evaluated: linear, spline, kalman, LOCF.'
            except (KeyError, ValueError) as exc:
                return {}, f'R imputeTS returned invalid result: {exc}'

    def _opensim_predictions(self, raw: np.ndarray, hidden: np.ndarray,
                             marker_index: int, linear: np.ndarray,
                             spline: np.ndarray | None) -> tuple[dict[str, np.ndarray], str]:
        if self.osim is None:
            return {}, 'OpenSim geometry unavailable: provide 2392_2024_model.osim.'
        masked = raw.astype(np.float64).copy()
        masked[hidden] = np.nan
        frames = np.flatnonzero(hidden[:, marker_index])
        predicted, supported, fit_rms, body = self.osim.predict_hidden_frames(masked, marker_index, frames)
        rigid = np.full((self.t, 3), np.nan, np.float64)
        rigid[frames] = predicted
        combined_linear = linear.copy()
        combined_linear[frames[supported]] = predicted[supported]
        methods = {OSIM_ONLY: rigid, OSIM_LINEAR: combined_linear}
        if spline is not None:
            combined_spline = spline.copy()
            # A failed R prediction stays missing unless OpenSim supports the frame.
            combined_spline[frames[supported]] = predicted[supported]
            methods[OSIM_SPLINE] = combined_spline
        percentage = 100.0 * float(supported.mean()) if len(supported) else 0.0
        return methods, f'OpenSim-derived same-body rigid estimate ({body}): {percentage:.1f}% rigid-only coverage. Not full OpenSim IK.'

    @staticmethod
    def error_stats(estimated: np.ndarray, truth: np.ndarray) -> dict[str, float]:
        """Compute errors on valid 3D triplets ONLY; always disclose coverage."""
        if estimated.shape != truth.shape or estimated.ndim != 2 or estimated.shape[1] != 3:
            raise ValueError('Expected matching (hidden_frames, 3) arrays')
        covered = np.isfinite(estimated).all(axis=1)
        n = int(len(covered))
        count = int(covered.sum())
        result = {'Coverage (%)': round(100.0 * count / n, 2) if n else 0.0,
                  'Hidden frames': n, 'Predicted frames': count}
        if count == 0:
            return {**result, 'Mean 3D (mm)': np.nan, 'P95 3D (mm)': np.nan,
                    'Axis MAE (mm)': np.nan}
        delta = estimated[covered] - truth[covered]
        errors = np.linalg.norm(delta, axis=1) * 1000.0
        return {**result,
                'Mean 3D (mm)': round(float(np.mean(errors)), 3),
                'P95 3D (mm)': round(float(np.percentile(errors, 95)), 3),
                'Axis MAE (mm)': round(float(np.mean(np.abs(delta)) * 1000.0), 3)}

    def evaluate(self, window_id: int, marker_name: str, duration_ms: int,
                 selected_model: str, extra_overlays: list[str] | None = None) -> tuple:
        window_id, duration_ms = int(window_id), int(duration_ms)
        if selected_model not in self.method_choices:
            raise ValueError(f'Invalid method selection: {selected_model}')
        if marker_name not in self.markers:
            raise ValueError(f'Unknown marker: {marker_name}')
        raw = self.load_raw(window_id)
        marker_index = self.markers.index(marker_name)
        start = self._choose_start(raw, marker_index, duration_ms)
        length = GAP_FRAMES[duration_ms]
        stop = start + length
        hidden = np.zeros((self.t, self.m), dtype=bool)
        hidden[start:stop, marker_index] = True
        if not np.isfinite(raw[hidden]).all():
            raise AssertionError('Synthetic hidden frames must have original ground truth')
        network_preds = self._network_predictions(raw, hidden)
        linear = self._python_linear(raw, hidden, marker_index)
        r_methods, r_status = self._native_r_imputets(raw, hidden, marker_index)
        spline = r_methods.get('imputeTS Spline')
        osim_methods, osim_status = self._opensim_predictions(raw, hidden, marker_index, linear, spline)
        truth = raw[:, marker_index, :].copy()
        measured = truth.copy()
        measured[start:stop] = np.nan
        predictions = {key: value[:, marker_index, :] for key, value in network_preds.items()}
        predictions[LINEAR_METHOD] = linear
        predictions.update(r_methods)
        predictions.update(osim_methods)
        if selected_model not in predictions:
            raise RuntimeError(f'Method {selected_model} unavailable for this case: {r_status} / {osim_status}')

        scores = []
        for name, pred in predictions.items():
            scores.append({'Method': name, **self.error_stats(pred[start:stop], truth[start:stop]),
                           'Source / interpretation': METHOD_NOTE.get(name, '')})
        table = pd.DataFrame(scores).sort_values(
            ['Mean 3D (mm)', 'Coverage (%)'], ascending=[True, False], na_position='last'
        ).reset_index(drop=True)

        # Extra overlays are optional, and only methods that actually ran are plotted.
        overlays = [name for name in (extra_overlays or []) if name in predictions and name != selected_model]
        display_names = [selected_model] + list(dict.fromkeys(overlays))
        times = np.arange(self.t) / self.hz
        fig_time = self._plot_time(times, truth, measured, predictions, display_names,
                                   start, stop, marker_name)
        fig_3d = self._plot_3d(truth, measured, predictions, display_names,
                               start, stop, marker_name)

        export_dir = self.output_dir / 'exports'
        export_dir.mkdir(parents=True, exist_ok=True)
        stem = f'val_{window_id}_{safe_name(marker_name)}_{duration_ms}ms_{safe_name(selected_model)}'
        out_file = export_dir / f'{stem}.csv'
        record = {'frame': np.arange(self.t), 'time_s': times,
                  'artificially_hidden': hidden[:, marker_index].astype(int)}
        for axis_index, axis_name in enumerate('xyz'):
            record[f'truth_{axis_name}_mm'] = truth[:, axis_index] * 1000
            record[f'visible_{axis_name}_mm'] = measured[:, axis_index] * 1000
            for name, pred in predictions.items():
                full = measured.copy()
                full[start:stop] = pred[start:stop]
                record[f'{safe_name(name)}_{axis_name}_mm'] = full[:, axis_index] * 1000
        pd.DataFrame(record).to_csv(out_file, index=False)
        row = self.rows[window_id]
        selected_stats = self.error_stats(predictions[selected_model][start:stop], truth[start:stop])
        summary = (
            f'**Validation case:** {row["activity"]} · Window {window_id} · Marker **{marker_name}** · '
            f'Gap **{duration_ms} ms** ({length} frames, frames {start}–{stop-1})  \n'
            f'**Highlighted method:** {selected_model} · **Mean 3D Error:** '
            f'{selected_stats["Mean 3D (mm)"]} mm · **Coverage:** {selected_stats["Coverage (%)"]}%  \n'
            f'**R imputeTS:** {r_status}  \n'
            f'**OpenSim:** {osim_status}  \n'
            '**Important:** Rigid-only coverage can be below 100%; its errors apply only to predicted frames. '
            'The .osim anatomy baseline is **our reconstruction implementation**, NOT the dataset owner’s original IK algorithm.  \n'
            f'**Dataset note:** {self.validation_note}  \n'
            '**Scope:** Offline demonstration, not a new Test result or real-time tracker.'
        )
        return fig_time, fig_3d, table, summary, str(out_file)

    @staticmethod
    def _plot_time(times, truth, measured, predictions, display_names, start, stop, marker):
        fig, axes = plt.subplots(3, 1, figsize=(10.0, 7.5), sharex=True, constrained_layout=True)
        palette = ['#d95f02', '#7570b3', '#e7298a', '#1f78b4', '#66a61e']
        for i, axis in enumerate('XYZ'):
            ax = axes[i]
            ax.plot(times, truth[:, i] * 1000, color='#1b9e77', linewidth=2.0, label='Ground truth')
            ax.plot(times, measured[:, i] * 1000, color='gray', linewidth=0, marker='.',
                    markersize=2.5, alpha=.65, label='Observed')
            for method_i, name in enumerate(display_names):
                pred = predictions[name]
                ax.plot(times[start:stop], pred[start:stop, i] * 1000,
                        color=palette[method_i % len(palette)],
                        linewidth=2.4 if method_i == 0 else 1.7,
                        linestyle='--' if method_i == 0 else ':', label=name)
            ax.axvspan(times[start], times[stop-1], color='#94a3b8', alpha=.17)
            ax.set_ylabel(f'{axis} (mm)')
            ax.grid(alpha=.18)
        axes[0].legend(loc='best', fontsize=7)
        axes[-1].set_xlabel('Time (s)')
        fig.suptitle(f'{marker} | XYZ trajectory | hidden frames {start}–{stop-1}', fontsize=12)
        return fig

    @staticmethod
    def _plot_3d(truth, measured, predictions, display_names, start, stop, marker):
        fig = plt.figure(figsize=(8.1, 6.8))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(*(truth[:, k] * 1000 for k in range(3)), color='#1b9e77', label='Ground truth', linewidth=2)
        valid = np.isfinite(measured).all(axis=1)
        ax.scatter(*(measured[valid, k] * 1000 for k in range(3)), color='gray', alpha=.3, s=9,
                   label='Observed')
        idx = np.arange(max(0, start-1), min(len(truth), stop+1))
        palette = ['#d95f02', '#7570b3', '#e7298a', '#1f78b4', '#66a61e']
        for method_i, name in enumerate(display_names):
            pred = predictions[name]
            guided = measured.copy()
            guided[start:stop] = pred[start:stop]
            ax.plot(*(guided[idx, k] * 1000 for k in range(3)),
                    '--' if method_i == 0 else ':', color=palette[method_i % len(palette)],
                    linewidth=2.3 if method_i == 0 else 1.7, label=name)
        ax.set_xlabel('X (mm)')
        ax.set_ylabel('Y (mm)')
        ax.set_zlabel('Z (mm)')
        ax.set_title(f'{marker} | 3D reconstruction')
        ax.legend(fontsize=7, loc='best')
        combined = truth[np.isfinite(truth).all(axis=1)] * 1000
        if combined.size:
            mins, maxs = combined.min(axis=0), combined.max(axis=0)
            mid = (mins + maxs) / 2
            radius = max(float(np.max(maxs - mins) / 2), 10.0)
            ax.set_xlim(mid[0]-radius, mid[0]+radius)
            ax.set_ylim(mid[1]-radius, mid[1]+radius)
            ax.set_zlim(mid[2]-radius, mid[2]+radius)
        fig.tight_layout()
        return fig


def build_app(engine: DemoEngine | None = None):
    import gradio as gr

    engine = engine or DemoEngine()
    window_default = engine.row_choices[0][1]
    default_duration = 250
    choices = engine.eligible_markers(window_default, default_duration)
    if not choices:
        # Early failure provides an actionable message instead of an empty Gradio dropdown.
        for _, wid in engine.row_choices:
            choices = engine.eligible_markers(wid, default_duration)
            if choices:
                window_default = wid
                break
    if not choices:
        raise RuntimeError('No eligible 250-ms gaps in the available Validation windows.')

    # Gradio 6 moves custom CSS from Blocks() to launch(). Older versions use Blocks(css=...).
    blocks_kwargs = {'css': MARKER_INFO_CSS} if int(gr.__version__.split('.')[0]) < 6 else {}
    with gr.Blocks(title='Phase 7 — 3D Marker Reconstruction', **blocks_kwargs) as app:
        gr.Markdown('# Phase 7 — Missing 3D Marker Reconstruction')
        gr.Markdown('Compare **2 trained BiGRU models**, **Python Linear baseline**, '
                    '**4 native R imputeTS methods** (when available), and '
                    '**OpenSim-derived rigid reconstruction** (when .osim is available). '
                    'All predictions use the same missing interval in a 120-frame Validation window. '
                    '**Offline demonstration only.**')
        gr.Markdown(f'{engine.validation_note}  \n'
                    f'**Device:** {engine.device} · **Markers:** {engine.m} · **Sampling:** {engine.hz:g} Hz · '
                    f'**R imputeTS:** {"Ready" if engine.r_available else "Unavailable (DL + Linear still work)"} · '
                    f'**OpenSim Rigid:** {"Ready" if engine.osim is not None else "Unavailable (optional)"}')
        with gr.Tab("Validation Demo"):
            with gr.Row():
                with gr.Column(scale=1):
                    window = gr.Dropdown(engine.row_choices, value=window_default, label='Validation recording / window', interactive=True)
                    duration = gr.Radio([50, 100, 250, 500], value=default_duration,
                                        label='Synthetic missing duration (ms)', interactive=True)
                    marker = gr.Dropdown(choices, value=choices[0], label='Marker (eligible for selected gap)', interactive=True)
                    info_button = gr.Button('ⓘ Marker information (39 locations)', size='sm', variant='secondary')
                    model = gr.Dropdown(choices=engine.method_choices, value='Fine-tuned BiGRU',
                                        label='Method to highlight', interactive=True)
                    default_overlays = [m for m in ('imputeTS Spline', LINEAR_METHOD)
                                        if m in engine.method_choices]
                    overlays = gr.CheckboxGroup(choices=engine.method_choices, value=default_overlays,
                                                label='Additional methods on plots (optional)', interactive=True)
                    run = gr.Button('Reconstruct missing marker', variant='primary')
                with gr.Column(scale=2):
                    summary = gr.Markdown('Choose an example and click **Reconstruct missing marker**.')
                    table = gr.Dataframe(label='Same-case hidden-only error (all methods + coverage)', interactive=False)
                    file_output = gr.File(label='Download case trajectories (.csv)')
            with gr.Row():
                time_plot = gr.Plot(label='XYZ trajectory')
                plot3d = gr.Plot(label='3D trajectory')

            # Closed by default: opens only when the information button is clicked.
            # The overlay is scrollable and does not modify any model or evaluation state.
            with gr.Column(visible=False, elem_id='marker-info-popup') as info_popup:
                with gr.Row():
                    gr.Markdown('## ⓘ Marker information')
                    info_close = gr.Button('✕ Close', size='sm', variant='secondary', scale=0, min_width=90)
                marker_details = gr.Markdown(value=describe_marker(choices[0]))
                marker_illustration = gr.Image(
                    value=marker_body_image(choices[0]),
                    label='Anatomical marker map — front / back',
                    interactive=False, height=470,
                    buttons=['fullscreen'] if int(gr.__version__.split('.')[0]) >= 6 else None,
                )
                gr.Markdown('**Reference image:** Anatomical front/back illustration with the same '
                            '**39 OptiTrack marker names** used in this dataset. '
                            'Marker locations on this diagram are approximate, not 3D measurements.')
                gr.Markdown(marker_reference_markdown(engine.markers))

            def show_marker_info(selected_marker):
                return gr.update(visible=True), describe_marker(selected_marker), marker_body_image(selected_marker)

            info_button.click(fn=show_marker_info, inputs=marker,
                              outputs=[info_popup, marker_details, marker_illustration])
            info_close.click(fn=lambda: gr.update(visible=False), outputs=info_popup)

            def refresh(wid, ms):
                names = engine.eligible_markers(int(wid), int(ms))
                if not names:
                    return gr.update(choices=[], value=None), describe_marker(None), marker_body_image(None)
                return (gr.update(choices=names, value=names[0]),
                        describe_marker(names[0]), marker_body_image(names[0]))

            window.change(fn=refresh, inputs=[window, duration],
                          outputs=[marker, marker_details, marker_illustration])
            duration.change(fn=refresh, inputs=[window, duration],
                            outputs=[marker, marker_details, marker_illustration])
            marker.change(fn=lambda name: (describe_marker(name), marker_body_image(name)),
                          inputs=marker, outputs=[marker_details, marker_illustration])
            run.click(fn=engine.evaluate, inputs=[window, marker, duration, model, overlays],
                      outputs=[time_plot, plot3d, table, summary, file_output])
            gr.Markdown('**Methods:** Two DL models, Python Linear, four native R imputeTS methods (if available), '
                        'and OpenSim Rigid plus explicit fallback variants (if .osim is available). '
                        '**OpenSim-derived reconstruction is our rigid baseline, not the owner’s full IK algorithm.**  '
                        '**Notes:** Deep-learning networks use only observed XYZ and visibility; hidden values are used '
                        'solely for evaluation. Original and fine-tuned models predict in normalized coordinates and '
                        'are converted back to millimeters for plots and metrics. R spline may be unavailable if R is '
                        'not installed/configured. This demo is **non-causal** (uses observations after the gap).')
        with gr.Tab("Upload & Predict"):
            from Phase7_Upload_Predict import build_upload_tab
            build_upload_tab(engine)
    return app


def main():
    parser = argparse.ArgumentParser(description='Phase 7 Gradio offline missing-marker demo')
    parser.add_argument('--check', action='store_true', help='Check paths and checkpoint loading without starting Gradio')
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--osim-path', default=None, help='Optional 2392_2024_model.osim path')
    parser.add_argument('--r-runner', default=None, help='Optional native R all-methods runner path')
    parser.add_argument('--rscript', default=None, help='Optional Rscript.exe path')
    args = parser.parse_args()
    engine = DemoEngine(osim_path=args.osim_path, r_runner=args.r_runner, rscript_exe=args.rscript)
    if args.check:
        first = engine.row_choices[0][1]
        print('Ready; selected first case', first, 'eligible markers at 250 ms:',
              len(engine.eligible_markers(first, 250)))
        return
    import gradio as gr
    launch_kwargs = {'css': MARKER_INFO_CSS} if int(gr.__version__.split('.')[0]) >= 6 else {}
    
    # Allow Gradio to serve only generated CSV exports.
    # Do not expose the entire Phase 2 dataset directory.
    export_dir = engine.output_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)

       
    # Allow Gradio to serve generated files from both workflows.
    # Restrict file access to the exports and uploads folders.
    allowed_dirs = [
        engine.output_dir / "exports",
        engine.output_dir / "uploads",
    ]

    # Ensure both output directories exist.
    for directory in allowed_dirs:
        directory.mkdir(parents=True, exist_ok=True)

    # Launch the Gradio application with explicit file permissions.
    build_app(engine).launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=False,
        inbrowser=not args.no_browser,
        show_error=True,
        allowed_paths=[
            str(directory.resolve())
            for directory in allowed_dirs
        ],
        **launch_kwargs
    )



if __name__ == '__main__':
    main()
