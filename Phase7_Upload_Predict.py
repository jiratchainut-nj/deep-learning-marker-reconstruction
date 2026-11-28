"""Upload-and-predict module for the Phase 7 Gradio demo.

Uses the *existing trained* original/fine-tuned BiGRU weights and the Phase 2
normalization statistics. Accepts compatible OpenSim-style .trc recordings with
natural missing markers. No synthetic occlusions and no Test labels/metrics.

This module is intentionally not imported by itself to load new checkpoints;
pass the previously initialized DemoEngine into build_upload_tab(engine).
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

WINDOW = 120
STRIDE = 60
MAX_FRAMES = 100_000
UPLOAD_CHOICES = ['Fine-tuned BiGRU', 'Original BiGRU', 'Python Linear Interpolation']


def load_uploaded_trc(path: str | Path, expected_markers: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Return xyz in meters, original frames/timestamps, and validated metadata.

    Reorders *names* to Phase 2 canonical order; rejects incompatible marker
    schemas and sampling rates. Treats partial XYZ triplets as fully missing.
    """
    filepath = Path(path)
    if filepath.suffix.lower() != '.trc' or not filepath.is_file():
        raise ValueError('Please upload a valid .trc file.')
    if filepath.stat().st_size > 140 * 1024 * 1024:
        raise ValueError('File is too large for this classroom demo (max 140 MB).')
    with filepath.open('r', encoding='utf-8-sig', errors='replace') as f:
        lines = [f.readline().rstrip('\r\n') for _ in range(5)]
    if len(lines) != 5 or not all(lines[:4]):
        raise ValueError('Invalid TRC header: expected 5 header lines.')
    header_keys, header_values = lines[1].split('\t'), lines[2].split('\t')
    info = dict(zip(header_keys, header_values))
    try:
        rate = float(info['DataRate'])
        n_marker = int(float(info['NumMarkers']))
        declared_frames = int(float(info['NumFrames']))
        units = str(info['Units']).strip().lower()
    except (KeyError, ValueError) as e:
        raise ValueError('Missing or invalid TRC header fields (DataRate/NumMarkers/NumFrames/Units).') from e
    if not np.isclose(rate, 120, atol=0.01):
        raise ValueError(f'Unsupported sampling rate: {rate:g} Hz. This model requires 120 Hz.')
    if units not in ('m', 'mm'):
        raise ValueError(f'Unsupported units: {units!r}. Use meters (m) or millimeters (mm).')
    if n_marker != len(expected_markers):
        raise ValueError(f'Expected {len(expected_markers)} markers, found {n_marker}.')
    if n_marker < 1:
        raise ValueError('No markers in the TRC header.')
    entries = lines[3].split('\t')
    names = [entries[2 + 3 * j].strip() if len(entries) > 2 + 3 * j else ''
             for j in range(n_marker)]
    if any(not name for name in names) or len(set(names)) != n_marker:
        raise ValueError('Marker names are blank or duplicated in the TRC header.')
    if set(names) != set(expected_markers):
        missing = sorted(set(expected_markers) - set(names))
        extra = sorted(set(names) - set(expected_markers))
        raise ValueError('Marker names do not match Phase 2. '
                         f'Missing: {missing[:10]}. Unexpected: {extra[:10]}.')
    columns = ['Frame', 'Time'] + [f'{name}_{axis}' for name in names for axis in 'XYZ']
    expected_columns = len(columns)
    try:
        data = pd.read_csv(filepath, sep='\t', header=None, skiprows=5,
                           usecols=range(expected_columns), names=columns,
                           dtype=str, low_memory=False, on_bad_lines='error')
    except (ValueError, pd.errors.ParserError) as e:
        raise ValueError('Cannot read TRC trajectory rows. Check tab-separated X/Y/Z columns.') from e
    frames = pd.to_numeric(data['Frame'], errors='coerce').to_numpy(dtype=np.float64)
    times = pd.to_numeric(data['Time'], errors='coerce').to_numpy(dtype=np.float64)
    good = np.isfinite(frames) & np.isfinite(times)
    data = data.loc[good]
    frames, times = frames[good], times[good]
    if len(times) < WINDOW:
        raise ValueError(f'Recording has {len(times)} frames, but the model requires at least {WINDOW}.')
    if len(times) > MAX_FRAMES:
        raise ValueError(f'Recording has {len(times)} frames; limit is {MAX_FRAMES} for the demo.')
    if not np.all(np.diff(frames) == 1):
        raise ValueError('Frame indexes are not consecutive.')
    if not np.all(np.diff(times) > 0):
        raise ValueError('Time stamps are not strictly increasing.')
    observed_rate = 1.0 / np.median(np.diff(times))
    if not np.isclose(observed_rate, 120, rtol=0.02):
        raise ValueError(f'Timestamp rate is {observed_rate:.2f} Hz; expected about 120 Hz.')
    raw = data[columns[2:]].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
    raw = raw.reshape(len(times), n_marker, 3)
    aligned = raw[:, [names.index(name) for name in expected_markers], :].copy()
    aligned *= 0.001 if units == 'mm' else 1.0
    finite = np.isfinite(aligned).all(axis=2)
    partial = (np.isfinite(aligned).any(axis=2) & ~finite).sum()
    aligned[~finite] = np.nan
    missing = ~finite
    details = {
        'filename': filepath.name,
        'frames': len(times),
        'declared_frames': declared_frames,
        'markers': len(expected_markers),
        'sampling_hz': rate,
        'units': units,
        'missing_points': int(missing.sum()),
        'observed_points': int(finite.sum()),
        'partial_points': int(partial),
        'missing_markers': int(missing.any(axis=0).sum()),
    }
    return aligned, frames.astype(np.int64), times, details


def inspect_file(path: str | None, expected_markers: list[str]):
    if not path:
        return '⚠️ Upload a `.trc` file first.', None
    try:
        _xyz, _frame, _time, d = load_uploaded_trc(path, expected_markers)
    except Exception as exc:
        return f'❌ **Invalid file:** {exc}', None
    status = (
        f'✅ **File validated:** `{d["filename"]}`  \n'
        f'**Frames:** {d["frames"]:,} · **Markers:** {d["markers"]} · '
        f'**Sampling:** {d["sampling_hz"]:g} Hz · **Units:** {d["units"]}  \n'
        f'**Actually missing XYZ points:** {d["missing_points"]:,} '
        f'(across {d["missing_markers"]} markers)  \n'
        f'**Note:** Predictions will fill existing missing coordinates, not create artificial gaps. '
        'There is no ground truth for genuinely missing points.'
    )
    if d['missing_points'] == 0:
        status += ('\n\nℹ️ **No missing XYZ detected.** Clicking Predict will '
                   '**simulate one 250 ms gap** in C7 (or the first eligible marker) '
                   'and compare the prediction against the original values.')
    if d['partial_points']:
        status += (f'\n\n⚠️ {d["partial_points"]:,} partial XYZ positions were '
                   'treated as missing complete 3D points.')
    if d['declared_frames'] != d['frames']:
        status += (f'\n\n⚠️ TRC header declares {d["declared_frames"]:,} frames, '
                   f'but {d["frames"]:,} data frames were parsed.')
    # Store the source filepath, validated again at Predict time.
    return status, str(Path(path).resolve())


def windows_for_length(n: int):
    if n < WINDOW:
        raise ValueError('At least 120 frames are required.')
    starts = list(range(0, n - WINDOW + 1, STRIDE))
    if starts[-1] != n - WINDOW:
        starts.append(n - WINDOW)
    return starts


def _dl_predict(engine, raw: np.ndarray, model_name: str, batch_size=16) -> np.ndarray:
    """Sliding-window imputation over the full recording with 60-frame overlap.

    Observed positions are never changed. At overlapping window predictions,
    the unobserved positions are averaged, avoiding arbitrary seams.
    """
    if model_name not in engine.models:
        raise ValueError(f'Trained model {model_name!r} is not available.')
    n, m, c = raw.shape
    if m != engine.m or c != 3:
        raise ValueError('Wrong input shape')
    starts = windows_for_length(n)
    visible = np.isfinite(raw).all(axis=2)
    xyz = (raw - engine.mean[None]) / engine.std[None]
    xyz = np.where(visible[..., None], xyz, 0).astype(np.float32)
    features = np.concatenate([xyz, visible[..., None].astype(np.float32)], axis=2)
    if not np.isfinite(features).all():
        raise ValueError('Non-finite model features after applying visibility mask.')
    sums = np.zeros((n, m, 3), dtype=np.float64)
    counts = np.zeros((n, 1, 1), dtype=np.float32)
    model = engine.models[model_name]
    with torch.inference_mode():
        for offset in range(0, len(starts), batch_size):
            batch_starts = starts[offset:offset + batch_size]
            inputs = np.stack([features[s:s + WINDOW] for s in batch_starts])
            x = torch.from_numpy(inputs).to(engine.device)
            output = model(x).detach().cpu().numpy()
            pred = output * engine.std[None, None] + engine.mean[None, None]
            for i, start in enumerate(batch_starts):
                sums[start:start + WINDOW] += pred[i]
                counts[start:start + WINDOW] += 1
    result = (sums / np.maximum(counts, 1)).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('The neural network returned non-finite coordinates.')
    return result


def _linear_predict(raw: np.ndarray) -> np.ndarray:
    """Linear interpolator, independent for each marker/axis, full recording."""
    n, m, _ = raw.shape
    result = np.full_like(raw, np.nan, dtype=np.float32)
    xx = np.arange(n)
    for j in range(m):
        for k in range(3):
            vals = raw[:, j, k]
            ok = np.isfinite(vals)
            if ok.sum() >= 2:
                result[:, j, k] = np.interp(xx, xx[ok], vals[ok]).astype(np.float32)
    return result


def _plot_result(times: np.ndarray, original: np.ndarray, filled: np.ndarray,
                 marker_index: int, marker_name: str, truth: np.ndarray | None = None):
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True, constrained_layout=True)
    original = original[:, marker_index]
    filled = filled[:, marker_index]
    missing = ~np.isfinite(original).all(axis=1)
    # Plot downsampled view only for large files to keep the UI responsive.
    step = max(1, int(np.ceil(len(times) / 3500)))
    view = np.arange(0, len(times), step)
    for i, axis in enumerate('XYZ'):
        axes[i].plot(times[view], filled[view, i] * 1000, color='#e87516', lw=1.9,
                     label='Reconstructed' if i == 0 else None)
        axes[i].plot(times[view], original[view, i] * 1000, color='#168b77', lw=1.25,
                     label='Observed' if i == 0 else None)
        if truth is not None:
            axes[i].plot(times[view], truth[view, marker_index, i] * 1000,
                         color='#64748b', lw=1.05, ls='--',
                         label='Ground truth (demo only)' if i == 0 else None)
        axes[i].set_ylabel(f'{axis} (mm)')
        axes[i].grid(alpha=0.2)
    axes[0].legend(loc='upper right')
    axes[-1].set_xlabel('Time (s)')
    fig.suptitle(f'{marker_name} | uploaded TRC | measured vs reconstructed', fontsize=12)
    return fig


def _save_csv(engine, source: Path, model: str, raw: np.ndarray,
              full: np.ndarray, frames: np.ndarray, times: np.ndarray) -> str:
    export = engine.output_dir / 'uploads'
    export.mkdir(parents=True, exist_ok=True)
    clean_stem = re.sub(r'[^a-zA-Z0-9_-]', '_', source.stem)[:55]
    clean_model = re.sub(r'[^a-zA-Z0-9_-]', '_', model)[:50]
    path = export / f'{clean_stem}_{clean_model}_{uuid.uuid4().hex[:8]}.csv'
    record = {'Frame': frames, 'Time_s': times}
    for j, marker in enumerate(engine.markers):
        for k, axis in enumerate('XYZ'):
            record[f'{marker}_{axis}_mm'] = full[:, j, k] * 1000
    pd.DataFrame(record).to_csv(path, index=False, float_format='%.5f', na_rep='')
    return str(path)


def predict_file(engine, uploaded_path: str | None, validated_path: str | None,
                 model_name: str):
    """Invoked only after explicit check and click; no automatic predictions."""
    import gradio as gr
    if not uploaded_path or not validated_path or str(Path(uploaded_path).resolve()) != validated_path:
        raise gr.Error('Upload a .trc file and click Check file first.')
    if model_name not in UPLOAD_CHOICES:
        raise gr.Error('Please select a supported model.')
    try:
        original, frames, times, details = load_uploaded_trc(uploaded_path, engine.markers)
        # A complete recording has nothing to reconstruct. For this classroom
        # demonstration only, automatically hide one 250-ms C7 gap and retain
        # the original values exclusively for evaluation, not model inputs.
        measured = original.copy()
        missing = ~np.isfinite(measured).all(axis=2)
        synthetic = False
        fake_marker = None
        if not missing.any():
            synthetic = True
            gap_frames = 30  # 250 ms at 120 Hz
            center_start = (len(measured) - gap_frames) // 2
            candidates = (['C7'] if 'C7' in engine.markers else []) + [
                m for m in engine.markers if m != 'C7']
            for marker in candidates:
                j = engine.markers.index(marker)
                if np.isfinite(measured[center_start:center_start + gap_frames, j]).all():
                    fake_marker = marker
                    measured[center_start:center_start + gap_frames, j] = np.nan
                    break
            if fake_marker is None:
                raise ValueError('No suitable marker for the synthetic 250-ms demo gap.')
            missing = ~np.isfinite(measured).all(axis=2)
        if model_name == 'Python Linear Interpolation':
            predicted = _linear_predict(measured)
        else:
            predicted = _dl_predict(engine, measured, model_name)
        success = missing & np.isfinite(predicted).all(axis=2)
        full = measured.copy()
        full[success] = predicted[success]
        coverage = 100.0 * success.sum() / missing.sum()
        csv_path = _save_csv(engine, Path(uploaded_path), model_name, original, full, frames, times)
        preview = []
        indices = np.flatnonzero(missing)[:100]
        row_frame, row_marker = np.unravel_index(indices, missing.shape)
        for frame_i, marker_i in zip(row_frame, row_marker):
            x, y, z = full[frame_i, marker_i] * 1000
            preview.append({
                'Frame': int(frames[frame_i]), 'Time (s)': round(float(times[frame_i]), 4),
                'Marker': engine.markers[marker_i], 'X (mm)': round(float(x), 3),
                'Y (mm)': round(float(y), 3), 'Z (mm)': round(float(z), 3),
                'Status': 'Reconstructed' if success[frame_i, marker_i] else 'Unfilled',
            })
        result_table = pd.DataFrame(preview, columns=[
            'Frame', 'Time (s)', 'Marker', 'X (mm)', 'Y (mm)', 'Z (mm)', 'Status'])
        candidate = np.argsort(missing.sum(axis=0))[::-1]
        marker_index = int(candidate[0])
        plot = _plot_result(times, measured, full, marker_index, engine.markers[marker_index],
                            truth=original if synthetic else None)
        mode = (f'**Synthetic demo gap:** 250 ms in {fake_marker}' if synthetic
                else '**Real missing XYZ in uploaded file**')
        err_msg = ''
        if synthetic and success.any():
            errors = np.linalg.norm(full[success] - original[success], axis=1) * 1000
            err_msg = f'**Synthetic-gap Mean 3D Error:** {np.mean(errors):.3f} mm  \n'
        result = (f'✅ **Prediction completed** · **Model:** {model_name}  \n'
                  f'{mode}  \n'
                  f'**Missing positions:** {int(missing.sum()):,} · '
                  f'**Filled:** {int(success.sum()):,} · **Coverage:** {coverage:.1f}%  \n'
                  f'{err_msg}'
                  f'**Plot:** {engine.markers[marker_index]} (most missing points) · '
                  f'**Table:** first {len(result_table)} missing positions · '
                  '**CSV:** all frames and all 39 markers.  \n'
                  + ('The synthetic original values are used **only** for evaluation. '
                     if synthetic else '⚠️ Real missing data has no ground truth, so accuracy cannot be computed. ')
                  + 'This is offline, non-causal inference.')
        return result, result_table, plot, csv_path
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f'Prediction failed: {exc}') from exc


def build_upload_tab(engine):
    """Minimal four-control interactive workflow inside an existing gr.Blocks."""
    import gradio as gr
    gr.Markdown('### Upload new data and predict missing 3D marker positions')
    gr.Markdown('Upload **`.trc`** data with **39 matching marker names**, **120 Hz**, and '
                '**at least 120 frames**. Missing XYZ values will be reconstructed. '
                'For a complete file, the demo automatically hides 250 ms of C7 '
                'to demonstrate prediction.')
    verified = gr.State(value=None)
    with gr.Row():
        with gr.Column(scale=1):
            upload = gr.File(label='1. Upload .trc', file_types=['.trc'], type='filepath')
            check = gr.Button('2. Check file', variant='secondary')
            choice = gr.Dropdown(UPLOAD_CHOICES, value='Fine-tuned BiGRU',
                                 label='3. Select model', interactive=True)
            predict = gr.Button('4. Predict missing XYZ', variant='primary')
        with gr.Column(scale=2):
            file_status = gr.Markdown('Upload a `.trc` file, then click **Check file**.')
            pred_status = gr.Markdown('Predictions are not generated until you click **Predict**.')
            download = gr.File(label='Download reconstructed XYZ (.csv)')
    table = gr.Dataframe(label='Predicted missing XYZ (first 100 positions)', interactive=False)
    plot = gr.Plot(label='Uploaded marker trajectory (most missing points)')
    # A new file cannot inherit the previous file's verified status.
    upload.change(fn=lambda: (None, 'File changed. Click **Check file** again.'),
                  inputs=None, outputs=[verified, file_status])
    check.click(fn=lambda uploaded: inspect_file(uploaded, engine.markers), inputs=upload,
                outputs=[file_status, verified])
    predict.click(fn=lambda uploaded, approved, model: predict_file(engine, uploaded, approved, model),
                  inputs=[upload, verified, choice],
                  outputs=[pred_status, table, plot, download])
