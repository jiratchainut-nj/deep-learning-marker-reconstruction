"""OpenSim marker-geometry rigid-body baseline (NOT OpenSim inverse kinematics).

Reads marker attachment points from an .osim file. For a hidden marker, estimates
its global 3D location using visible markers attached to the SAME OpenSim body,
rigid alignment (Kabsch), and no knowledge of the hidden ground truth.

Requires only numpy and Python's standard-library XML parser.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict
import xml.etree.ElementTree as ET
import numpy as np

@dataclass(frozen=True)
class OsimMarkerInfo:
    name: str
    body: str
    local_xyz: np.ndarray


def read_osim_marker_info(osim_path):
    """Return dict of name -> OsimMarkerInfo for MarkerSet markers."""
    root = ET.parse(str(osim_path)).getroot()
    markers = root.findall('.//MarkerSet/objects/Marker')
    if not markers:
        markers = root.findall('.//Marker')
    result = {}
    for marker in markers:
        name = marker.attrib.get('name')
        parent = (marker.findtext('socket_parent_frame') or '').strip()
        position = (marker.findtext('location') or '').strip()
        if not name or not parent or not position:
            raise ValueError('Marker name, socket_parent_frame, or location missing: ' + str(name))
        body = parent.rsplit('/', 1)[-1]
        point = np.fromstring(position, sep=' ', dtype=np.float64)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError(f'Invalid .osim location for marker {name}: {position}')
        if name in result:
            raise ValueError(f'Duplicate OpenSim marker: {name}')
        result[name] = OsimMarkerInfo(name=name, body=body, local_xyz=point)
    if not result:
        raise ValueError('No MarkerSet markers found in ' + str(osim_path))
    return result


def rigid_fit_predict(local_anchors, global_anchors, local_query, singular_tol=1e-5):
    """Predict 3D query in global frame via proper rigid Kabsch alignment.

    Uses >=3 non-collinear anchors. Arrays should be in meters. Returns
    (query_xyz, anchor_rms_m) or (None, np.nan) when non-identifiable.
    """
    a = np.asarray(local_anchors, dtype=np.float64)
    b = np.asarray(global_anchors, dtype=np.float64)
    q = np.asarray(local_query, dtype=np.float64)
    if a.ndim != 2 or a.shape != b.shape or a.shape[1] != 3 or len(a) < 3:
        return None, np.nan
    if q.shape != (3,) or not np.isfinite(a).all() or not np.isfinite(b).all():
        return None, np.nan
    a0, b0 = a.mean(axis=0), b.mean(axis=0)
    aa, bb = a-a0, b-b0
    # 3 non-collinear anchors are sufficient; rank >= 2 is required.
    if np.linalg.svd(aa, compute_uv=False)[1] <= singular_tol:
        return None, np.nan
    U, _s, Vt = np.linalg.svd(aa.T @ bb)
    correction = np.eye(3)
    correction[2, 2] = -1.0 if np.linalg.det(Vt.T @ U.T) < 0 else 1.0
    R = Vt.T @ correction @ U.T
    predicted_anchors = aa @ R.T + b0
    rms = float(np.sqrt(np.mean(np.sum((predicted_anchors-b)**2, axis=1))))
    predicted_query = (q-a0) @ R.T + b0
    return predicted_query, rms


class OpenSimRigidBaseline:
    """Per-frame same-body rigid Kabsch reconstruction with an explicit coverage mask."""
    def __init__(self, osim_path, marker_names):
        self.marker_names = list(map(str, marker_names))
        if len(set(self.marker_names)) != len(self.marker_names):
            raise ValueError('Duplicate marker names in Phase 2')
        self.info = read_osim_marker_info(osim_path)
        missing = set(self.marker_names) - set(self.info)
        if missing:
            raise ValueError('Markers missing from .osim: ' + ', '.join(sorted(missing)))
        self.names_by_body = defaultdict(list)
        for i, name in enumerate(self.marker_names):
            self.names_by_body[self.info[name].body].append(i)
        self.local_xyz = np.stack([self.info[n].local_xyz for n in self.marker_names])
        self.body_of_marker = [self.info[n].body for n in self.marker_names]

    def predict_hidden_frames(self, masked_xyz, marker_index, hidden_frames,
                              max_anchor_rms_m=None):
        """Estimate a *single* hidden marker's positions on selected frames.

        masked_xyz: (T, M, 3) input with hidden target locations = np.nan.
        Returns (predicted_xyz (H,3), support (H,), fit_rms_m (H,), body).
        
        max_anchor_rms_m: optional threshold, must be set using TRAIN set,
        NOT selected on held-out validation/test performance.
        """
        arr = np.asarray(masked_xyz, dtype=np.float64)
        frames = np.asarray(hidden_frames, dtype=int)
        if arr.ndim != 3 or arr.shape[1:] != (len(self.marker_names),3):
            raise ValueError(f'Expected (T,{len(self.marker_names)},3); got {arr.shape}')
        if len(frames) < 1 or (frames < 0).any() or (frames >= len(arr)).any():
            raise ValueError('Invalid hidden frames')
        mi = int(marker_index)
        group = [i for i in self.names_by_body[self.body_of_marker[mi]] if i != mi]
        pred = np.full((len(frames),3), np.nan, dtype=np.float64)
        good = np.zeros(len(frames), dtype=bool)
        fit_rms = np.full(len(frames), np.nan, dtype=np.float64)
        query = self.local_xyz[mi]
        if len(group) < 3:
            return pred, good, fit_rms, self.body_of_marker[mi]
        for j, frame in enumerate(frames):
            # Only visible points can anchor the rigid pose.
            usable = [i for i in group if np.isfinite(arr[frame,i,:]).all()]
            if len(usable) < 3:
                continue
            estimated, rms = rigid_fit_predict(self.local_xyz[usable],arr[frame,usable,:],query)
            if estimated is not None and (max_anchor_rms_m is None or rms <= max_anchor_rms_m):
                pred[j,:] = estimated
                good[j] = True
                fit_rms[j] = rms
        return pred, good, fit_rms, self.body_of_marker[mi]


def _self_test():
    import tempfile
    # 4 coplanar markers, one hidden; recover an exactly rigid synthetic pose.
    geometry=np.array([[0,0,0],[0.1,0,0],[0,0.2,0],[0.1,0.2,0]],float)
    theta=0.6
    rot=np.array([[np.cos(theta),-np.sin(theta),0],
                  [np.sin(theta),np.cos(theta),0],[0,0,1]])
    transformed=geometry@rot.T+np.array([0.5,1.2,0.4])
    pred,rms=rigid_fit_predict(geometry[:3],transformed[:3],geometry[3])
    assert pred is not None and np.allclose(pred, transformed[3],atol=1e-10), (pred, transformed[3])
    assert rms < 1e-10
    return True

if __name__ == '__main__':
    print('Rigid fit smoke test:', 'PASS' if _self_test() else 'FAIL')
