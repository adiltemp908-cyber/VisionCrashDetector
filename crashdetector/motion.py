"""Estimate camera motion and motion relative to the camera at 8 Hz."""
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .storage import local
from .video import decode


def motion_descriptor(clip):
    times = np.arange(0, clip.duration, .125)
    ids = np.searchsorted(clip.times, times).clip(0, len(clip.times)-1)
    earlier = np.maximum(ids-1, 0)
    ids = np.where(abs(clip.times[earlier]-times) <= abs(clip.times[ids]-times), earlier, ids)
    gray = cv2.cvtColor(clip.frames[ids[0]], cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    gy, gx = np.mgrid[6:h-5:7, 6:w-5:7]
    grid = np.column_stack((gx.ravel(), gy.ravel())).astype(np.float32)
    last_shift = np.zeros(2)
    samples = []
    for idx in ids[1:]:
        frame = cv2.cvtColor(clip.frames[idx], cv2.COLOR_RGB2GRAY)
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(gray, frame, grid, None, winSize=(15,15), maxLevel=2)
        valid = status.ravel().astype(bool)
        points = grid[valid]
        flow = (tracked.reshape(-1,2)[valid] - points).clip(-32,32)
        if len(flow):
            shift = np.median(flow, axis=0)
            residual = flow - shift
            speed = np.linalg.norm(residual, axis=1)
            offsets = points - [w/2,h/2]
            radial = (residual * offsets).sum(1) / np.maximum(np.linalg.norm(offsets,axis=1), 1)
            central = speed[(abs(offsets[:,0]) < .3*w) & (abs(offsets[:,1]) < .3*h)]
            local_motion = [*np.quantile(speed,[.5,.85,.97]), np.mean(speed > 2),
                            *np.quantile(radial,[.1,.5,.9]), np.max(central,initial=0)]
        else:
            shift = np.zeros(2)
            local_motion = [0.] * 8
        changed = cv2.absdiff(gray,frame).astype(np.float32) / 255
        samples.append([*shift, *abs(shift-last_shift), np.linalg.norm(shift),
                        *local_motion, changed.mean(), np.mean(changed > .15)])
        gray, last_shift = frame, shift
    sequence = np.asarray(samples or [[0.] * 15], dtype=np.float32)
    third = max(1, len(sequence)//3)
    return np.concatenate((sequence.mean(0), sequence.std(0), np.quantile(sequence,.9,axis=0),
                           sequence.max(0), sequence[-third:].mean(0)-sequence[:third].mean(0))).astype(np.float32)


def read_motion(row):
    cache = None
    if "sha256" in row:
        name = f"{row['sha256']}_{row.get('start',0)}_{row.get('stop')}.npy"
        cache = local(".cache/motion-v1") / name
        if cache.is_file():
            return np.load(cache, allow_pickle=False)
    clip = decode(local(row["path"]), size=96)
    if row.get("start") or row.get("stop") is not None:
        clip = clip.excerpt(row.get("start",0), row.get("stop") or clip.duration)
    features = motion_descriptor(clip)
    if cache is not None:
        cache.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as stream:
            tmp = Path(stream.name)
            np.save(stream, features, allow_pickle=False)
        try:
            if not cache.is_file():
                os.replace(tmp, cache)
        finally:
            tmp.unlink(missing_ok=True)
    return features
