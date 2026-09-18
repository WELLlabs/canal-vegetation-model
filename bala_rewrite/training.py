#!/usr/bin/env python3
"""
Train vegetation-blockage and structural-damage classifiers from a directory of
orthomosaic GeoTIFFs plus canal alignment shapefiles.

    python training.py <input_dir> [options]

<input_dir> holds both the imagery and the labels:
    *.tif / *.TIF   drone orthomosaics
    *.shp           canal segments carrying label fields (+ .dbf/.shx/.prj sidecars)

Writes into ./model (beside this script, created if absent; override with --model-dir):
    vegetation_blockage_model.pkl   3-class  clear / partial / blocked
    structural_damage_model.pkl     2-class  ok / damage
    training_samples.csv            one row per sampled segment (audit trail)
    training_metadata.json          feature order, label sources, CV scores

<input_dir> is only ever read from -- nothing is written back to it.

LABELS
------
Read from the shapefile attribute table, matching the schema the pipeline already
writes (see data/alignments/*/). Candidates are tried in preference order, but the
column that actually carries the most values wins -- a field that exists yet is blank
end-to-end is passed over.

    blockage : status -> actual -> predicted -> blockage
    damage   : damage -> struct_dmg -> structural -> damage_cls

Blockage values are normalised the way extract_features.py:28-30 does (substring match
on 'clear'/'part'/'block'), plus 'moderate' -> partial and 'full' -> blocked. Damage is
truthy-vs-empty: '', 'no', 'none', 'ok', '0', 'false' -> ok; anything else (e.g.
'Structural damage', 'Yes') -> damage.

Segments whose label is blank or unrecognised are dropped from that model's training
set -- they are still sampled and appear in training_samples.csv with an empty label,
so you can see what was skipped. If a shapefile carries no usable label field at all,
pass --allow-heuristic-labels to fall back to the repo's rule-based labels
(utils.classify_veg and the task3 rocky-fraction threshold); that trains a model to
reproduce a heuristic rather than ground truth, so it is off by default.

GEOMETRY
--------
Each segment is buffered into a corridor and sampled from whichever orthomosaic
contains it, following extract_features.py:88-113 -- half-width (0.5 + width/2) m for
the main mask, 1 m and 2 m for the two inner cores. Corridor width comes from the
`width` field, else from `ctype` (main 14 m / distributary 5 m / lateral 3.3 m).

Shapefile coordinates are reprojected into the raster CRS when they differ. The CRS
is read from the .prj sidecar; if absent it is inferred from coordinate magnitude.
This is deliberate: line_blockage.py:39 and export_production_pack.py:97 hardcode
`wt('EPSG:4326', CRS, ...)`, which silently corrupts NRBC segments because those are
stored in UTM 43N metres, not degrees.
"""

import os
import sys
import csv
import json
import glob
import argparse
import collections
import importlib.util
import time
import threading
import concurrent.futures as cf

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window
import cv2
import shapefile
import joblib

from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier, VotingClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, StratifiedKFold


# ── utils.py, with a standalone fallback ─────────────────────────────────────
# Loaded from ./utils.py -- this script's own directory first, then the cwd. Keeping
# training.py and utils.py side by side means the pair can be copied anywhere as a
# unit. If neither has a utils.py, equivalent definitions below are used instead.

_RANK_FALLBACK = {'clear': 0, 'partial': 1, 'blocked': 2, 'moderate': 1}


def _classify_veg_fallback(veg_frac, water_frac=None):
    """Mirror of utils.classify_veg."""
    if water_frac is not None and veg_frac > 0.55 and water_frac < 0.20:
        return 'blocked'
    if veg_frac > 0.55:
        return 'blocked'
    if veg_frac > 0.35:
        return 'partial'
    return 'clear'


def _load_utils():
    """
    Import ./utils.py by path.

    spec_from_file_location rather than a sys.path insert, so a stray utils.py
    elsewhere on the path cannot be picked up by accident.
    """
    for d in (os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
        cand = os.path.join(d, 'utils.py')
        if not os.path.isfile(cand):
            continue
        try:
            spec = importlib.util.spec_from_file_location('_training_utils', cand)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.classify_veg, mod.RANK, cand
        except Exception as e:
            print(f'warning: {cand} could not be loaded ({e}); using built-in fallback',
                  file=sys.stderr)
    return _classify_veg_fallback, _RANK_FALLBACK, None


classify_veg, RANK, UTILS_SOURCE = _load_utils()

MIN_VALID_FRAC = 0.30          # skip mostly-nodata windows     [extract_features.py:103]
MAX_WINDOW_PX = 40_000_000     # a segment's bounding window; guards against whole-canal
                               # polylines (TLBC_D95.shp is one 10.7 km line, whose window
                               # would be ~230k px across) being read into memory
DAMAGE_FLOOR = 0.04            # rocky-fraction floor           [task3/predict.py:71]
DAMAGE_PCTL = 95
WIDTH_BY_CTYPE = {'main': 14.0, 'distributary': 5.0, 'lateral': 3.3}
DEFAULT_WIDTH = 5.0

BLOCKAGE_FIELDS = ['status', 'actual', 'predicted', 'blockage']
DAMAGE_FIELDS = ['damage', 'struct_dmg', 'structural', 'damage_cls']
DAMAGE_NEGATIVE = {'', 'no', 'none', 'ok', '0', 'false', 'nil', 'na'}

FEATURE_NAMES = [
    'veg_frac', 'water_frac', 'bright_frac', 'soil_frac',
    'exg_mean', 'exg_std', 'sat_mean', 'val_mean',
    'gray_std', 'vari_mean',
    'veg_frac_core1', 'nonveg_frac_core1', 'water_frac_core1', 'veg_frac_core2',
    'veg_frac_delta',
    'edge_density', 'sobel_mean', 'hue_std',
]

BLOCKAGE_CLASSES = ['clear', 'partial', 'blocked']
DAMAGE_CLASSES = ['ok', 'damage']

PROGRESS_EVERY_S = 10.0        # heartbeat while sampling one raster
MAX_READ_ERRORS = 50           # give up on a raster after this many failed segment reads
DEFAULT_WORKERS = 8            # sampling threads; storage latency-bound, not CPU-bound,
                               # so this is not tied to core count
DEFAULT_GDAL_CACHE_MB = 512    # bigger block cache pays off once reads are spatially sorted


MODEL_DIR_NAME = 'model'


def default_model_dir():
    """
    ./model next to this script, created on demand.

    Anchored to the script rather than the cwd so the destination does not move
    depending on where training.py is invoked from -- the same rule _load_utils uses
    for ./utils.py, keeping the script, its helper and its outputs together.
    """
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_DIR_NAME)


def hms(sec):
    """Compact elapsed-time string."""
    if sec < 60:
        return f'{sec:.1f}s'
    m, s = divmod(int(round(sec)), 60)
    if m < 60:
        return f'{m}m{s:02d}s'
    h, m = divmod(m, 60)
    return f'{h}h{m:02d}m{s:02d}s'


# ── label parsing ────────────────────────────────────────────────────────────

def norm_blockage(s):
    """
    Substring normalisation, following extract_features.py:28-30.

    Extended for 'moderate': the pipeline's 4-class output (utils.to_4class) splits
    partial into partial/moderate by percentage, and utils.RANK already scores both
    as 1. The repo's own norm() predates that and drops 'moderate' on the floor, which
    would silently discard every moderate segment from the training set.
    """
    s = str(s).strip().lower()
    if 'block' in s or 'full' in s:
        return 'blocked'
    if 'part' in s or 'moderate' in s:
        return 'partial'
    if 'clear' in s:
        return 'clear'
    return None


def norm_damage(s):
    s = str(s).strip().lower()
    if s in DAMAGE_NEGATIVE:
        return 'ok'
    return 'damage'


def pick_field(fields, candidates, records, normaliser):
    """
    Best-populated candidate field, in preference order.

    Presence alone is not enough: outputs/07_blockage_finetuned/tlbc_blockage_reaches
    carries both `status` (173 labelled) and `actual` (entirely blank), so picking the
    first field that merely exists can select an empty column and silently drop every
    sample. Rank by how many values actually normalise, break ties by preference order.
    """
    lower = {f.lower(): f for f in fields}
    best = None
    for rank, c in enumerate(candidates):
        if c not in lower:
            continue
        name = lower[c]
        n = sum(1 for r in records if normaliser(r.get(name)) is not None)
        if n and (best is None or n > best[0]):
            best = (n, -rank, name)
    return best[2] if best else None


def _damage_assessed(v):
    """
    Field-ranking probe only -- NOT the label.

    task3/predict.py:88 writes 'Structural damage' or '', so a blank cell normally means
    "assessed, clean" and is a valid negative. But a column that is blank end-to-end
    means the task was never run. Ranking on non-blank cells picks the column that
    carries real assessments; the label itself still comes from norm_damage, which
    correctly reads blank as 'ok'.
    """
    return None if str(v).strip() == '' else norm_damage(v)


# ── shapefile loading ────────────────────────────────────────────────────────

def read_prj_crs(shp_path):
    prj = os.path.splitext(shp_path)[0] + '.prj'
    if not os.path.exists(prj):
        return None
    try:
        with open(prj, encoding='utf-8', errors='replace') as f:
            return CRS.from_wkt(f.read().strip())
    except Exception:
        return None


def infer_crs(shp_path, pts):
    """
    CRS from the .prj sidecar, else inferred from coordinate magnitude.

    Guards against the class of bug in line_blockage.py:39, which assumes every
    alignment is EPSG:4326 and so feeds UTM metres into a degree transform.
    """
    crs = read_prj_crs(shp_path)
    if crs is not None:
        return crs, 'prj'
    if pts.size and np.abs(pts[:, 0]).max() <= 180 and np.abs(pts[:, 1]).max() <= 90:
        return CRS.from_epsg(4326), 'inferred:degrees'
    return None, 'inferred:assume-raster-crs'


def segment_width(rec):
    """Corridor width in metres from the `width` field, else from `ctype`."""
    for key in rec:
        if key.lower() == 'width':
            try:
                w = float(rec[key])
                if w > 0:
                    return w
            except (TypeError, ValueError):
                pass
    for key in rec:
        if key.lower() == 'ctype':
            return WIDTH_BY_CTYPE.get(str(rec[key]).strip().lower(), DEFAULT_WIDTH)
    return DEFAULT_WIDTH


def load_segments(shp_path):
    """One record per shape: geometry, attributes, labels, source CRS."""
    r = shapefile.Reader(shp_path)
    fields = [f[0] for f in r.fields[1:]]
    is_poly = r.shapeTypeName.startswith('POLYGON')

    raw = []
    for sr in r.iterShapeRecords():
        pts = np.array(sr.shape.points, dtype=float)
        if len(pts) < 2:
            continue
        raw.append((pts, dict(zip(fields, sr.record))))

    recs = [rec for _, rec in raw]
    blk_f = pick_field(fields, BLOCKAGE_FIELDS, recs, norm_blockage)
    dmg_f = pick_field(fields, DAMAGE_FIELDS, recs, _damage_assessed)

    out = []
    all_pts = []
    for pts, rec in raw:
        all_pts.append(pts)
        out.append(dict(
            source=os.path.basename(shp_path),
            rec=rec,
            pts=pts,
            polygon=is_poly,
            width=segment_width(rec),
            blockage=norm_blockage(rec[blk_f]) if blk_f else None,
            damage=norm_damage(rec[dmg_f]) if dmg_f else None,
            feat=None, veg=None, water=None, rocky=None, oversized=False,
        ))
    r.close()

    stacked = np.vstack(all_pts) if all_pts else np.empty((0, 2))
    crs, how = infer_crs(shp_path, stacked)
    for s in out:
        s['crs'] = crs
    return out, fields, blk_f, dmg_f, crs, how


# ── features ─────────────────────────────────────────────────────────────────
# Verbatim from extract_features.py:32-57, so models trained here stay
# interchangeable with the existing tlbc_blockage_classifier.pkl.

def feats(rgb, mk, mc1, mc2):
    cp = mk > 0
    if cp.sum() < 15:
        return None
    r, g, b = [rgb[:, :, i].astype(np.float32) for i in range(3)]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = [hsv[:, :, i].astype(np.float32) for i in range(3)]
    exg = 2 * g - r - b
    vari = (g - r) / (g + r - b + 1e-6)
    green = (h >= 35) & (h <= 85) & (s > 40) & (v > 50)
    veg = ((exg > 25) | ((vari > 0.1) & green))
    water = (v < 120) & (b > r) & (s > 15)
    bright = (v > 180)
    soil = (s < 60) & (v >= 120) & (v <= 200) & (r > g)
    gray = (0.299 * r + 0.587 * g + 0.114 * b).astype(np.uint8)
    edges = cv2.Canny(gray, 50, 150)
    sob = np.hypot(cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3),
                   cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
    fr = lambda c, m: float((c & (m > 0)).sum()) / max(1, int((m > 0).sum()))
    return [
        fr(veg, mk), fr(water, mk), fr(bright, mk), fr(soil, mk),
        float(exg[cp].mean()), float(exg[cp].std()), float(s[cp].mean()), float(v[cp].mean()),
        float(gray[cp].std()), float(vari[cp].mean()),
        fr(veg, mc1), fr(~veg, mc1), fr(water, mc1), fr(veg, mc2),
        fr(veg, mk) - fr(veg, mc1),
        float((edges[cp] > 0).mean()), float(sob[cp].mean()), float(h[cp].std())
    ]


def rocky_fraction(rgb, mk):
    """
    Rubble/broken-rock fraction. Verbatim from task3/predict.py:19-38.

    Kept out of the feature vector: it is the source of the heuristic damage label,
    so including it would make that model a lookup of its own target.
    """
    cp = mk > 0
    if cp.sum() < 15:
        return None
    r, g, b = [rgb[:, :, i].astype(np.float32) for i in range(3)]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = [hsv[:, :, i].astype(np.float32) for i in range(3)]
    exg = 2 * g - r - b
    vari = (g - r) / (g + r - b + 1e-6)
    green = (h >= 35) & (h <= 85) & (s > 40) & (v > 50)
    g32 = (0.299 * r + 0.587 * g + 0.114 * b).astype(np.float32)
    mean = cv2.boxFilter(g32, -1, (7, 7))
    sq = cv2.boxFilter(g32 * g32, -1, (7, 7))
    lstd = np.sqrt(np.maximum(sq - mean * mean, 0.0))
    greenish = ((exg > 25) | ((vari > 0.1) & green))
    veg = greenish & (lstd > 14)
    water = (greenish & (lstd <= 14)) | ((v < 130) & (b > r) & (s > 15))
    base = ((exg < 12) & (v > 95) & (v < 235) & (s < 95)
            & (~water) & (~veg) & (lstd > 22)).astype(np.uint8)
    rocky = cv2.morphologyEx(base, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    return float((rocky & cp).sum()) / max(1, int(cp.sum()))


# ── sampling ─────────────────────────────────────────────────────────────────

def to_raster_crs(pts, src_crs, dst_crs):
    if src_crs is None or dst_crs is None or src_crs == dst_crs:
        return pts
    xs, ys = warp_transform(src_crs, dst_crs, pts[:, 0].tolist(), pts[:, 1].tolist())
    return np.column_stack([xs, ys])


def spatial_sort(segs, crs, transform):
    """
    Order segments by their pixel position in the raster.

    Shapefile order bounces around a 28k x 19k image, so consecutive windowed reads
    land in unrelated blocks and every one misses the GDAL block cache. Visiting them
    in row/col order lets neighbouring 50 m reaches reuse blocks their predecessor
    just pulled in -- a large win on high-latency storage, and free otherwise.
    """
    keyed = []
    for s in segs:
        try:
            pts = to_raster_crs(s['pts'], s['crs'], crs)
            r, c = rasterio.transform.rowcol(transform,
                                             [float(pts[:, 0].mean())],
                                             [float(pts[:, 1].mean())])
            keyed.append(((int(r[0]), int(c[0])), s))
        except Exception:
            keyed.append(((1 << 30, 1 << 30), s))   # unprojectable: sort last
    keyed.sort(key=lambda kv: kv[0])
    return [s for _, s in keyed]


def sample_against_raster(path, pending, workers):
    """
    Sample every pending segment against one raster.

    With workers > 1 each thread opens its own DatasetReader: a single rasterio
    handle is NOT thread-safe. GDAL releases the GIL during reads, so threads
    overlap the storage latency that dominates on network-mounted input.

    Returns (n_sampled, n_errors). Raises RasterioIOError if the file cannot open.
    """
    t0 = time.time()
    tlocal = threading.local()
    handles, hlock = [], threading.Lock()

    def get_src():
        src = getattr(tlocal, 'src', None)
        if src is None:
            src = rasterio.open(path)
            tlocal.src = src
            with hlock:
                handles.append(src)
        return src

    try:
        src0 = get_src()
        px_m = abs(src0.transform.a)
        bounds, transform, crs = src0.bounds, src0.transform, src0.crs
        print(f'    {src0.width}x{src0.height} px, {src0.count} bands, '
              f'CRS {crs.to_string() if crs else "none"}, {px_m:.4f} m/px '
              f'(open took {hms(time.time() - t0)})', flush=True)

        ts = time.time()
        ordered = spatial_sort(pending, crs, transform)
        print(f'    ordered {len(ordered)} shapes by raster position in {hms(time.time() - ts)}'
              f'{"" if workers == 1 else f", sampling with {workers} threads"}', flush=True)

        total = len(ordered)
        state = dict(n=0, errs=0, done=0, t1=time.time(), last=time.time(), stop=False)
        plock = threading.Lock()

        def account(ok, err):
            """Tally one finished segment and emit the heartbeat. Holds plock."""
            with plock:
                state['done'] += 1
                if ok:
                    state['n'] += 1
                if err is not None:
                    state['errs'] += 1
                    if state['errs'] == 1:
                        print(f'    read error ({err}) - continuing past it', flush=True)
                    if state['errs'] >= MAX_READ_ERRORS and state['n'] == 0:
                        state['stop'] = True
                now = time.time()
                if now - state['last'] >= PROGRESS_EVERY_S:
                    rate = state['done'] / max(1e-9, now - state['t1'])
                    print(f"    {state['done']}/{total} checked, {state['n']} sampled, "
                          f"{hms(now - state['t1'])} elapsed, "
                          f"~{hms((total - state['done']) / rate)} left "
                          f'({rate:.1f} shapes/s)', flush=True)
                    state['last'] = now
                return state['stop']

        def work(seg):
            try:
                return sample_segment(get_src(), seg, bounds, px_m), None
            except Exception as e:
                return False, e

        if workers == 1:
            for seg in ordered:
                ok, err = sample_segment_guarded(src0, seg, bounds, px_m)
                if account(ok, err):
                    print(f'    abandoning after {state["errs"]} read failures - '
                          f'the file is probably truncated', flush=True)
                    break
        else:
            with cf.ThreadPoolExecutor(max_workers=workers) as ex:
                futures = [ex.submit(work, s) for s in ordered]
                for fut in cf.as_completed(futures):
                    ok, err = fut.result()
                    if account(ok, err):
                        for f in futures:
                            f.cancel()
                        print(f'    abandoning after {state["errs"]} read failures - '
                              f'the file is probably truncated', flush=True)
                        break
        return state['n'], state['errs']
    finally:
        for h in handles:
            try:
                h.close()
            except Exception:
                pass


def sample_segment_guarded(src, seg, bounds, px_m):
    """sample_segment, returning the exception instead of raising it."""
    try:
        return sample_segment(src, seg, bounds, px_m), None
    except Exception as e:
        return False, e


def sample_segment(src, seg, bounds, px_m):
    """
    Buffer one segment into a corridor and extract features.
    Window construction follows extract_features.py:88-113.
    """
    pts = to_raster_crs(seg['pts'], seg['crs'], src.crs)
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    if not (bounds.left <= cx <= bounds.right and bounds.bottom <= cy <= bounds.top):
        return False

    H, W = src.height, src.width
    hw = max(2, int((0.5 + seg['width'] / 2) / px_m))
    h1 = max(1, int(1.0 / px_m))
    h2 = max(1, int(2.0 / px_m))

    rr, cc = rasterio.transform.rowcol(src.transform, pts[:, 0].tolist(), pts[:, 1].tolist())
    rr, cc = np.array(rr), np.array(cc)
    ins = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
    rr, cc = rr[ins], cc[ins]
    if len(rr) < 2:
        return False

    r0, r1 = max(0, rr.min() - hw), min(H, rr.max() + hw)
    a0, a1 = max(0, cc.min() - hw), min(W, cc.max() + hw)
    if r1 - r0 < 4 or a1 - a0 < 4:
        return False
    if (r1 - r0) * (a1 - a0) > MAX_WINDOW_PX:
        seg['oversized'] = True
        return False

    d = src.read(window=Window(a0, r0, a1 - a0, r1 - r0))
    if d.shape[0] < 3:
        return False
    rgb = np.transpose(d[:3], (1, 2, 0))
    valid = (d[3] == 255) if d.shape[0] >= 4 else (rgb.sum(axis=2) > 0)
    if valid.mean() < MIN_VALID_FRAC:
        return False
    if rgb.dtype != np.uint8:
        hi = float(np.nanmax(rgb)) if np.isfinite(rgb).any() else 0.0
        rgb = np.clip(rgb.astype(np.float32) * (255.0 / hi if hi > 255 else 1.0),
                      0, 255).astype(np.uint8)

    loc = np.column_stack([cc - a0, rr - r0]).astype(np.int32)
    mk = np.zeros(rgb.shape[:2], np.uint8)
    mc1 = np.zeros_like(mk)
    mc2 = np.zeros_like(mk)
    if seg['polygon']:
        cv2.fillPoly(mk, [loc], 255)
        cv2.polylines(mc1, [loc], True, 255, 2 * h1)
        cv2.polylines(mc2, [loc], True, 255, 2 * h2)
    else:
        cv2.polylines(mk, [loc], False, 255, 2 * hw)
        cv2.polylines(mc1, [loc], False, 255, 2 * h1)
        cv2.polylines(mc2, [loc], False, 255, 2 * h2)
    mk = ((mk > 0) & valid).astype(np.uint8)

    fv = feats(rgb, mk, mc1, mc2)
    if fv is None:
        return False
    rk = rocky_fraction(rgb, mk)
    if rk is None:
        return False

    seg['feat'] = fv
    seg['veg'] = fv[0]
    seg['water'] = fv[1]
    seg['rocky'] = rk
    seg['image'] = os.path.basename(src.name)
    return True


# ── training ─────────────────────────────────────────────────────────────────

def model_zoo():
    # n_jobs only on the forests: cross_val_predict is left serial so the two levels
    # cannot oversubscribe the (often 2) available cores.
    rf = RandomForestClassifier(400, min_samples_leaf=2, class_weight='balanced',
                                random_state=0, n_jobs=-1)
    et = ExtraTreesClassifier(400, min_samples_leaf=2, class_weight='balanced',
                              random_state=0, n_jobs=-1)
    hg = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                                        l2_regularization=1.0, random_state=0)
    mlp = make_pipeline(StandardScaler(),
                        MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2,
                                      max_iter=2000, random_state=0))
    vote = VotingClassifier([('rf', rf), ('hg', hg), ('mlp', mlp)], voting='soft')
    return {'RF': rf, 'ExtraTrees': et, 'HistGB': hg,
            'MLP(neural net)': mlp, 'Voting ensemble': vote}


def train_one(title, X, y, ranked):
    """5-fold CV over the zoo, refit the winner. Mirrors extract_features.py:125-145."""
    counts = collections.Counter(y.tolist())
    print(f'\n{title}: {len(X)} labelled samples {dict(counts)}', flush=True)
    if len(X) == 0:
        print('  SKIPPED - no labelled samples.', flush=True)
        return None, None
    if len(counts) < 2:
        print(f"  SKIPPED - only one class present ('{next(iter(counts))}'). Nothing to learn.",
              flush=True)
        return None, None
    n_splits = max(2, min(5, min(counts.values())))
    if n_splits < 5:
        print(f'  note: rarest class has {min(counts.values())} samples, using {n_splits}-fold CV',
              flush=True)

    skf = StratifiedKFold(n_splits, shuffle=True, random_state=0)
    zoo = model_zoo()
    print(f'  {n_splits}-fold CV over {len(zoo)} models on {len(X)}x{X.shape[1]} features '
          f'(the ensemble refits its 3 members, so it is the slow one)', flush=True)
    best, scores, times = None, {}, {}
    t_all = time.time()
    for mi, (nm, mdl) in enumerate(zoo.items(), 1):
        print(f'  [{mi}/{len(zoo)}] {nm} - cross-validating ...', flush=True)
        t0 = time.time()
        try:
            cvp = cross_val_predict(mdl, X, y, cv=skf)
        except Exception as e:
            print(f'      failed after {hms(time.time() - t0)}: {e}', flush=True)
            continue
        dt = time.time() - t0
        times[nm] = round(dt, 1)
        ex = 100 * (cvp == y).mean()
        scores[nm] = round(float(ex), 2)
        line = f'      exact {ex:.1f}%'
        if ranked:
            wi = 100 * np.mean([abs(RANK[p] - RANK[t]) <= 1 for p, t in zip(cvp, y)])
            bina = 100 * np.mean([(p == 'clear') == (t == 'clear') for p, t in zip(cvp, y)])
            line += f'  within-1 {wi:.1f}%  clear-vs-rest {bina:.1f}%'
        print(line + f'  [{hms(dt)}]', flush=True)
        if best is None or ex > best[1]:
            best = (nm, ex, mdl)
    if best is None:
        return None, None
    nm, ex, mdl = best
    print(f'  BEST: {nm} ({ex:.1f}% exact) - refitting on all {len(X)} samples ...', flush=True)
    t0 = time.time()
    mdl.fit(X, y)
    print(f'  refit in {hms(time.time() - t0)}; {title.lower()} total '
          f'{hms(time.time() - t_all)}', flush=True)
    return mdl, dict(best=nm, cv_exact=round(float(ex), 2), cv_folds=n_splits,
                     n_samples=int(len(X)), all_scores=scores, seconds=times)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input_dir', help='directory holding the .tif orthomosaics and .shp labels')
    ap.add_argument('--allow-heuristic-labels', action='store_true',
                    help='fill missing labels from the repo rule-based heuristics '
                         '(trains against a rule, not ground truth)')
    ap.add_argument('--workers', type=int, default=DEFAULT_WORKERS,
                    help=f'threads used to sample one raster (default {DEFAULT_WORKERS}; '
                         '1 = sequential). Helps most on network-mounted input; pushing it '
                         'far higher can trip storage rate limits and get slower')
    ap.add_argument('--gdal-cache', type=int, default=DEFAULT_GDAL_CACHE_MB,
                    help=f'GDAL block cache in MB (default {DEFAULT_GDAL_CACHE_MB})')
    ap.add_argument('--model-dir', default=None,
                    help=f'where to write the models and reports '
                         f'(default: ./{MODEL_DIR_NAME} beside training.py, created if absent)')
    args = ap.parse_args()
    args.workers = max(1, args.workers)

    t_run = time.time()
    d = os.path.abspath(args.input_dir)
    if not os.path.isdir(d):
        sys.exit(f'not a directory: {d}')

    print(f'== scanning {d} ==', flush=True)
    t0 = time.time()
    images = sorted(set(glob.glob(os.path.join(d, '**', '*.tif'), recursive=True)
                        + glob.glob(os.path.join(d, '**', '*.TIF'), recursive=True)))
    shapes = sorted(glob.glob(os.path.join(d, '**', '*.shp'), recursive=True))
    if not images:
        sys.exit(f'no .tif files found under {d}')
    if not shapes:
        sys.exit(f'no .shp files found under {d} (labels come from the shapefile attribute table)')
    print(f'{len(images)} orthomosaic(s), {len(shapes)} shapefile(s) '
          f'(scan took {hms(time.time() - t0)})', flush=True)
    print(f'thresholds from {UTILS_SOURCE}' if UTILS_SOURCE else
          'thresholds from built-in fallback (no ./utils.py found)',
          flush=True)
    if d.startswith('/content/drive') or '/drive/MyDrive' in d:
        print('note: input is on mounted Google Drive - every windowed read is a network '
              'round-trip. Copying the rasters to local /content disk first is typically '
              'an order of magnitude faster.', flush=True)

    print('\n== reading shapefiles ==', flush=True)
    segs = []
    for sp in shapes:
        t0 = time.time()
        try:
            got, fields, blk_f, dmg_f, crs, how = load_segments(sp)
        except Exception as e:
            print(f'  {os.path.basename(sp)}: unreadable ({e})', flush=True)
            continue
        crs_txt = crs.to_string() if crs is not None else 'assume raster CRS'
        print(f'  {os.path.basename(sp)}: {len(got)} shapes | CRS {crs_txt} ({how}) | '
              f'blockage<-{blk_f or "none"} damage<-{dmg_f or "none"} '
              f'[{hms(time.time() - t0)}]', flush=True)
        segs.extend(got)

    if not segs:
        sys.exit('no usable shapes found in the supplied shapefiles')

    print(f'\n== sampling {len(segs)} shapes against {len(images)} orthomosaic(s) '
          f'({args.workers} thread(s), {args.gdal_cache} MB GDAL cache, '
          f'{os.cpu_count()} cpu(s) visible) ==', flush=True)
    t_sample = time.time()
    env = rasterio.Env(GDAL_CACHEMAX=args.gdal_cache,
                       GDAL_NUM_THREADS='ALL_CPUS',
                       VSI_CACHE=True)
    with env:
      for ti, op in enumerate(images, 1):
          pending = [s for s in segs if s['feat'] is None]
          if not pending:
              print(f'[{ti}/{len(images)}] every shape already sampled - '
                    f'skipping the remaining {len(images) - ti + 1} raster(s)', flush=True)
              break
          name = os.path.basename(op)
          try:
              size_mb = os.path.getsize(op) / 1e6
          except OSError:
              size_mb = 0.0
          print(f'[{ti}/{len(images)}] opening {name} '
                f'({size_mb:,.0f} MB, {len(pending)} shapes still unsampled) ...', flush=True)

          t0 = time.time()
          try:
              n, errs = sample_against_raster(op, pending, args.workers)
          except rasterio.RasterioIOError as e:
              print(f'    FAILED to open after {hms(time.time() - t0)}: {e}', flush=True)
              continue
          print(f'    done: sampled {n}/{len(pending)}'
                + (f', {errs} read error(s)' if errs else '')
                + f' in {hms(time.time() - t0)}', flush=True)
    print(f'== sampling finished in {hms(time.time() - t_sample)} ==', flush=True)

    rows = [s for s in segs if s['feat'] is not None]
    over = [s for s in segs if s['feat'] is None and s['oversized']]
    if over:
        srcs = sorted({s['source'] for s in over})
        print(f'  {len(over)} shape(s) skipped as too large to window ({", ".join(srcs)}) - '
              f'these look like whole-canal alignments; supply chainage-segmented ones instead',
              flush=True)
    if not rows:
        sys.exit('no segment overlapped any orthomosaic - check that the shapefile CRS '
                 'and the raster CRS describe the same area')
    print(f'\nsampled {len(rows)}/{len(segs)} segments', flush=True)

    # Heuristic fill, only where a real label is missing and the user opted in ---
    rocks = [r['rocky'] for r in rows]
    dmg_thresh = max(DAMAGE_FLOOR, float(np.percentile(rocks, DAMAGE_PCTL)))
    filled_blk = filled_dmg = 0
    if args.allow_heuristic_labels:
        for r in rows:
            if r['blockage'] is None:
                r['blockage'] = classify_veg(r['veg'], r['water'])
                filled_blk += 1
            if r['damage'] is None:
                r['damage'] = 'damage' if r['rocky'] >= dmg_thresh else 'ok'
                filled_dmg += 1
        print(f'heuristic fill: {filled_blk} blockage, {filled_dmg} damage '
              f'(damage threshold rocky >= {dmg_thresh:.3f})', flush=True)

    X_all = np.nan_to_num(np.array([r['feat'] for r in rows], dtype=np.float64),
                          nan=0.0, posinf=0.0, neginf=0.0)
    blk_idx = [i for i, r in enumerate(rows) if r['blockage'] in BLOCKAGE_CLASSES]
    dmg_idx = [i for i, r in enumerate(rows) if r['damage'] in DAMAGE_CLASSES]
    n_blk_missing = len(rows) - len(blk_idx)
    n_dmg_missing = len(rows) - len(dmg_idx)
    if n_blk_missing:
        print(f'  {n_blk_missing} segments have no usable blockage label (excluded)', flush=True)
    if n_dmg_missing:
        print(f'  {n_dmg_missing} segments have no usable damage label (excluded)', flush=True)

    print('\n== training ==', flush=True)
    t_train = time.time()
    blk_model, blk_meta = train_one(
        'VEGETATION BLOCKAGE', X_all[blk_idx],
        np.array([rows[i]['blockage'] for i in blk_idx]), ranked=True)
    dmg_model, dmg_meta = train_one(
        'STRUCTURAL DAMAGE', X_all[dmg_idx],
        np.array([rows[i]['damage'] for i in dmg_idx]), ranked=False)
    print(f'\n== training finished in {hms(time.time() - t_train)} ==', flush=True)

    label_src = 'shapefile attributes'
    if filled_blk or filled_dmg:
        label_src += f' + heuristic fill ({filled_blk} blockage, {filled_dmg} damage)'

    out_dir = os.path.abspath(args.model_dir) if args.model_dir else default_model_dir()
    os.makedirs(out_dir, exist_ok=True)
    print(f'\n== writing outputs to {out_dir} ==', flush=True)

    written = []
    for model, meta, fname, classes in (
            (blk_model, blk_meta, 'vegetation_blockage_model.pkl', BLOCKAGE_CLASSES),
            (dmg_model, dmg_meta, 'structural_damage_model.pkl', DAMAGE_CLASSES)):
        if model is None:
            continue
        out = os.path.join(out_dir, fname)
        joblib.dump({'model': model, 'features': FEATURE_NAMES, 'classes': classes,
                     'label_source': label_src, 'damage_threshold': dmg_thresh,
                     'cv': meta}, out)
        written.append(out)
        print(f'saved {out}', flush=True)

    csv_path = os.path.join(out_dir, 'training_samples.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['source_shp', 'image', 'canal', 'chainage', 'width',
                    'blockage', 'damage', 'veg_frac', 'water_frac', 'rocky_frac'])
        for r in rows:
            rec = r['rec']
            get = lambda k: next((rec[x] for x in rec if x.lower() == k), '')
            w.writerow([r['source'], r.get('image', ''), get('canal'), get('chainage'),
                        f"{r['width']:.2f}", r['blockage'] or '', r['damage'] or '',
                        f"{r['veg']:.4f}", f"{r['water']:.4f}", f"{r['rocky']:.4f}"])
    print(f'saved {csv_path}', flush=True)

    meta_path = os.path.join(out_dir, 'training_metadata.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump({'n_images': len(images), 'n_shapefiles': len(shapes),
                   'n_shapes': len(segs), 'n_sampled': len(rows),
                   'label_source': label_src, 'damage_threshold': dmg_thresh,
                   'features': FEATURE_NAMES,
                   'blockage': blk_meta, 'damage': dmg_meta,
                   'blockage_distribution': dict(collections.Counter(
                       r['blockage'] for r in rows if r['blockage'])),
                   'damage_distribution': dict(collections.Counter(
                       r['damage'] for r in rows if r['damage']))},
                  f, indent=2)
    print(f'saved {meta_path}', flush=True)
    print(f'\n== total run time {hms(time.time() - t_run)} ==', flush=True)

    if not written:
        sys.exit('no model could be trained - check the label distribution above')


if __name__ == '__main__':
    main()
