#!/usr/bin/env python3
"""
Predict vegetation blockage and structural damage across one orthomosaic.

    python production.py <image.tif> [options]

Loads vegetation_blockage_model.pkl and structural_damage_model.pkl from ./model and
writes ./output/<image>_predictions.geojson -- one LineString per 50 m reach carrying
both predictions.

Standalone by design: it does not import training.py or testing.py. The 18-feature
extractor, the corridor geometry and the canal detector are all vendored below. The
one guard against that duplication drifting is the feature contract -- every .pkl
records the FEATURE_NAMES it was fitted on, and this script refuses to run if that
list disagrees with its own. A silent mismatch would produce confident nonsense.

NO SHAPEFILE, SO THE CANAL MUST BE FOUND FIRST
----------------------------------------------
training.py and testing.py take the canal centreline from an alignment shapefile.
Here the input is a bare raster, so the corridor is detected from the imagery using
the classical extractor from pipeline/task1_canal_detection/03_canal_extraction.py
(the v3 notebook version, which scales its thresholds by ground sample distance and
applies the linearity filter -- task1/predict.py does neither).

Be aware of what that costs. That notebook measured concrete canal widths of
0.21-0.6 m where tlbc_segments.shp records 14 m, so the detector finds canal-LIKE
linear features rather than the full channel, and the reaches it produces will not
line up exactly with the surveyed alignment. Predictions are only as good as the
corridor they are measured over. Where a hand-traced alignment exists, sampling it
directly (as training.py does) is materially more reliable than this path.

Pass --alignment <file.shp> to use a surveyed centreline instead of the detector;
that reproduces training-time geometry exactly and is the recommended mode when a
shapefile is available.

OUTPUT
------
GeoJSON, WGS84 lon/lat as required by RFC 7946, regardless of the raster CRS.
Per-feature properties:
    reach_id, chainage_start_m, chainage_end_m, length_m, width_m
    blockage        clear | partial | blocked          (model, 3-class)
    blockage_4class clear | partial | moderate | blocked (repo's to_4class mapping)
    blockage_conf   predicted-class probability, if the estimator exposes one
    damage          ok | damage
    damage_conf
    veg_frac, water_frac, rocky_frac, source_image
"""

import os
import sys
import json
import time
import argparse
import collections
import importlib.util
import threading
import concurrent.futures as cf

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window
import cv2
from skimage.morphology import skeletonize, remove_small_objects
from skimage.measure import label as cc_label
from skimage.measure import regionprops
import joblib

MODEL_DIR_NAME = 'model'
OUTPUT_DIR_NAME = 'output'

REACH_M = 50.0                 # reach length, matching the 50 m chainage of the pipeline
MIN_VALID_FRAC = 0.30          # skip mostly-nodata windows      [extract_features.py:103]
MIN_PATH_PX = 20               # ignore skeleton fragments shorter than this
PROGRESS_EVERY_S = 10.0        # heartbeat while measuring reaches
DETECT_MAX_PX = 4000           # detection runs on an overview no larger than this
DEFAULT_WORKERS = 8
DEFAULT_GDAL_CACHE_MB = 512
WIDTH_MIN_M, WIDTH_MAX_M = 1.0, 30.0    # clamp for detector-derived widths
DEFAULT_WIDTH_M = 5.0

FEATURE_NAMES = [
    'veg_frac', 'water_frac', 'bright_frac', 'soil_frac',
    'exg_mean', 'exg_std', 'sat_mean', 'val_mean',
    'gray_std', 'vari_mean',
    'veg_frac_core1', 'nonveg_frac_core1', 'water_frac_core1', 'veg_frac_core2',
    'veg_frac_delta',
    'edge_density', 'sobel_mean', 'hue_std',
]


# ── ./utils.py if present, else the same definitions inline ──────────────────

def _to_4class_fallback(c3, pct):
    """Mirror of utils.to_4class."""
    if c3 == 'clear':
        return 'clear'
    if c3 == 'blocked':
        return 'blocked'
    return 'partial' if pct <= 30 else 'moderate'


def _load_utils():
    for d in (os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
        cand = os.path.join(d, 'utils.py')
        if not os.path.isfile(cand):
            continue
        try:
            spec = importlib.util.spec_from_file_location('_prod_utils', cand)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.to_4class, cand
        except Exception as e:
            print(f'warning: {cand} could not be loaded ({e}); using built-in fallback',
                  file=sys.stderr)
    return _to_4class_fallback, None


to_4class, UTILS_SOURCE = _load_utils()


def hms(sec):
    if sec < 60:
        return f'{sec:.1f}s'
    m, s = divmod(int(round(sec)), 60)
    if m < 60:
        return f'{m}m{s:02d}s'
    h, m = divmod(m, 60)
    return f'{h}h{m:02d}m{s:02d}s'


def default_dir(name):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


# ── features (vendored verbatim from extract_features.py:32-57) ──────────────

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
    """Rubble fraction, vendored from task3/predict.py:19-38. Reported, not a feature."""
    cp = mk > 0
    if cp.sum() < 15:
        return 0.0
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


# ── canal detection (vendored from 03_canal_extraction.py, v3 notebook) ──────

def linearity_filter(mask, min_aspect=2.5, max_blob_area=None):
    labeled = cc_label(mask, connectivity=2)
    out = np.zeros_like(mask, dtype=bool)
    for region in regionprops(labeled):
        if region.area < 8:
            continue
        minor = region.minor_axis_length
        aspect = region.major_axis_length / minor if minor > 1e-3 else region.major_axis_length
        if aspect >= min_aspect or (max_blob_area and region.area <= max_blob_area):
            out[labeled == region.label] = True
    return out


def detect_canal(rgb, valid, px_m):
    """Concrete + earthen linear features as one corridor mask."""
    r, g, b = [rgb[:, :, i].astype(np.float32) for i in range(3)]
    bright = (r + g + b) / 3.0
    grey = np.abs(r - g) + np.abs(g - b)
    d = g + r - b
    vi = np.clip((g - r) / np.where(np.abs(d) < 1e-6, 1e-6, d), -1, 1)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    c_raw = (valid & (vi < 0.06) & (bright > 120) & (grey < 25)).astype(np.uint8)
    c_raw = cv2.morphologyEx(c_raw, cv2.MORPH_OPEN, k3)
    c_raw = cv2.morphologyEx(c_raw, cv2.MORPH_CLOSE, k5)
    concrete = linearity_filter(c_raw.astype(bool), max_blob_area=int((3.0 / px_m) ** 2))

    e_raw = (valid & (vi < 0.09) & (bright > 65) & (bright < 215)
             & (r > b + 3) & (grey >= 10) & ~concrete).astype(np.uint8)
    e_raw = cv2.morphologyEx(e_raw, cv2.MORPH_OPEN, k3)
    e_raw = cv2.morphologyEx(e_raw, cv2.MORPH_CLOSE, k3)
    earthen = linearity_filter(e_raw.astype(bool), max_blob_area=int((2.0 / px_m) ** 2))

    return remove_small_objects(concrete | earthen, 200)


# ── skeleton -> ordered centrelines -> reaches ───────────────────────────────

def order_path(pixels):
    """Walk a simple skeleton branch end to end, so points come out in order."""
    pts = [tuple(p) for p in pixels]
    s = set(pts)

    def nbrs(p):
        r, c = p
        return [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if (dr or dc) and (r + dr, c + dc) in s]

    ends = [p for p in pts if len(nbrs(p)) <= 1]
    start = ends[0] if ends else pts[0]
    out, seen, cur = [start], {start}, start
    while True:
        nxt = [q for q in nbrs(cur) if q not in seen]
        if not nxt:
            break
        nxt.sort(key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))   # 4-conn first
        cur = nxt[0]
        out.append(cur)
        seen.add(cur)
    return np.array(out, dtype=np.int64)


def skeleton_paths(mask):
    """
    Split the mask's skeleton into simple (unbranched) ordered paths.

    Junction pixels are dropped first so each remaining component is a single strand;
    otherwise the walk would wander down a side branch and produce a self-crossing
    "centreline" that no longer represents one canal.
    """
    skel = skeletonize(mask)
    if not skel.any():
        return []
    k = np.ones((3, 3), np.uint8)
    counts = cv2.filter2D(skel.astype(np.uint8), -1, k, borderType=cv2.BORDER_CONSTANT)
    counts = counts - skel.astype(np.uint8)          # neighbours, excluding self
    simple = skel & (counts <= 2)
    labeled = cc_label(simple, connectivity=2)
    paths = []
    for region in regionprops(labeled):
        if region.area < MIN_PATH_PX:
            continue
        paths.append(order_path(region.coords))
    return paths


def cut_into_reaches(path_rc, width_px, ds, px_m, reach_m):
    """
    Chop one ordered centreline into reach_m chunks.

    Coordinates arrive at detection resolution; they are scaled back to full-resolution
    pixel indices here so the feature windows are read at native GSD, the way the
    models were trained.
    """
    step_m = px_m * ds
    out, cur, acc, chain = [], [], 0.0, 0.0
    prev = None
    widths = []
    for (r, c) in path_rc:
        if prev is not None:
            acc += float(np.hypot(r - prev[0], c - prev[1])) * step_m
        cur.append((int(r * ds), int(c * ds)))
        widths.append(float(width_px[r, c]) * step_m)
        prev = (r, c)
        if acc >= reach_m:
            if len(cur) >= 2:
                out.append(dict(rc=np.array(cur), length_m=acc,
                                chainage_start_m=chain, chainage_end_m=chain + acc,
                                width_m=float(np.median(widths))))
                chain += acc
            cur, acc, widths = [cur[-1]], 0.0, [widths[-1]]
    if len(cur) >= 2 and acc > reach_m * 0.4:        # keep a substantial tail
        out.append(dict(rc=np.array(cur), length_m=acc,
                        chainage_start_m=chain, chainage_end_m=chain + acc,
                        width_m=float(np.median(widths))))
    return out


def reaches_from_alignment(shp_path, src, reach_m):
    """Reaches taken from a surveyed centreline, bypassing the detector."""
    import shapefile as pyshp
    prj = os.path.splitext(shp_path)[0] + '.prj'
    shp_crs = None
    if os.path.exists(prj):
        try:
            with open(prj, encoding='utf-8', errors='replace') as f:
                shp_crs = CRS.from_wkt(f.read().strip())
        except Exception:
            shp_crs = None

    r = pyshp.Reader(shp_path)
    fields = [f[0] for f in r.fields[1:]]
    out = []
    for sr in r.iterShapeRecords():
        pts = np.array(sr.shape.points, dtype=float)
        if len(pts) < 2:
            continue
        if shp_crs is None:
            shp_crs = (CRS.from_epsg(4326)
                       if np.abs(pts[:, 0]).max() <= 180 and np.abs(pts[:, 1]).max() <= 90
                       else src.crs)
        if shp_crs != src.crs:
            xs, ys = warp_transform(shp_crs, src.crs, pts[:, 0].tolist(), pts[:, 1].tolist())
            pts = np.column_stack([xs, ys])
        rec = dict(zip(fields, sr.record))
        width = DEFAULT_WIDTH_M
        for k in rec:
            if k.lower() == 'width':
                try:
                    width = float(rec[k]) or DEFAULT_WIDTH_M
                except (TypeError, ValueError):
                    pass
        rr, cc = rasterio.transform.rowcol(src.transform, pts[:, 0].tolist(), pts[:, 1].tolist())
        rc = np.column_stack([np.array(rr), np.array(cc)])
        # split the polyline on cumulative ground distance
        px_m = abs(src.transform.a)
        chain = 0.0
        cur, acc = [], 0.0
        prev = None
        for (rw, cl) in rc:
            if prev is not None:
                acc += float(np.hypot(rw - prev[0], cl - prev[1])) * px_m
            cur.append((int(rw), int(cl)))
            prev = (rw, cl)
            if acc >= reach_m:
                if len(cur) >= 2:
                    out.append(dict(rc=np.array(cur), length_m=acc, width_m=width,
                                    chainage_start_m=chain, chainage_end_m=chain + acc))
                    chain += acc
                cur, acc = [cur[-1]], 0.0
        if len(cur) >= 2 and acc > reach_m * 0.4:
            out.append(dict(rc=np.array(cur), length_m=acc, width_m=width,
                            chainage_start_m=chain, chainage_end_m=chain + acc))
    r.close()
    return out


# ── per-reach measurement ────────────────────────────────────────────────────

def measure_reach(src, reach, px_m):
    """
    Corridor masks and features for one reach.

    Window construction mirrors extract_features.py:88-113 so the vectors this
    produces are drawn from the same geometry the models were fitted on.
    """
    rc = reach['rc']
    H, W = src.height, src.width
    width = min(max(reach['width_m'], WIDTH_MIN_M), WIDTH_MAX_M)
    hw = max(2, int((0.5 + width / 2) / px_m))
    h1 = max(1, int(1.0 / px_m))
    h2 = max(1, int(2.0 / px_m))

    rr, cc = rc[:, 0], rc[:, 1]
    ins = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
    rr, cc = rr[ins], cc[ins]
    if len(rr) < 2:
        return None
    r0, r1 = max(0, rr.min() - hw), min(H, rr.max() + hw)
    a0, a1 = max(0, cc.min() - hw), min(W, cc.max() + hw)
    if r1 - r0 < 4 or a1 - a0 < 4:
        return None

    d = src.read(window=Window(a0, r0, a1 - a0, r1 - r0))
    if d.shape[0] < 3:
        return None
    rgb = np.transpose(d[:3], (1, 2, 0))
    valid = (d[3] == 255) if d.shape[0] >= 4 else (rgb.sum(axis=2) > 0)
    if valid.mean() < MIN_VALID_FRAC:
        return None
    if rgb.dtype != np.uint8:
        hi = float(np.nanmax(rgb)) if np.isfinite(rgb).any() else 0.0
        rgb = np.clip(rgb.astype(np.float32) * (255.0 / hi if hi > 255 else 1.0),
                      0, 255).astype(np.uint8)

    loc = np.column_stack([cc - a0, rr - r0]).astype(np.int32)
    mk = np.zeros(rgb.shape[:2], np.uint8)
    mc1 = np.zeros_like(mk)
    mc2 = np.zeros_like(mk)
    cv2.polylines(mk, [loc], False, 255, 2 * hw)
    cv2.polylines(mc1, [loc], False, 255, 2 * h1)
    cv2.polylines(mc2, [loc], False, 255, 2 * h2)
    mk = ((mk > 0) & valid).astype(np.uint8)

    fv = feats(rgb, mk, mc1, mc2)
    if fv is None:
        return None
    return fv, rocky_fraction(rgb, mk), rr, cc


# ── model loading ────────────────────────────────────────────────────────────

def load_bundle(path, kind):
    if not os.path.isfile(path):
        return None, f'{kind} model not found at {path}'
    try:
        b = joblib.load(path)
    except Exception as e:
        return None, f'{kind} model at {path} could not be loaded ({e})'
    if not isinstance(b, dict) or 'model' not in b:
        return None, f'{kind} model at {path} is not a training.py bundle'
    got = list(b.get('features') or [])
    if got and got != FEATURE_NAMES:
        return None, (f'{kind} model expects a different feature vector than this script '
                      f'builds ({len(got)} vs {len(FEATURE_NAMES)} columns). production.py '
                      f'vendors its own copy of the extractor - re-sync it with '
                      f'training.py before predicting')
    return b, None


def predict_with(bundle, X):
    """Labels plus predicted-class probability where available."""
    model = bundle['model']
    pred = np.asarray(model.predict(X), dtype=object)
    conf = np.full(len(pred), np.nan)
    if hasattr(model, 'predict_proba'):
        try:
            proba = model.predict_proba(X)
            order = list(model.classes_)
            conf = np.array([proba[i, order.index(p)] for i, p in enumerate(pred)])
        except Exception:
            pass
    return pred, conf


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('image', help='orthomosaic .tif to predict over')
    ap.add_argument('--model-dir', default=None,
                    help=f'where the .pkl models live (default ./{MODEL_DIR_NAME})')
    ap.add_argument('--output-dir', default=None,
                    help=f'where to write the GeoJSON (default ./{OUTPUT_DIR_NAME})')
    ap.add_argument('--alignment', default=None,
                    help='surveyed centreline .shp to use instead of detecting the canal '
                         '(recommended when one exists)')
    ap.add_argument('--reach-m', type=float, default=REACH_M,
                    help=f'reach length in metres (default {REACH_M:g})')
    ap.add_argument('--workers', type=int, default=DEFAULT_WORKERS,
                    help=f'threads for per-reach reads (default {DEFAULT_WORKERS}; 1 = serial)')
    ap.add_argument('--gdal-cache', type=int, default=DEFAULT_GDAL_CACHE_MB)
    args = ap.parse_args()
    args.workers = max(1, args.workers)

    t_run = time.time()
    img = os.path.abspath(args.image)
    if not os.path.isfile(img):
        sys.exit(f'not a file: {img}')
    model_dir = os.path.abspath(args.model_dir) if args.model_dir else default_dir(MODEL_DIR_NAME)
    out_dir = os.path.abspath(args.output_dir) if args.output_dir else default_dir(OUTPUT_DIR_NAME)

    blk, blk_err = load_bundle(os.path.join(model_dir, 'vegetation_blockage_model.pkl'),
                               'blockage')
    dmg, dmg_err = load_bundle(os.path.join(model_dir, 'structural_damage_model.pkl'),
                               'damage')
    for e in (blk_err, dmg_err):
        if e:
            print(f'WARNING: {e}', flush=True)
    if blk is None and dmg is None:
        sys.exit(f'no usable model in {model_dir} - run training.py first')
    print(f'models from {model_dir}', flush=True)
    print(f'to_4class from {UTILS_SOURCE or "built-in fallback"}', flush=True)

    with rasterio.Env(GDAL_CACHEMAX=args.gdal_cache, GDAL_NUM_THREADS='ALL_CPUS',
                      VSI_CACHE=True):
        t0 = time.time()
        with rasterio.open(img) as src:
            px_m = abs(src.transform.a)
            print(f'\n== {os.path.basename(img)} ==', flush=True)
            print(f'  {src.width}x{src.height} px, {src.count} bands, '
                  f'CRS {src.crs.to_string() if src.crs else "none"}, {px_m:.4f} m/px '
                  f'(open {hms(time.time() - t0)})', flush=True)

            if args.alignment:
                t0 = time.time()
                reaches = reaches_from_alignment(args.alignment, src, args.reach_m)
                print(f'  {len(reaches)} reaches from {os.path.basename(args.alignment)} '
                      f'[{hms(time.time() - t0)}]', flush=True)
            else:
                t0 = time.time()
                ds = max(1, max(src.width, src.height) // DETECT_MAX_PX)
                oh, ow = src.height // ds, src.width // ds
                d = src.read(out_shape=(src.count, oh, ow))
                rgb = np.transpose(d[:3], (1, 2, 0))
                if rgb.dtype != np.uint8:
                    hi = float(np.nanmax(rgb)) if np.isfinite(rgb).any() else 0.0
                    rgb = np.clip(rgb.astype(np.float32) * (255.0 / hi if hi > 255 else 1.0),
                                  0, 255).astype(np.uint8)
                valid = (d[3] == 255) if d.shape[0] >= 4 else (rgb.sum(axis=2) > 0)
                del d
                mask = detect_canal(rgb, valid, px_m * ds)
                print(f'  detected canal on 1:{ds} overview ({ow}x{oh}): '
                      f'{int(mask.sum())} px [{hms(time.time() - t0)}]', flush=True)
                if not mask.any():
                    sys.exit('no canal-like features detected - supply --alignment')
                t0 = time.time()
                width_px = cv2.distanceTransform(mask.astype(np.uint8) * 255,
                                                 cv2.DIST_L2, 5) * 2
                paths = skeleton_paths(mask)
                reaches = []
                for p in paths:
                    reaches.extend(cut_into_reaches(p, width_px, ds, px_m, args.reach_m))
                print(f'  {len(paths)} centrelines -> {len(reaches)} reaches '
                      f'[{hms(time.time() - t0)}]', flush=True)

            if not reaches:
                sys.exit('no reaches produced - try --reach-m smaller, or --alignment')

            # ---- measure every reach --------------------------------------
            t0 = time.time()
            tlocal = threading.local()
            handles, hlock = [], threading.Lock()

            def get_src():
                s = getattr(tlocal, 'src', None)
                if s is None:
                    s = rasterio.open(img)
                    tlocal.src = s
                    with hlock:
                        handles.append(s)
                return s

            def work(rch):
                try:
                    return rch, measure_reach(get_src(), rch, px_m)
                except Exception:
                    return rch, None

            total = len(reaches)
            print(f'  measuring {total} reaches with {args.workers} thread(s) ...',
                  flush=True)
            prog = dict(done=0, kept=0, t0=time.time(), last=time.time())

            def tick(ok):
                """
                Heartbeat. Called only from the main thread -- ex.map yields in the
                consumer, so no lock is needed and reach order is preserved.
                """
                prog['done'] += 1
                prog['kept'] += bool(ok)
                now = time.time()
                if now - prog['last'] >= PROGRESS_EVERY_S:
                    rate = prog['done'] / max(1e-9, now - prog['t0'])
                    print(f"    {prog['done']}/{total} measured, {prog['kept']} usable, "
                          f"{hms(now - prog['t0'])} elapsed, "
                          f"~{hms((total - prog['done']) / rate)} left "
                          f'({rate:.1f} reaches/s)', flush=True)
                    prog['last'] = now

            measured = []
            try:
                if args.workers == 1:
                    for rch in reaches:
                        m = None
                        try:
                            m = measure_reach(src, rch, px_m)
                        except Exception:
                            pass
                        tick(m is not None)
                        if m:
                            measured.append((rch, m))
                else:
                    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
                        for rch, m in ex.map(work, reaches):
                            tick(m is not None)
                            if m:
                                measured.append((rch, m))
            finally:
                for hh in handles:
                    try:
                        hh.close()
                    except Exception:
                        pass
            print(f'  measured {len(measured)}/{len(reaches)} reaches '
                  f'[{hms(time.time() - t0)}]', flush=True)
            if not measured:
                sys.exit('no reach could be measured - the corridor may fall outside '
                         'the valid data area')

            # ---- predict ---------------------------------------------------
            X = np.nan_to_num(np.array([m[0] for _, m in measured], dtype=np.float64),
                              nan=0.0, posinf=0.0, neginf=0.0)
            blk_pred = blk_conf = dmg_pred = dmg_conf = None
            if blk is not None:
                blk_pred, blk_conf = predict_with(blk, X)
            if dmg is not None:
                dmg_pred, dmg_conf = predict_with(dmg, X)

            # ---- geometry to WGS84 (RFC 7946) ------------------------------
            features = []
            for i, (rch, (fv, rocky, rr, cc)) in enumerate(measured):
                xs, ys = rasterio.transform.xy(src.transform, rr.tolist(), cc.tolist())
                if src.crs and src.crs != CRS.from_epsg(4326):
                    lon, lat = warp_transform(src.crs, CRS.from_epsg(4326),
                                              list(xs), list(ys))
                else:
                    lon, lat = list(xs), list(ys)
                veg_pct = int(round(fv[0] * 100))
                props = collections.OrderedDict()
                props['reach_id'] = i + 1
                props['source_image'] = os.path.basename(img)
                props['chainage_start_m'] = round(float(rch['chainage_start_m']), 1)
                props['chainage_end_m'] = round(float(rch['chainage_end_m']), 1)
                props['length_m'] = round(float(rch['length_m']), 1)
                props['width_m'] = round(float(rch['width_m']), 2)
                if blk_pred is not None:
                    props['blockage'] = str(blk_pred[i])
                    props['blockage_4class'] = to_4class(str(blk_pred[i]), veg_pct)
                    props['blockage_conf'] = (None if np.isnan(blk_conf[i])
                                              else round(float(blk_conf[i]), 3))
                if dmg_pred is not None:
                    props['damage'] = str(dmg_pred[i])
                    props['damage_conf'] = (None if np.isnan(dmg_conf[i])
                                            else round(float(dmg_conf[i]), 3))
                props['veg_frac'] = round(float(fv[0]), 4)
                props['water_frac'] = round(float(fv[1]), 4)
                props['rocky_frac'] = round(float(rocky), 4)
                features.append({
                    'type': 'Feature',
                    'geometry': {'type': 'LineString',
                                 'coordinates': [[round(a, 8), round(b, 8)]
                                                 for a, b in zip(lon, lat)]},
                    'properties': props,
                })

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(img))[0]
    out_path = os.path.join(out_dir, f'{stem}_predictions.geojson')
    fc = {
        'type': 'FeatureCollection',
        'name': f'{stem}_predictions',
        'metadata': {
            'source_image': os.path.basename(img),
            'generated': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'model_dir': model_dir,
            'reach_m': args.reach_m,
            'geometry_source': ('alignment:' + os.path.basename(args.alignment))
                               if args.alignment else 'detected-from-imagery',
            'blockage_model': (blk or {}).get('cv'),
            'damage_model': (dmg or {}).get('cv'),
            'label_source': (blk or dmg or {}).get('label_source'),
        },
        'features': features,
    }
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(fc, f, indent=1)

    print(f'\nsaved {out_path}  ({len(features)} reaches)', flush=True)
    if blk_pred is not None:
        print('  blockage :', dict(collections.Counter(map(str, blk_pred))), flush=True)
        print('  4-class  :', dict(collections.Counter(
            f['properties']['blockage_4class'] for f in features)), flush=True)
    if dmg_pred is not None:
        print('  damage   :', dict(collections.Counter(map(str, dmg_pred))), flush=True)
    if not args.alignment:
        print('\nreaches were derived from the imagery, not a surveyed alignment - '
              'chainage is per detected centreline and will not match tlbc_segments.shp',
              flush=True)
    print(f'== total {hms(time.time() - t_run)} ==', flush=True)


if __name__ == '__main__':
    main()
