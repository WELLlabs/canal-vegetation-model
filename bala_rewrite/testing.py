#!/usr/bin/env python3
"""
Evaluate the trained vegetation-blockage and structural-damage models on held-out data.

    python testing.py <test_dir> [options]

<test_dir> has the same shape as training.py's input directory:
    *.tif / *.TIF   drone orthomosaics
    *.shp           canal segments carrying the ground-truth label fields

Reads models from ./model (override with --model-dir).
Writes into ./metrics (beside this script, created if absent; override --metrics-dir):
    metrics.json                      every score, machine-readable
    classification_report.txt         the same thing as text
    confusion_matrix_blockage.png     counts + row-normalised
    confusion_matrix_damage.png
    predictions.csv                   per-segment truth, prediction, probability

FEATURE PARITY
--------------
Features are not reimplemented here. testing.py imports training.py and calls its
load_segments/sample_against_raster/feats, so the 18 features are extracted by exactly
the same code that produced the models. Each .pkl also records the FEATURE_NAMES it was
trained on; that list is checked against training.py's current one and evaluation
aborts on a mismatch rather than scoring a silently misaligned vector.

LEAKAGE
-------
model/training_samples.csv records every segment the models were fitted on, keyed by
(source shapefile, canal, chainage). Any test segment matching one of those is counted
and reported -- scores over overlapping data measure memorisation, not generalisation.
Use --exclude-train-overlap to drop them and score only genuinely unseen segments.

WHY NOT ACCURACY ALONE
----------------------
The damage labels are heavily imbalanced (18 positives in 557 NRBC segments, 25 in 322
TLBC ones), so a model predicting 'ok' every time scores ~96% accuracy while being
useless. Balanced accuracy, MCC, and the per-class recall for 'damage' are the numbers
that matter there. Blockage is ordinal (clear < partial < blocked), so it also gets
within-1 accuracy and quadratic-weighted kappa alongside plain accuracy.
"""

import os
import sys
import csv
import json
import glob
import time
import argparse
import collections
import importlib.util

import numpy as np
import rasterio
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             classification_report, matthews_corrcoef, cohen_kappa_score,
                             precision_recall_fscore_support, roc_auc_score,
                             average_precision_score)

METRICS_DIR_NAME = 'metrics'
MODEL_DIR_NAME = 'model'


def _load_training_module():
    """
    Import training.py by path, so feature extraction is shared rather than copied.

    Same lookup rule as training.py uses for ./utils.py: own directory, then cwd.
    """
    for d in (os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
        cand = os.path.join(d, 'training.py')
        if not os.path.isfile(cand):
            continue
        spec = importlib.util.spec_from_file_location('_training', cand)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, cand
    sys.exit('training.py not found beside testing.py or in the current directory - '
             'testing.py reuses its feature extraction so the two cannot drift apart')


T, TRAINING_PATH = _load_training_module()


def default_dir(name):
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


# ── evaluation ───────────────────────────────────────────────────────────────

def plot_confusion(cm, labels, title, subtitle, path):
    """Counts and row-normalised recall, side by side."""
    with np.errstate(invalid='ignore', divide='ignore'):
        norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    norm = np.nan_to_num(norm)

    fig, axes = plt.subplots(1, 2, figsize=(4.2 + 1.5 * len(labels), 3.2 + 0.9 * len(labels)))
    for ax, mat, fmt, name, cmap in ((axes[0], cm, 'd', 'Counts', 'Blues'),
                                     (axes[1], norm, '.2f', 'Row-normalised (recall)', 'Greens')):
        im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=mat.max() if mat.max() else 1)
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha='right')
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel('predicted')
        ax.set_ylabel('actual')
        ax.set_title(name, fontsize=10)
        thresh = (mat.max() if mat.max() else 1) * 0.6
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, format(mat[i, j], fmt), ha='center', va='center',
                        fontsize=9, color='white' if mat[i, j] > thresh else 'black')
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f'{title}\n{subtitle}', fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)


def evaluate(name, model, classes, X, y_true, ordinal, report_lines):
    """Score one model. Returns (metrics dict, y_pred, confidence array)."""
    y_pred = np.asarray(model.predict(X), dtype=object)
    y_true = np.asarray(y_true, dtype=object)

    present = [c for c in classes if c in set(y_true) | set(y_pred)]
    cm = confusion_matrix(y_true, y_pred, labels=present)
    acc = accuracy_score(y_true, y_pred)
    bal = balanced_accuracy_score(y_true, y_pred)
    pr, rc, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=present, zero_division=0)

    m = {
        'n_samples': int(len(y_true)),
        'accuracy': round(float(acc), 4),
        'balanced_accuracy': round(float(bal), 4),
        'matthews_corrcoef': round(float(matthews_corrcoef(y_true, y_pred)), 4),
        'labels': present,
        'confusion_matrix': cm.tolist(),
        'support': {c: int(s) for c, s in zip(present, sup)},
        'per_class': {c: dict(precision=round(float(p), 4), recall=round(float(r), 4),
                              f1=round(float(f), 4), support=int(s))
                      for c, p, r, f, s in zip(present, pr, rc, f1, sup)},
        'macro_f1': round(float(f1.mean()), 4) if len(f1) else 0.0,
    }

    # Confidence of the predicted class, when the estimator exposes probabilities.
    conf = np.full(len(y_pred), np.nan)
    proba = None
    if hasattr(model, 'predict_proba'):
        try:
            proba = model.predict_proba(X)
            order = list(model.classes_)
            conf = np.array([proba[i, order.index(p)] for i, p in enumerate(y_pred)])
        except Exception:
            proba = None

    if ordinal:
        # clear < partial < blocked: being one step out is far better than two.
        rank = T.RANK
        m['within_1_accuracy'] = round(float(np.mean(
            [abs(rank[p] - rank[t]) <= 1 for p, t in zip(y_pred, y_true)])), 4)
        m['clear_vs_rest_accuracy'] = round(float(np.mean(
            [(p == 'clear') == (t == 'clear') for p, t in zip(y_pred, y_true)])), 4)
        try:
            m['quadratic_kappa'] = round(float(cohen_kappa_score(
                [rank[t] for t in y_true], [rank[p] for p in y_pred],
                weights='quadratic')), 4)
        except Exception:
            pass
    elif proba is not None and len(present) == 2 and 'damage' in present:
        # Imbalanced binary: threshold-free scores say more than accuracy.
        try:
            pos = list(model.classes_).index('damage')
            score = proba[:, pos]
            binary = (y_true == 'damage').astype(int)
            if 0 < binary.sum() < len(binary):
                m['roc_auc'] = round(float(roc_auc_score(binary, score)), 4)
                m['average_precision'] = round(float(average_precision_score(binary, score)), 4)
        except Exception:
            pass

    report_lines.append(f'\n{"=" * 72}\n{name}\n{"=" * 72}')
    report_lines.append(f'samples {m["n_samples"]}   accuracy {acc:.3f}   '
                        f'balanced {bal:.3f}   MCC {m["matthews_corrcoef"]:.3f}')
    if ordinal:
        report_lines.append(f'within-1 {m["within_1_accuracy"]:.3f}   '
                            f'clear-vs-rest {m["clear_vs_rest_accuracy"]:.3f}   '
                            f'quadratic kappa {m.get("quadratic_kappa", float("nan")):.3f}')
    if 'roc_auc' in m:
        report_lines.append(f'ROC-AUC {m["roc_auc"]:.3f}   '
                            f'average precision {m["average_precision"]:.3f}')
    report_lines.append('')
    report_lines.append(classification_report(y_true, y_pred, labels=present, zero_division=0))
    report_lines.append('confusion matrix (rows = actual, cols = predicted)')
    header = '            ' + ''.join(f'{c:>12}' for c in present)
    report_lines.append(header)
    for c, row in zip(present, cm):
        report_lines.append(f'{c:>12}' + ''.join(f'{v:>12}' for v in row))
    return m, y_pred, conf


def load_bundle(path, kind):
    """Load a .pkl written by training.py and check its feature contract."""
    if not os.path.isfile(path):
        return None, f'{kind} model not found at {path}'
    try:
        b = joblib.load(path)
    except Exception as e:
        return None, f'{kind} model at {path} could not be loaded ({e})'
    if not isinstance(b, dict) or 'model' not in b:
        return None, f'{kind} model at {path} is not a training.py bundle'
    feats = b.get('features')
    if feats and list(feats) != list(T.FEATURE_NAMES):
        return None, (f'{kind} model was trained on a different feature set than '
                      f'{TRAINING_PATH} now produces ({len(feats)} vs '
                      f'{len(T.FEATURE_NAMES)} columns) - retrain before evaluating')
    return b, None


def load_training_keys(model_dir):
    """(source_shp, canal, chainage) of every segment used to fit the models."""
    path = os.path.join(model_dir, 'training_samples.csv')
    keys = set()
    if not os.path.isfile(path):
        return keys, path, False
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            keys.add((str(r.get('source_shp', '')).strip(),
                      str(r.get('canal', '')).strip(),
                      str(r.get('chainage', '')).strip()))
    return keys, path, True


def seg_key(s):
    rec = s['rec']
    get = lambda k: next((str(rec[x]).strip() for x in rec if x.lower() == k), '')
    return (s['source'], get('canal'), get('chainage'))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('test_dir', help='directory holding the test .tif and .shp files')
    ap.add_argument('--model-dir', default=None,
                    help=f'where the .pkl models live (default ./{MODEL_DIR_NAME})')
    ap.add_argument('--metrics-dir', default=None,
                    help=f'where to write the reports (default ./{METRICS_DIR_NAME})')
    ap.add_argument('--workers', type=int, default=T.DEFAULT_WORKERS,
                    help=f'sampling threads (default {T.DEFAULT_WORKERS}; 1 = sequential)')
    ap.add_argument('--gdal-cache', type=int, default=T.DEFAULT_GDAL_CACHE_MB,
                    help=f'GDAL block cache in MB (default {T.DEFAULT_GDAL_CACHE_MB})')
    ap.add_argument('--exclude-train-overlap', action='store_true',
                    help='drop test segments that were also used for training')
    args = ap.parse_args()
    args.workers = max(1, args.workers)

    t_run = time.time()
    d = os.path.abspath(args.test_dir)
    if not os.path.isdir(d):
        sys.exit(f'not a directory: {d}')
    model_dir = os.path.abspath(args.model_dir) if args.model_dir else default_dir(MODEL_DIR_NAME)
    out_dir = os.path.abspath(args.metrics_dir) if args.metrics_dir else default_dir(METRICS_DIR_NAME)

    print(f'== scanning {d} ==', flush=True)
    images = sorted(set(glob.glob(os.path.join(d, '**', '*.tif'), recursive=True)
                        + glob.glob(os.path.join(d, '**', '*.TIF'), recursive=True)))
    shapes = sorted(glob.glob(os.path.join(d, '**', '*.shp'), recursive=True))
    if not images:
        sys.exit(f'no .tif files found under {d}')
    if not shapes:
        sys.exit(f'no .shp files found under {d} (ground truth comes from the attribute table)')
    print(f'{len(images)} orthomosaic(s), {len(shapes)} shapefile(s)', flush=True)
    print(f'features from {TRAINING_PATH}', flush=True)

    blk_bundle, blk_err = load_bundle(
        os.path.join(model_dir, 'vegetation_blockage_model.pkl'), 'blockage')
    dmg_bundle, dmg_err = load_bundle(
        os.path.join(model_dir, 'structural_damage_model.pkl'), 'damage')
    for e in (blk_err, dmg_err):
        if e:
            print(f'  WARNING: {e}', flush=True)
    if blk_bundle is None and dmg_bundle is None:
        sys.exit(f'no usable model in {model_dir} - run training.py first')

    print('\n== reading shapefiles ==', flush=True)
    segs = []
    for sp in shapes:
        try:
            got, fields, blk_f, dmg_f, crs, how = T.load_segments(sp)
        except Exception as e:
            print(f'  {os.path.basename(sp)}: unreadable ({e})', flush=True)
            continue
        crs_txt = crs.to_string() if crs is not None else 'assume raster CRS'
        print(f'  {os.path.basename(sp)}: {len(got)} shapes | CRS {crs_txt} ({how}) | '
              f'blockage<-{blk_f or "none"} damage<-{dmg_f or "none"}', flush=True)
        segs.extend(got)
    if not segs:
        sys.exit('no usable shapes found in the supplied shapefiles')

    print(f'\n== sampling {len(segs)} shapes against {len(images)} orthomosaic(s) '
          f'({args.workers} thread(s)) ==', flush=True)
    t_sample = time.time()
    with rasterio.Env(GDAL_CACHEMAX=args.gdal_cache, GDAL_NUM_THREADS='ALL_CPUS',
                      VSI_CACHE=True):
        for ti, op in enumerate(images, 1):
            pending = [s for s in segs if s['feat'] is None]
            if not pending:
                print(f'[{ti}/{len(images)}] every shape already sampled', flush=True)
                break
            print(f'[{ti}/{len(images)}] opening {os.path.basename(op)} '
                  f'({len(pending)} shapes still unsampled) ...', flush=True)
            t0 = time.time()
            try:
                n, errs = T.sample_against_raster(op, pending, args.workers)
            except rasterio.RasterioIOError as e:
                print(f'    FAILED to open after {T.hms(time.time() - t0)}: {e}', flush=True)
                continue
            print(f'    done: sampled {n}/{len(pending)}'
                  + (f', {errs} read error(s)' if errs else '')
                  + f' in {T.hms(time.time() - t0)}', flush=True)
    print(f'== sampling finished in {T.hms(time.time() - t_sample)} ==', flush=True)

    rows = [s for s in segs if s['feat'] is not None]
    if not rows:
        sys.exit('no segment overlapped any orthomosaic - check that the shapefile CRS '
                 'and the raster CRS describe the same area')
    print(f'\nsampled {len(rows)}/{len(segs)} segments', flush=True)

    # Leakage check -----------------------------------------------------------
    train_keys, tk_path, have_keys = load_training_keys(model_dir)
    overlap = [s for s in rows if seg_key(s) in train_keys] if have_keys else []
    if not have_keys:
        print(f'  note: {tk_path} missing - cannot check for train/test overlap', flush=True)
    elif overlap:
        pct = 100.0 * len(overlap) / len(rows)
        print(f'  LEAKAGE: {len(overlap)}/{len(rows)} ({pct:.1f}%) test segments were also '
              f'used for training.', flush=True)
        if args.exclude_train_overlap:
            rows = [s for s in rows if seg_key(s) not in train_keys]
            print(f'  --exclude-train-overlap: scoring the remaining {len(rows)} segments',
                  flush=True)
            if not rows:
                sys.exit('every test segment was in the training set - nothing left to score')
        else:
            print('  scores below therefore measure memorisation as much as '
                  'generalisation; re-run with --exclude-train-overlap for a clean number.',
                  flush=True)
    else:
        print('  no overlap with the training set', flush=True)

    X = np.nan_to_num(np.array([r['feat'] for r in rows], dtype=np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)

    os.makedirs(out_dir, exist_ok=True)
    print(f'\n== evaluating, writing to {out_dir} ==', flush=True)

    report_lines = [f'test data   : {d}',
                    f'models      : {model_dir}',
                    f'features    : {TRAINING_PATH}',
                    f'sampled     : {len(rows)} segments'
                    + (f' ({len(overlap)} also in training)' if overlap else '')]
    results = {}
    preds = {}

    for kind, bundle, classes, field, ordinal, title in (
            ('blockage', blk_bundle, T.BLOCKAGE_CLASSES, 'blockage', True,
             'Vegetation blockage'),
            ('damage', dmg_bundle, T.DAMAGE_CLASSES, 'damage', False,
             'Structural damage')):
        if bundle is None:
            continue
        idx = [i for i, r in enumerate(rows) if r[field] in classes]
        if not idx:
            print(f'  {kind}: no ground-truth labels in the test shapefiles - skipped',
                  flush=True)
            report_lines.append(f'\n{title}: no ground-truth labels available, skipped')
            continue
        y_true = [rows[i][field] for i in idx]
        if len(set(y_true)) < 2:
            print(f"  {kind}: every test label is '{y_true[0]}' - metrics would be "
                  f'degenerate, scoring anyway', flush=True)
        m, y_pred, conf = evaluate(title, bundle['model'], classes, X[idx], y_true,
                                   ordinal, report_lines)
        m['trained_cv'] = bundle.get('cv')
        m['label_source'] = bundle.get('label_source')
        results[kind] = m
        for j, i in enumerate(idx):
            preds.setdefault(i, {})[kind] = (y_true[j], y_pred[j], conf[j])

        png = os.path.join(out_dir, f'confusion_matrix_{kind}.png')
        cv_note = ''
        if isinstance(bundle.get('cv'), dict):
            cv_note = (f" | train CV {bundle['cv'].get('cv_exact')}% "
                       f"({bundle['cv'].get('best')})")
        plot_confusion(np.array(m['confusion_matrix']), m['labels'], title,
                       f'n={m["n_samples"]}  accuracy={m["accuracy"]:.3f}{cv_note}', png)
        print(f'  {kind}: accuracy {m["accuracy"]:.3f}  balanced {m["balanced_accuracy"]:.3f}'
              f'  MCC {m["matthews_corrcoef"]:.3f}  -> {os.path.basename(png)}', flush=True)

    if not results:
        sys.exit('no model could be scored - the test shapefiles carry no usable labels')

    pred_path = os.path.join(out_dir, 'predictions.csv')
    with open(pred_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['source_shp', 'image', 'canal', 'chainage', 'in_training',
                    'blockage_true', 'blockage_pred', 'blockage_conf',
                    'damage_true', 'damage_pred', 'damage_conf'])
        for i, r in enumerate(rows):
            rec = r['rec']
            get = lambda k: next((rec[x] for x in rec if x.lower() == k), '')
            b = preds.get(i, {}).get('blockage', ('', '', float('nan')))
            g = preds.get(i, {}).get('damage', ('', '', float('nan')))
            fmt = lambda v: '' if isinstance(v, float) and np.isnan(v) else (
                f'{v:.3f}' if isinstance(v, float) else v)
            w.writerow([r['source'], r.get('image', ''), get('canal'), get('chainage'),
                        'yes' if have_keys and seg_key(r) in train_keys else 'no',
                        b[0], b[1], fmt(b[2]), g[0], g[1], fmt(g[2])])
    print(f'saved {pred_path}', flush=True)

    txt_path = os.path.join(out_dir, 'classification_report.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines) + '\n')
    print(f'saved {txt_path}', flush=True)

    json_path = os.path.join(out_dir, 'metrics.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({'test_dir': d, 'model_dir': model_dir, 'training_py': TRAINING_PATH,
                   'n_shapes': len(segs), 'n_sampled': len(rows),
                   'n_train_overlap': len(overlap),
                   'excluded_train_overlap': bool(args.exclude_train_overlap),
                   'results': results}, f, indent=2)
    print(f'saved {json_path}', flush=True)
    print(f'\n== total run time {T.hms(time.time() - t_run)} ==', flush=True)


if __name__ == '__main__':
    main()
