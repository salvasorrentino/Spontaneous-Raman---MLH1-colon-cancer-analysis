"""No-input random baselines for held-out Raman virtual staining maps (non-overlapping spatial disks and random Dirichlet class priors).
Run from the project root (the directory containing Scripts/ and results_virtual_staining/).
Training-fold IHC labels determine empirical size priors and class-frequency priors.
The Dirichlet baseline draws its class priors independently of all IHC class counts. The cell-like variant filters out singleton-sized disks and never replaces failed placements
with smaller disks; its sampled composition is a soft target. The held-out
U-Net map is used solely as a reference for reporting and aggregation checks.
"""
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.ndimage import label as connected_components, binary_erosion
from Scripts.virtual_staining_additional_metrics import (
    tolerant_f1, block_phenotype_agreement, block_composition_agreement,
)

ROOT = Path('./results_virtual_staining')
OUTPUT_DIR = ROOT / 'random_baselines_dirichlet_celllike'
SEED = 42
N_REPEATS = 50
RADIUS = 5
BLOCK_SIZE = 12
# Match the original Figure 5 aggregation. Verify the U-Net reference below.
# 'equal_fov' averages FOV metric values within each patient.
# 'pixel_weighted' weights by FOV pixel counts (not exact pooled nonlinear F1).
FOV_AGGREGATION = 'equal_fov'
CLASSES = (0, 1, 2)  # background, MLH1-loss, MLH1-retained
METRICS = ['tolerant_f1', 'block_phenotype_agreement', 'block_composition_agreement']
# Run only the new method by default; uncomment the next line for all methods.
METHODS = ['random_spatial_dirichlet_celllike']
# METHODS = ['class_frequency_random', 'random_spatial_nonoverlap', 'uniform_random',
#            'random_spatial_dirichlet', 'random_spatial_dirichlet_celllike']
DIRICHLET_ALPHA =  np.array([2, 1.0, 1.0])  # symmetric; 1 = uniform over the probability simplex
MIN_CELL_RADIUS = 1  # Minimum cell radius in pixels; smaller radii are excluded.
MAX_CENTER_TRIES = 128
MAX_FAILED_DISKS = 100
METHOD_SEEDS = {'class_frequency_random': 0, 'random_spatial_nonoverlap': 1, 'uniform_random': 2, 'random_spatial_dirichlet': 3,
                'random_spatial_dirichlet_celllike': 3}  # paired initial Dirichlet draws


def load_results():
    summary = pd.read_csv(ROOT / 'lopo_summary.csv', dtype={'test_patient': str, 'val_patient': str})
    required = {'fold', 'test_patient', 'val_patient', 'n_test_fovs'}
    if not required.issubset(summary.columns):
        raise ValueError(f'Missing summary columns: {required - set(summary.columns)}')
    if summary.empty or summary.test_patient.duplicated().any() or summary.fold.duplicated().any():
        raise ValueError('Expected exactly one completed LOPO fold per patient.')
    summary = summary.sort_values('fold').reset_index(drop=True)
    if not set(summary.val_patient).issubset(set(summary.test_patient)):
        raise ValueError('Some validation patients have no completed held-out fold. Complete LOPO first.')
    records = {}
    for row in summary.itertuples(index=False):
        patient = row.test_patient
        if row.val_patient == patient:
            raise ValueError(f'Test and validation patient coincide: {patient}')
        folder = ROOT / f'fold_{int(row.fold):02d}_{patient}'
        paths = sorted(folder.glob(f'{patient}__FOV_*_prediction.npz'))
        if len(paths) != int(row.n_test_fovs):
            raise ValueError(f'{folder}: expected {row.n_test_fovs} FOVs, found {len(paths)}.')
        if not paths:
            raise ValueError(f'No prediction files for {patient}.')
        records[patient] = []
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                gt = np.asarray(data['labels'], dtype=np.int64)
                pred = np.asarray(data['pred'])
            if gt.ndim != 2 or gt.shape != pred.shape:
                raise ValueError(f'Expected matching 2D maps: {path}')
            if np.any(gt > 2) or not np.isin(pred, CLASSES).all():
                raise ValueError(f'Unexpected class IDs: {path}')
            if np.any(gt < 0):
                print(f'Warning: negative labels in {path.name}; excluded from prior estimates, passed unchanged to original metrics.')
            fov = path.stem.split('__FOV_', 1)[1].removesuffix('_prediction')
            records[patient].append({'fov': fov, 'labels': gt, 'pred': pred, 'file': path.name})
    if len(records) != 15 or sum(map(len, records.values())) != 16:
        print("WARNING: expected manuscript cohort of 15 patients / 16 FOVs; verify that the LOPO run is complete.")
    return summary, records


def get_label_statistics(records):
    """Cache each patient's class counts and connected component areas."""
    stats = {}
    for patient, fovs in records.items():
        counts = np.zeros(3, dtype=np.int64)
        areas = []
        for item in fovs:
            gt = item['labels']
            counts += np.bincount(gt[gt >= 0], minlength=3)
            # Components are measured separately per phenotype (8-connectivity).
            # These are proxies for cell-sized structures, not instance IDs.
            for c in (1, 2):
                cc, n = connected_components(gt == c, structure=np.ones((3, 3), dtype=bool))
                if n:
                    areas.extend(np.bincount(cc.ravel(), minlength=n + 1)[1:])
        stats[patient] = (counts, np.asarray(areas, dtype=np.int64))
    return stats


@lru_cache(maxsize=None)
def disk_offsets(radius):
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    yy, xx = np.where(y * y + x * x <= radius * radius)
    return yy - radius, xx - radius


def fold_parameters(stats, train_patients):
    counts = np.sum([stats[p][0] for p in train_patients], axis=0)
    if np.any(counts == 0):
        raise ValueError(f'Missing training class: {counts}')
    priors = counts / counts.sum()
    areas = np.concatenate([stats[p][1] for p in train_patients])
    if not areas.size:
        raise ValueError('No foreground components in training masks.')
    # Equivalent circular radius, discretized on the original Raman pixel grid.
    # A single-pixel component can produce radius zero (one pixel).
    radii = np.maximum(0, np.rint(np.sqrt(areas / np.pi) - 0.5)).astype(int)
    # Use actual discrete disk areas for reporting the training radius prior.
    unique, counts_r = np.unique(radii, return_counts=True)
    mean_disk_area = float(np.average([len(disk_offsets(int(r))[0]) for r in unique], weights=counts_r))
    return priors, areas, radii, mean_disk_area


def class_frequency_random(shape, priors, rng):
    return rng.choice(3, size=shape, p=priors).astype(np.uint8)


def random_spatial_segmentation(shape, priors, radii, rng):
    """Random sequential placement of non-overlapping discrete disks.

    Radii are sampled from the pooled training-fold prior. Each sampled
    radius receives several random placement attempts before resampling.
    Disks are fully contained within the image (no edge clipping). Marks
    are sampled independently of radius and position. Stop at the target
    foreground pixel count, allowing only a small final-disk overshoot.
    """
    h, w = shape
    q = float(priors[1:].sum())
    target = int(round(q * h * w))
    pred = np.zeros(shape, dtype=np.uint8)
    if target == 0:
        return pred

    # Preserve the empirical radius distribution among disks that fit.
    radii = np.asarray(radii, dtype=int)
    radii = radii[(radii >= 0) & (2 * radii + 1 <= min(h, w))]
    if not radii.size:
        raise ValueError(f'No training disks fit the image shape {shape}.')
    unique, counts = np.unique(radii, return_counts=True)
    offsets = [disk_offsets(int(r)) for r in unique]
    areas = np.array([len(dy) for dy, dx in offsets], dtype=int)
    radius_probs = counts / counts.sum()
    class_probs = priors[1:] / q
    min_area = int(areas.min())
    # Limit final overshoot to at most one smallest disk (minus one pixel).
    # When radius zero exists, the target can be matched exactly.
    allowed_overshoot = min_area - 1
    occupied = 0
    failed_disks = 0

    while occupied < target:
        remaining = target - occupied
        eligible = areas <= remaining + allowed_overshoot
        if not eligible.any():
            raise RuntimeError('No disk fits the remaining coverage target.')
        if eligible.all():
            idx = int(rng.choice(len(unique), p=radius_probs))
        else:
            p = radius_probs * eligible
            idx = int(rng.choice(len(unique), p=p / p.sum()))
        r = int(unique[idx])
        dy, dx = offsets[idx]

        # Retry centers for the same radius to reduce size-dependent rejection.
        placed = False
        for _ in range(MAX_CENTER_TRIES):
            y = int(rng.integers(r, h - r))
            x = int(rng.integers(r, w - r))
            yy, xx = y + dy, x + dx
            if np.any(pred[yy, xx] != 0):
                continue
            c = rng.choice([1, 2], p=class_probs)
            pred[yy, xx] = c
            occupied += int(areas[idx])
            placed = True
            break

        if placed:
            failed_disks = 0
        else:
            failed_disks += 1
            if failed_disks >= MAX_FAILED_DISKS:
                raise RuntimeError(f'Unable to place non-overlapping disks: '
                                   f'{occupied}/{target} foreground pixels in {shape}.')

    return pred



def random_spatial_dirichlet(shape, radii, rng):
    """Disjoint random disks with independently drawn, symmetric class priors.

    Draw a target composition per map. Sample an empirical radius inventory
    and randomly pack its disks largest-first to reduce high-density jamming.
    Unplaceable area is offered to smaller empirical radii. If even the
    smallest empirical disk cannot fit, leave a deficit and report it; never
    overlap disks or invent a radius absent from the training prior.
    Phenotype marks are iid conditional on foreground, independently of radius.
    """
    h, w = shape
    n_pixels = h * w
    priors = rng.dirichlet(DIRICHLET_ALPHA)
    q = float(priors[1:].sum())
    target = int(round(q * n_pixels))
    pred = np.zeros(shape, dtype=np.uint8)
    radii = np.asarray(radii, dtype=int)
    radii = radii[(radii >= 0) & (2 * radii + 1 <= min(h, w))]
    if not radii.size:
        raise ValueError(f'No training disks fit image shape {shape}.')
    unique, counts = np.unique(radii, return_counts=True)
    offsets = [disk_offsets(int(r)) for r in unique]
    areas = np.array([len(dy) for dy, dx in offsets], dtype=int)
    radius_probs = counts / counts.sum()
    mean_area = float(areas @ radius_probs)
    class_probs = priors[1:] / q if q else np.array([0.5, 0.5])

    # Sample a radius inventory independently of the test IHC and U-Net.
    # Keep the prefix that fits in the target area budget. The remaining
    # (sub-disk) area is offered to smaller empirical radii during packing.
    planned = np.zeros(len(unique), dtype=int)
    budget = target
    while budget > 0:
        draws = rng.choice(len(unique), size=max(32, int(np.ceil(budget / mean_area))), p=radius_probs)
        cum = np.cumsum(areas[draws])
        n_keep = int(np.searchsorted(cum, budget, side='right'))
        if n_keep:
            planned += np.bincount(draws[:n_keep], minlength=len(unique))
            budget -= int(cum[n_keep - 1])
        if n_keep < len(draws):
            break

    placed = np.zeros(len(unique), dtype=int)
    carry = 0
    flat = pred.ravel()
    # Pack larger disks first; each radius uses shuffled eligible centers.
    # This avoids repeated random proposals at high occupancy. Centers are
    # rechecked after every accepted disk since earlier disks remove space.
    for idx in range(len(unique) - 1, -1, -1):
        r = int(unique[idx])
        area = int(areas[idx])
        if idx == 0:
            carry += budget
        n_requested = int(planned[idx]) + carry // area
        carry %= area
        if not n_requested:
            continue
        if r == 0:
            free = np.flatnonzero(flat == 0)
            n = min(n_requested, free.size)
            if n:
                centers = rng.choice(free, size=n, replace=False)
                flat[centers] = rng.choice([1, 2], size=n, p=class_probs)
                placed[idx] = n
        else:
            dy, dx = offsets[idx]
            footprint = np.zeros((2 * r + 1, 2 * r + 1), dtype=bool)
            footprint[dy + r, dx + r] = True
            candidates = np.flatnonzero(binary_erosion(pred == 0, structure=footprint, border_value=0))
            rng.shuffle(candidates)
            delta = dy * w + dx
            marks = rng.choice([1, 2], size=n_requested, p=class_probs)
            n = 0
            for center in candidates:
                indices = center + delta
                if np.any(flat[indices]):
                    continue
                flat[indices] = marks[n]
                n += 1
                if n == n_requested:
                    break
            placed[idx] = n
        carry += (n_requested - int(placed[idx])) * area

    occupied = int(placed @ areas)
    if occupied != int(np.count_nonzero(pred)) or occupied > target:
        raise RuntimeError('Non-overlap/coverage accounting check failed.')
    # Compare realized to proposed composition and spatial size distribution.
    # A packing deficit is not treated as a random change in the target prior.
    fractions = np.bincount(pred.ravel(), minlength=3) / n_pixels
    n_disks = int(placed.sum())
    zero_idx = np.flatnonzero(unique == 0)
    singleton_pixels = int(placed[zero_idx[0]]) if zero_idx.size else 0
    planned_singletons = int(planned[zero_idx[0]]) if zero_idx.size else 0
    redistributed = int(np.maximum(placed - planned, 0) @ areas)
    diagnostics = {
        'target_background_fraction': float(priors[0]),
        'target_loss_fraction': float(priors[1]),
        'target_retained_fraction': float(priors[2]),
        'target_foreground_pixels': target,
        'actual_foreground_pixels': occupied,
        'packing_shortfall_fraction': (target - occupied) / n_pixels,
        'actual_background_fraction_full_map': float(fractions[0]),
        'actual_loss_fraction_full_map': float(fractions[1]),
        'actual_retained_fraction_full_map': float(fractions[2]),
        'spatial_n_disks': n_disks,
        'spatial_mean_disk_area_px_realized': occupied / n_disks if n_disks else np.nan,
        'spatial_mean_disk_area_px_prior': mean_area,
        'spatial_single_pixel_fraction_of_foreground': singleton_pixels / occupied if occupied else np.nan,
        'spatial_planned_single_pixel_count': planned_singletons,
        'spatial_actual_single_pixel_count': singleton_pixels,
        'spatial_reallocated_fraction_of_foreground': redistributed / occupied if occupied else np.nan,
    }
    return pred, diagnostics


def celllike_radius_prior(radii, shape=None):
    """Condition the original empirical discrete-radius prior on non-singletons.

    No clipping/upscaling of excluded radii. Optional image-fit constraint is
    geometric only and does not depend on the Dirichlet draw or test labels.
    """
    radii = np.asarray(radii, dtype=int)
    keep = radii >= MIN_CELL_RADIUS
    if shape is not None:
        keep &= 2 * radii + 1 <= min(shape)
    eligible = radii[keep]
    if not eligible.size:
        raise ValueError('No eligible cell-like training radii. Check the prior and image shape.')
    unique, counts = np.unique(eligible, return_counts=True)
    areas = np.array([len(disk_offsets(int(r))[0]) for r in unique], dtype=int)
    return unique, counts / counts.sum(), areas, eligible


def random_spatial_dirichlet_celllike(shape, radii, rng):
    """Randomly pack an iid inventory of whole non-overlapping cell-like disks.

    The symmetric Dirichlet draw anchors foreground area and conditional marks.
    Radii are drawn from the *same* filtered training prior for every map.
    Stop the inventory at the first cumulative area >= target (one whole disk
    overshoot at most). No rejection of a radius to fit the remaining budget.
    Pack largest first at randomly ordered feasible centers. If an inventory
    disk cannot be placed, discard it; never substitute or shrink it. Report
    all coverage and size-distribution deviations, including packing deficits.
    Phenotype marks are drawn only after placement, independently of geometry.
    """
    h, w = shape
    n_pixels = h * w
    priors = rng.dirichlet(DIRICHLET_ALPHA)
    q = float(priors[1:].sum())
    target = int(round(q * n_pixels))
    class_probs = priors[1:] / q if q else np.array([0.5, 0.5])
    unique, radius_probs, areas, eligible = celllike_radius_prior(radii, shape)
    mean_area = float(areas @ radius_probs)
    planned = np.zeros(len(unique), dtype=int)
    budget = target
    while budget > 0:
        draws = rng.choice(len(unique), size=max(32, int(np.ceil(budget / mean_area))), p=radius_probs)
        cum = np.cumsum(areas[draws])
        # Include the first complete disk that reaches/exceeds the soft target.
        n_keep = min(len(draws), int(np.searchsorted(cum, budget, side='left')) + 1)
        planned += np.bincount(draws[:n_keep], minlength=len(unique))
        budget -= int(cum[n_keep - 1])

    # Instance IDs keep geometry and phenotype sampling separate, and make the
    # no-overlap check explicit even for adjacent disks of the same phenotype.
    instances = np.zeros(shape, dtype=np.int32)
    flat = instances.ravel()
    placed = np.zeros(len(unique), dtype=int)
    next_id = 1
    for idx in range(len(unique) - 1, -1, -1):
        n_requested = int(planned[idx])
        if not n_requested:
            continue
        r = int(unique[idx])
        dy, dx = disk_offsets(r)
        footprint = np.zeros((2*r+1, 2*r+1), dtype=bool)
        footprint[dy+r, dx+r] = True
        candidates = np.flatnonzero(binary_erosion(instances == 0, structure=footprint, border_value=0))
        rng.shuffle(candidates)
        delta = dy*w + dx
        for center in candidates:
            indices = center + delta
            if np.any(flat[indices]):
                continue
            flat[indices] = next_id
            next_id += 1
            placed[idx] += 1
            if placed[idx] == n_requested:
                break
        # No redistribution of rejected area to smaller radii.

    occupied = int(placed @ areas)
    n_disks = int(placed.sum())
    planned_pixels = int(planned @ areas)
    n_planned = int(planned.sum())
    if (np.any(placed > planned) or occupied != np.count_nonzero(instances)
            or n_disks != next_id - 1 or np.any(unique < MIN_CELL_RADIUS)):
        raise RuntimeError('Disk packing accounting failed.')
    lookup = np.zeros(next_id, dtype=np.uint8)
    if n_disks:
        lookup[1:] = rng.choice([1, 2], size=n_disks, p=class_probs)
    pred = lookup[instances]
    fractions = np.bincount(pred.ravel(), minlength=3) / n_pixels
    p_planned = planned / n_planned if n_planned else np.zeros_like(radius_probs)
    p_placed = placed / n_disks if n_disks else np.zeros_like(radius_probs)
    tv = lambda a, b: float(0.5 * np.abs(a-b).sum())
    diagnostics = {
        'target_background_fraction': float(priors[0]),
        'target_loss_fraction': float(priors[1]),
        'target_retained_fraction': float(priors[2]),
        'target_foreground_pixels': target,
        'actual_foreground_pixels': occupied,
        'packing_shortfall_fraction': max(0, target-occupied) / n_pixels,
        'signed_foreground_error': (occupied-target) / n_pixels,
        'inventory_foreground_pixels': planned_pixels,
        'packing_rejected_area_fraction': (planned_pixels-occupied) / n_pixels,
        'actual_background_fraction_full_map': float(fractions[0]),
        'actual_loss_fraction_full_map': float(fractions[1]),
        'actual_retained_fraction_full_map': float(fractions[2]),
        'spatial_n_disks': n_disks,
        'spatial_n_planned_disks': n_planned,
        'spatial_n_rejected_disks': n_planned-n_disks,
        'spatial_mean_disk_area_px_realized': occupied / n_disks if n_disks else np.nan,
        'spatial_mean_disk_area_px_prior': mean_area,
        'spatial_mean_disk_area_px_planned': planned_pixels/n_planned if n_planned else np.nan,
        'spatial_single_pixel_fraction_of_foreground': 0.0 if occupied else np.nan,
        'spatial_actual_single_pixel_count': 0,
        'spatial_reallocated_fraction_of_foreground': 0.0 if occupied else np.nan,
        'spatial_min_placed_disk_area_px': int(areas[placed > 0].min()) if n_disks else np.nan,
        'spatial_filtered_prior_fraction': 1 - len(eligible)/len(radii),
        'spatial_size_tv_planned_vs_prior': tv(p_planned, radius_probs) if n_planned else np.nan,
        'spatial_size_tv_placed_vs_prior': tv(p_placed, radius_probs) if n_disks else np.nan,
        'spatial_size_tv_placed_vs_planned': tv(p_placed, p_planned) if n_disks and n_planned else np.nan,
        'spatial_radii_px': '|'.join(map(str, unique)),
        'spatial_radius_prior_probabilities': '|'.join(f'{p:.9g}' for p in radius_probs),
        'spatial_planned_radius_counts': '|'.join(map(str, planned)),
        'spatial_placed_radius_counts': '|'.join(map(str, placed)),
    }
    return pred, diagnostics


def compute_metrics(gt, pred):
    return {
        'tolerant_f1': float(tolerant_f1(gt, pred, radius=RADIUS)),
        'block_phenotype_agreement': float(block_phenotype_agreement(gt, pred, block_size=BLOCK_SIZE)),
        'block_composition_agreement': float(block_composition_agreement(gt, pred, block_size=BLOCK_SIZE)),
    }


def result_row(fold, patient, item, method, repeat, pred):
    gt = item['labels']
    valid = gt >= 0
    fractions = np.bincount(pred[valid].astype(int), minlength=3) / valid.sum()
    return {'fold': fold, 'patient': patient, 'fov': item['fov'], 'file': item['file'],
            'method': method, 'repeat': repeat, 'n_pixels': int(valid.sum()),
            'pred_background_fraction': fractions[0], 'pred_loss_fraction': fractions[1],
            'pred_retained_fraction': fractions[2], **compute_metrics(gt, pred)}


def aggregate_results(per_fov):
    """First aggregate FOVs within each patient/repeat, then average repetitions."""
    keys = ['method', 'patient', 'repeat']
    values = METRICS + ['pred_background_fraction', 'pred_loss_fraction', 'pred_retained_fraction']
    rows = []
    for key, group in per_fov.groupby(keys, sort=True):
        weights = group['n_pixels'].to_numpy() if FOV_AGGREGATION == 'pixel_weighted' else np.ones(len(group))
        if FOV_AGGREGATION not in {'equal_fov', 'pixel_weighted'}:
            raise ValueError(f'Unknown aggregation: {FOV_AGGREGATION}')
        row = dict(zip(keys, key))
        row['n_fovs'] = len(group)
        for col in values:
            x = group[col].to_numpy(dtype=float)
            valid = np.isfinite(x)
            row[col] = np.average(x[valid], weights=weights[valid]) if valid.any() else np.nan
        rows.append(row)
    patient_repeats = pd.DataFrame(rows)
    patient_rows = []
    for (method, patient), group in patient_repeats.groupby(['method', 'patient'], sort=True):
        row = {'method': method, 'patient': patient, 'n_fovs': int(group.n_fovs.iloc[0]), 'n_repeats': len(group)}
        for col in values:
            row[col] = group[col].mean()
            if col in METRICS:
                row[f'{col}_random_sd'] = group[col].std() if len(group) > 1 else np.nan
                row[f'{col}_n_valid_repeats'] = int(group[col].notna().sum())
        patient_rows.append(row)
    per_patient = pd.DataFrame(patient_rows)
    summary_rows = []
    for method, group in per_patient.groupby('method', sort=True):
        for metric in METRICS:
            x = group[metric].dropna()
            summary_rows.append({'method': method, 'metric': metric, 'n_patients': len(x),
                                 'mean': x.mean(), 'sd': x.std(), 'median': x.median(),
                                 'q1': x.quantile(0.25), 'q3': x.quantile(0.75)})
    return patient_repeats, per_patient, pd.DataFrame(summary_rows)


def main():
    if not isinstance(MIN_CELL_RADIUS, int) or MIN_CELL_RADIUS < 1:
        raise ValueError('MIN_CELL_RADIUS must be an integer >= 1.')
    if N_REPEATS < 1:
        raise ValueError('N_REPEATS must be positive.')
    # if not np.isfinite(DIRICHLET_ALPHA) or DIRICHLET_ALPHA <= 0:
    #     raise ValueError('DIRICHLET_ALPHA must be finite and positive.')
    summary, records = load_results()
    stats = get_label_statistics(records)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, fold_rows = [], []
    for fold in summary.itertuples(index=False):
        test, val = fold.test_patient, fold.val_patient
        train = sorted(set(records) - {test, val})
        priors, areas, radii, mean_disk_area = fold_parameters(stats, train)
        unique_cell, probs_cell, areas_cell, eligible_cell = celllike_radius_prior(radii)
        print(f'Fold {fold.fold:02d}: {test} | train={len(train)} | priors B/L/R={priors.round(4)}', flush=True)
        fold_rows.append({'fold': fold.fold, 'patient': test, 'validation_patient': val,
                          'training_patients': '|'.join(train), 'n_training_patients': len(train),
                          'prior_background': priors[0], 'prior_loss': priors[1], 'prior_retained': priors[2],
                          'n_training_components': len(areas), 'median_component_area_px': np.median(areas),
                          'median_disk_radius_px': np.median(radii), 'mean_disk_area_px': mean_disk_area,
                          'seed': SEED, 'n_repeats': N_REPEATS, 'tolerance_radius': RADIUS,
                          'block_size': BLOCK_SIZE, 'fov_aggregation': FOV_AGGREGATION,
                          'spatial_model': 'nonoverlapping_disks',
                          'spatial_edge_policy': 'fully_contained',
                          'max_center_tries': MAX_CENTER_TRIES, 'max_failed_disks': MAX_FAILED_DISKS,
                          'dirichlet_alpha': DIRICHLET_ALPHA,
                          'dirichlet_spatial_model': 'largest_first_nonoverlapping_disks',
                          'dirichlet_packing_policy': 'redistribute_unplaced_area_to_smaller_empirical_disks (legacy only)',
                          'celllike_packing_policy': 'largest_first_fixed_inventory_no_redistribution',
                          'celllike_min_radius_px': MIN_CELL_RADIUS,
                          'celllike_min_disk_area_px': int(areas_cell.min()),
                          'celllike_filtered_prior_fraction': 1-len(eligible_cell)/len(radii),
                          'celllike_mean_disk_area_px_prior': float(areas_cell @ probs_cell),
                          'celllike_radii_px': '|'.join(map(str, unique_cell)),
                          'celllike_radius_prior_probabilities': '|'.join(f'{p:.9g}' for p in probs_cell)})
        for fov_index, item in enumerate(records[test]):
            gt = item['labels']
            if not np.any(gt >= 0):
                raise ValueError(f'No valid pixels in {item["file"]}')
            rows.append(result_row(fold.fold, test, item, 'unet', 0, item['pred']))
            for repeat in range(N_REPEATS):
                for method in METHODS:
                    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(fold.fold), fov_index, repeat, METHOD_SEEDS[method]]))
                    diagnostics = {}
                    if method == 'class_frequency_random':
                        pred = class_frequency_random(gt.shape, priors, rng)

                    elif method == 'random_spatial_nonoverlap':
                        pred = random_spatial_segmentation(gt.shape, priors, radii, rng)

                    elif method == 'random_spatial_dirichlet':
                        pred, diagnostics = random_spatial_dirichlet(gt.shape, radii, rng)

                    elif method == 'random_spatial_dirichlet_celllike':
                        pred, diagnostics = random_spatial_dirichlet_celllike(gt.shape, radii, rng)

                    elif method == 'uniform_random':
                        pred = rng.integers(0, 3, size=gt.shape, dtype=np.uint8)

                    else:
                        raise ValueError(f'Unknown method: {method}')
                    rows.append({**result_row(fold.fold, test, item, method, repeat, pred), **diagnostics})
            print(f'  FOV {item["fov"]}: {N_REPEATS} maps per baseline completed', flush=True)
        # Keep intermediate raw results if the run is interrupted.
        pd.DataFrame(rows).to_csv(OUTPUT_DIR / 'baseline_per_fov.csv', index=False)
        pd.DataFrame(fold_rows).to_csv(OUTPUT_DIR / 'baseline_fold_parameters.csv', index=False)
    per_fov = pd.DataFrame(rows)
    patient_repeats, per_patient, cohort = aggregate_results(per_fov)
    patient_repeats.to_csv(OUTPUT_DIR / 'baseline_per_patient_repeat.csv', index=False)
    per_patient.to_csv(OUTPUT_DIR / 'baseline_per_patient.csv', index=False)
    cohort.to_csv(OUTPUT_DIR / 'baseline_cohort_summary.csv', index=False)
    print('\nCohort mean ± SD (SD across patients, not random repetitions):')
    print(cohort[['method', 'metric', 'n_patients', 'mean', 'sd']].to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print('\nU-Net reproduction check against manuscript Figure 5D values:')
    reference = dict(zip(METRICS, [0.769, 0.764, 0.837]))
    for row in cohort[cohort.method == 'unet'].itertuples(index=False):
        delta = row.mean - reference[row.metric]
        print(f'  {row.metric}: {row.mean:.4f} vs {reference[row.metric]:.3f} (delta {delta:+.4f})')
        if abs(delta) > 0.001:
            print('  WARNING: verify original Figure 5 patient/FOV aggregation before using the baseline in the manuscript.')
    spatial = per_fov[per_fov.method == 'random_spatial_dirichlet']
    if not spatial.empty:
        cols = ['target_background_fraction', 'target_loss_fraction', 'target_retained_fraction',
                'actual_background_fraction_full_map', 'actual_loss_fraction_full_map', 'actual_retained_fraction_full_map',
                'packing_shortfall_fraction', 'spatial_mean_disk_area_px_realized',
                'spatial_mean_disk_area_px_prior', 'spatial_single_pixel_fraction_of_foreground',
                'spatial_reallocated_fraction_of_foreground']
        print('\nDirichlet spatial diagnostics (all simulated maps):')
        print(spatial[cols].agg(['mean', 'std', 'min', 'max']).T.to_string(float_format=lambda x: f'{x:.4f}'))
        if spatial['packing_shortfall_fraction'].max() > 0.01:
            print('WARNING: at least one map missed its sampled foreground target by more than 1 percentage point.')
        spatial[['fold', 'patient', 'fov', 'repeat'] + cols].to_csv(OUTPUT_DIR / 'dirichlet_spatial_diagnostics.csv', index=False)
    celllike = per_fov[per_fov.method == 'random_spatial_dirichlet_celllike']
    if not celllike.empty:
        cols = ['target_background_fraction', 'target_loss_fraction', 'target_retained_fraction',
                'actual_background_fraction_full_map', 'actual_loss_fraction_full_map', 'actual_retained_fraction_full_map',
                'target_foreground_pixels', 'actual_foreground_pixels', 'inventory_foreground_pixels',
                'packing_shortfall_fraction', 'signed_foreground_error', 'packing_rejected_area_fraction',
                'spatial_n_disks', 'spatial_n_planned_disks', 'spatial_n_rejected_disks',
                'spatial_mean_disk_area_px_realized', 'spatial_mean_disk_area_px_prior',
                'spatial_mean_disk_area_px_planned', 'spatial_min_placed_disk_area_px',
                'spatial_single_pixel_fraction_of_foreground', 'spatial_actual_single_pixel_count',
                'spatial_reallocated_fraction_of_foreground', 'spatial_filtered_prior_fraction',
                'spatial_size_tv_planned_vs_prior', 'spatial_size_tv_placed_vs_prior',
                'spatial_size_tv_placed_vs_planned']
        hist = ['spatial_radii_px', 'spatial_radius_prior_probabilities',
                'spatial_planned_radius_counts', 'spatial_placed_radius_counts']
        print('\nCell-like spatial diagnostics (all simulated maps):')
        print(celllike[cols].agg(['mean', 'std', 'min', 'max']).T.to_string(float_format=lambda x: f'{x:.4f}'))
        celllike[['fold', 'patient', 'fov', 'repeat'] + cols + hist].to_csv(
            OUTPUT_DIR / 'dirichlet_celllike_diagnostics.csv', index=False)
        if celllike['packing_shortfall_fraction'].max() > 0.01:
            print('NOTE: some maps could not achieve their sampled density. No smaller disks were substituted.')
        print('Valid metric repetitions per patient (original metrics; check missing-class behavior):')
        valid_cols = [f'{m}_n_valid_repeats' for m in METRICS]
        print(per_patient.loc[per_patient.method == 'random_spatial_dirichlet_celllike', ['patient'] + valid_cols].to_string(index=False))
    print(f'\nSaved to {OUTPUT_DIR.resolve()}')


if __name__ == '__main__':
    main()
