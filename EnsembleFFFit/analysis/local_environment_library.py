"""
Reference-phase library building + self-validation for the ACE-based
local-environment/phase classifier. See local_environment_fingerprints.py
for the feature source and local_environment_classify.py for how the
library built here is actually used to classify real structures.
"""
import numpy as np

from .local_environment_fingerprints import compute_ace_fingerprints


def build_canonical_library(reference_phases, bset, cluster_distance_threshold=2.0,
                             min_cluster_fraction=0.03, relative_face_threshold=0.02):
    """
    reference_phases: {phase_label: [Atoms, ...]} -- one or more reference
      structures per phase. A single-element list is the simple "bulk
      only" case; multiple elements (e.g. a bulk cell plus a surface- or
      vdW-gap-terminated cell for the same phase) are fingerprinted
      SEPARATELY (each keeps its own correct cell/periodicity for correct
      neighbor-finding) then concatenated before clustering -- lets the
      clustering below discover a genuinely distinct site type (e.g. a
      "surface Se" site) if the reference set contains one, with no
      special-case code needed for the multi-structure case.
    bset: an ACEBBasisSet, e.g. from local_environment_fingerprints.
      load_ace_basis(basis_path). Which basis/generation this points at
      is itself a real, documented tunable of the resulting
      classification -- see local_environment_classify.py's own module
      docstring.

    Finds one or MORE canonical fingerprints per (phase, species) -- one
    per crystallographically-distinct site type -- via hierarchical/
    agglomerative clustering on the full z-scored ACE-projection feature
    vector (scipy linkage + a distance cutoff), rather than a single
    blended average (confirmed, on a real system, to erase real
    structural heterogeneity and cause misclassification when a phase's
    own sublattice genuinely splits into many distinct site types) or
    exact-match grouping on a derived index (confirmed too sensitive to
    an arbitrary threshold).

    cluster_distance_threshold: scipy fcluster's 'distance' criterion, in
      z-scored Euclidean units. min_cluster_fraction: clusters below this
      fraction of their (phase, species)'s own atom count are merged into
      their nearest surviving cluster (by centroid distance) -- handles
      likely supercell-boundary-tiling artifacts in the rarest groups,
      not genuine site types. NEITHER parameter has been swept/validated
      against a real sensitivity test yet -- see local_environment_
      classify.py's own "Exposed parameters" table for what has and
      hasn't been checked.

    Returns (library, scaler, per_phase_fp, cluster_report):
      library[(phase_label, species, cluster_id)] = mean ACE-projection
        feature vector (un-scaled) -- cluster_id is 0-indexed, LOCAL to
        each (phase, species) pair (not globally unique on its own).
      scaler = (mean, std), pooled over every per-atom feature vector
        across every phase (not just cluster means, which aren't known
        before clustering).
      per_phase_fp[phase_label] = the MERGED fingerprint dict for that
        phase (every variant structure concatenated) -- passed directly
        to self_validate.
      cluster_report[(phase_label, species)] = [(cluster_id, n_atoms,
        fraction), ...] -- for inspecting the site-type split before
        trusting classification results built from it.
    """
    from scipy.cluster.hierarchy import linkage, fcluster

    per_phase_fp = {}
    raw_feats_by_phase = {}
    for phase_label, structures in reference_phases.items():
        fps = [compute_ace_fingerprints(a, bset, relative_face_threshold) for a in structures]
        merged = {
            'species': np.concatenate([fp['species'] for fp in fps]),
            'features': np.concatenate([fp['features'] for fp in fps], axis=0),
        }
        per_phase_fp[phase_label] = merged
        raw_feats_by_phase[phase_label] = merged['features']

    all_atom_feats = np.concatenate(list(raw_feats_by_phase.values()), axis=0)
    mean = all_atom_feats.mean(axis=0)
    std = all_atom_feats.std(axis=0)
    std[std < 1e-8] = 1.0   # avoid div-by-zero for constant features
    scaler = (mean, std)

    library = {}
    cluster_report = {}
    for phase_label, fp in per_phase_fp.items():
        feats_scaled = (raw_feats_by_phase[phase_label] - mean) / std
        for species in set(fp['species']):
            mask = fp['species'] == species
            idxs = np.nonzero(mask)[0]
            sub_feats = feats_scaled[idxs]
            n_atoms = len(idxs)

            if n_atoms == 1:
                cluster_labels = np.array([1])
            else:
                Z = linkage(sub_feats, method='average', metric='euclidean')
                cluster_labels = fcluster(Z, t=cluster_distance_threshold, criterion='distance')

            # Merge clusters below min_cluster_fraction into their nearest
            # surviving cluster (by centroid distance).
            unique_labels, counts = np.unique(cluster_labels, return_counts=True)
            centroids = {lbl: sub_feats[cluster_labels == lbl].mean(axis=0) for lbl in unique_labels}
            min_count = max(1, min_cluster_fraction * n_atoms)
            survivors = [lbl for lbl, c in zip(unique_labels, counts) if c >= min_count]
            if not survivors:
                survivors = [unique_labels[np.argmax(counts)]]
            remap = {}
            for lbl in unique_labels:
                if lbl in survivors:
                    remap[lbl] = lbl
                else:
                    dists = {s: np.linalg.norm(centroids[lbl] - centroids[s]) for s in survivors}
                    remap[lbl] = min(dists, key=dists.get)
            final_labels = np.array([remap[lbl] for lbl in cluster_labels])

            report_rows = []
            for cluster_id, final_lbl in enumerate(sorted(set(final_labels))):
                cluster_mask = final_labels == final_lbl
                raw_cluster_feats = raw_feats_by_phase[phase_label][idxs[cluster_mask]]
                library[(phase_label, species, cluster_id)] = raw_cluster_feats.mean(axis=0)
                report_rows.append((cluster_id, int(cluster_mask.sum()), float(cluster_mask.sum()) / n_atoms))
            cluster_report[(phase_label, species)] = report_rows

    return library, scaler, per_phase_fp, cluster_report


def self_validate(library, scaler, per_phase_fp, temperature_factor=0.2):
    """
    Classifies every reference phase's own (merged) atoms against the
    library built from them, using a PROVISIONAL within_phase_scale
    derived from the library's own atoms (median raw z-scored distance
    from each reference atom to its own phase's nearest-matching cluster)
    -- there is no independent "real" data to calibrate against at this
    point, unlike local_environment_classify.calibrate_within_phase_
    scale's in-situ, real-trajectory-based calibration.

    Always run this before trusting any real classification built from
    the library -- it is the one mandatory sanity check this capability
    performs on itself. Returns a plain dict, never aborts on its own:
      {phase_label: {'n_atoms': int, 'accuracy': float, 'mean_membership':
        float, 'misclassified_as': {other_phase_label: count},
        'margins_to_wrong_phase': {other_phase_label: np.ndarray},
        'provisional_within_phase_scale': float}}

    'margins_to_wrong_phase' holds, for each OTHER phase this phase's
    atoms got misclassified into, the RAW z-scored distance gap
    (d_true_phase - d_other_phase, always >= 0 since the atom was in fact
    closer to the wrong phase) for exactly those misclassified atoms --
    the quantity discover_composite_pairs needs for non-degenerate
    composite-pair margin calibration (see that function's own docstring
    for why the raw distance, not classify_structure's own post-softmax
    membership margin, is required here).
    """
    from .local_environment_classify import classify_structure

    mean, std = scaler
    phase_labels = sorted(set(k[0] for k in library))

    all_self_dists = []
    for phase_label, fp in per_phase_fp.items():
        feats = (fp['features'] - mean) / std
        cluster_keys = [k for k in library if k[0] == phase_label]
        for species in set(fp['species']):
            sp_keys = [k for k in cluster_keys if k[1] == species]
            refs = np.array([(library[k] - mean) / std for k in sp_keys])
            mask = fp['species'] == species
            d = np.linalg.norm(feats[mask][:, None, :] - refs[None, :, :], axis=2).min(axis=1)
            all_self_dists.extend(d.tolist())
    provisional_within_phase_scale = float(np.median(all_self_dists)) if all_self_dists else 1.0

    report = {}
    for phase_label, fp in per_phase_fp.items():
        result = classify_structure(fp, library, scaler, provisional_within_phase_scale,
                                     temperature_factor=temperature_factor)
        correct = result['top_phase'] == phase_label
        accuracy = float(correct.mean())
        mean_membership = float(result['membership'][:, phase_labels.index(phase_label)].mean())

        misclassified_as = {}
        margins_to_wrong_phase = {}
        if accuracy < 1.0:
            own_idx = phase_labels.index(phase_label)
            for other_phase in sorted(set(result['top_phase'][~correct].tolist())):
                wrong_mask = (~correct) & (result['top_phase'] == other_phase)
                misclassified_as[other_phase] = int(wrong_mask.sum())
                other_idx = phase_labels.index(other_phase)
                d_own = result['distances'][wrong_mask, own_idx]
                d_other = result['distances'][wrong_mask, other_idx]
                margins_to_wrong_phase[other_phase] = d_own - d_other

        report[phase_label] = {
            'n_atoms': int(len(fp['species'])),
            'accuracy': accuracy,
            'mean_membership': mean_membership,
            'misclassified_as': misclassified_as,
            'margins_to_wrong_phase': margins_to_wrong_phase,
            'provisional_within_phase_scale': provisional_within_phase_scale,
        }
    return report


def discover_composite_pairs(self_validation_report, min_confusion_rate=0.02):
    """
    Auto-discovers which phase pairs deserve a composite "A (B)" label and
    calibrates each pair's own margin threshold, directly from self_
    validate's own confusion data -- generalizes a hand-typed pair list
    into something computed from evidence, per-deployment.

    For every (true_phase, confused_as) direction whose confusion rate
    (misclassified count / n_atoms) is >= min_confusion_rate, pools the
    RAW z-scored distance margins from BOTH directions of that pair
    (self_validation_report[phase]['margins_to_wrong_phase'][other_phase]
    -- see self_validate's own docstring), and sets mixed_margin_threshold
    to the MEDIAN of that pooled distribution, in the SAME raw z-scored
    distance units classify_structure's own 'distances' output uses (no
    further normalization needed -- both are computed with the same
    scaler).

    This is deliberately NOT calibrated from classify_structure's own
    post-softmax membership margin (top1 weight - top2 weight). Confirmed
    on a real system (2026-11-23): that margin saturates near 1.0 for
    nearly ALL misclassified atoms, because softmax at the usual
    temperature_factor amplifies even a small raw-distance gap into
    near-total confidence -- both max() and median() of the post-softmax
    margin came back ~1.0 regardless of how close the real call actually
    was, which would make every pair-confusable atom get a composite
    label unconditionally rather than only the genuinely ambiguous ones.
    The raw, pre-softmax z-scored distance gap does not have this
    saturation problem.

    Returns {(phase_a, phase_b) sorted tuple: {'label': 'phase_a (phase_b)',
      'mixed_margin_threshold': float, 'n_confused_atoms': int}} -- only
      for pairs that actually clear min_confusion_rate. An empty dict is a
      real, legitimate possible outcome (no pair confused often enough to
      warrant a composite label), not a failure -- report it plainly
      rather than forcing a composite label where none is warranted.
    """
    pooled = {}
    for true_phase, info in self_validation_report.items():
        n_atoms = info['n_atoms']
        for other_phase, count in info['misclassified_as'].items():
            if n_atoms == 0 or count / n_atoms < min_confusion_rate:
                continue
            key = tuple(sorted((true_phase, other_phase)))
            pooled.setdefault(key, []).extend(info['margins_to_wrong_phase'][other_phase].tolist())

    composite_pairs = {}
    for (a, b), margins in pooled.items():
        composite_pairs[(a, b)] = {
            'label': f'{a} ({b})',
            'mixed_margin_threshold': float(np.median(margins)),
            'n_confused_atoms': len(margins),
        }
    return composite_pairs
