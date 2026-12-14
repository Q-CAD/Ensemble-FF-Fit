"""
Classification of real (e.g. MD trajectory) structures against a
local_environment_library.build_canonical_library reference library:
soft (not hard-argmax) per-atom phase membership, neighbor-shell
smoothing, in-situ calibration, and composite/"mixed" site labels for
atoms that genuinely fall in a cross-phase confusion zone.

Exposed parameters -- what's actually been validated, so a user on a
DIFFERENT system knows what to re-check rather than trusting these
numbers blindly. (Pd-Se findings only; always re-run the referenced
sweep/test on a new system rather than reusing these values.)

  basis_path (local_environment_fingerprints.load_ace_basis)
    Controls: which fitted potential/B-basis sources the ACE descriptors.
    Pd-Se finding: changing the basis (3-body vs. a 4-body extension, same
      reference set, same everything else) shifted a real system's final
      classified fraction substantially (Pd3Se10/Pd2Se3 confident fraction
      0.52/0.12-0.14 -> 0.40/0.24) -- basis choice alone, not noise.
    Confidence this generalizes: LOW. This is basis-specific by nature;
      always re-check on a new potential.

  temperature_factor (classify_structure)
    Controls: softmax sharpness (temperature = within_phase_scale *
      temperature_factor).
    Pd-Se finding: 0.2, from a sweep over [1.0, 0.5, 0.3, 0.2, 0.1] on
      self-validation (mean true-phase membership >= 0.91, worst
      individual atom >= 0.60 -- sharp but not over-sharp).
    Confidence this generalizes: MEDIUM. The sweep METHODOLOGY generalizes
      directly; re-run it per system, don't reuse 0.2 blindly.

  uncertain_percentile (calibrate_uncertain_threshold)
    Controls: where "confident" ends and "Uncertain" begins, calibrated
      from a known region of the SAME structure/frame being classified.
    Pd-Se finding: swept 5/10/20 deliberately kept as parallel outputs,
      never collapsed to one "best" value -- this is a genuine user choice
      about conservatism, not something to auto-pick.
    Confidence this generalizes: N/A BY DESIGN -- always expose as a
      user-facing sweep.

  cluster_distance_threshold / min_cluster_fraction
    (local_environment_library.build_canonical_library)
    Controls: site-aware clustering granularity (how many distinct site
      types get discovered per phase/species).
    Pd-Se finding: 2.0 / 0.03 used throughout, never itself swept.
    Confidence this generalizes: LOW-MEDIUM -- untested sensitivity; a
      real gap, not a validated choice.

  n_iterations (smooth_membership_by_neighbors)
    Controls: depth of neighbor-membership smoothing (shell count).
    Pd-Se finding: 1, from a sweep over 1/2/3 (n=1 captured most of the
      benefit; n=2/3 over-eroded minority-phase diversity) -- this exact
      finding reproduced independently on two different fingerprint types
      on one system.
    Confidence this generalizes: MEDIUM-HIGH -- still worth a quick
      re-check on a new system, not blind reuse.

  min_confusion_rate (local_environment_library.discover_composite_pairs)
    Controls: which phase pairs get a "mixed" label and at what observed
      confusion rate.
    Pd-Se finding: NOT YET VALIDATED against real trajectory data as of
      this module's creation -- the underlying raw-distance calibration
      fix (replacing a degenerate post-softmax-margin calibration) has
      only been checked against self-validation data so far.
    Confidence this generalizes: NONE YET.
"""
import numpy as np

UNCERTAIN_LABEL = 'Uncertain'


def _top_phase_and_confidence(membership, phase_labels, uncertain_threshold=None):
    """
    Shared by classify_structure and smooth_membership_by_neighbors.
    top_phase = argmax phase per atom (never 'Uncertain' on its own).
    confidence = top membership weight minus runner-up (a MARGIN --
      relative ambiguity between the top two candidates).
    top_membership = the raw top weight itself (absolute match quality --
      what uncertain_threshold is applied to; an atom far from every
      phase can still "win" by a clear margin if the runner-up is even
      farther, which confidence/margin alone can't catch).
    If uncertain_threshold is None, top_phase_or_uncertain == top_phase
    (no atom gets relabeled).
    """
    top_idx = np.argmax(membership, axis=1)
    sorted_membership = np.sort(membership, axis=1)
    confidence = sorted_membership[:, -1] - sorted_membership[:, -2]
    top_membership = sorted_membership[:, -1]
    top_phase = np.array([phase_labels[i] for i in top_idx])
    if uncertain_threshold is None:
        top_phase_or_uncertain = top_phase.copy()
    else:
        top_phase_or_uncertain = np.where(top_membership < uncertain_threshold, UNCERTAIN_LABEL, top_phase)
    return top_phase, confidence, top_membership, top_phase_or_uncertain


def classify_structure(fp, library, scaler, within_phase_scale, temperature_factor=0.2,
                        uncertain_threshold=None):
    """
    fp: a local_environment_fingerprints.compute_ace_fingerprints dict for
      the structure being classified.
    library, scaler: from local_environment_library.build_canonical_library.
    within_phase_scale: from local_environment_library.self_validate's own
      'provisional_within_phase_scale' (self-validation only) or, for real
      data, calibrate_within_phase_scale's own in-situ result.
    temperature_factor, uncertain_threshold: see this module's own
      "Exposed parameters" docstring above.

    Returns a dict:
      'phase_labels': ordered list (column order of every array below).
      'membership': (N, P) softmax weights, rows sum to 1.
      'distances': (N, P) RAW z-scored Euclidean distance from each atom
        to its nearest-matching cluster of each phase (NaN where that
        phase has no cluster for that atom's species) -- pre-softmax, the
        quantity apply_composite_labels and local_environment_library.
        discover_composite_pairs operate on instead of the post-softmax
        membership margin (which saturates near its extremes -- see this
        module's own composite-labeling functions for why that matters).
      'top_phase': (N,) forced argmax, never 'Uncertain'.
      'top_phase_or_uncertain': (N,) same, but low-top_membership atoms
        relabeled 'Uncertain' per uncertain_threshold.
      'confidence': (N,) top membership weight - runner-up (margin).
      'top_membership': (N,) the raw top weight itself.
      'temperature': the actual softmax temperature used.
    """
    mean, std = scaler
    feats = (fp['features'] - mean) / std
    phase_labels = sorted(set(k[0] for k in library))
    temperature = within_phase_scale * temperature_factor

    refs_by_phase_species = {}
    for key, vec in library.items():
        phase, species = key[0], key[1]
        refs_by_phase_species.setdefault((phase, species), []).append((vec - mean) / std)

    n = len(fp['species'])
    distances = np.full((n, len(phase_labels)), np.nan)
    for pi, phase in enumerate(phase_labels):
        for i in range(n):
            species = fp['species'][i]
            refs = refs_by_phase_species.get((phase, species))
            if refs is None:
                continue
            distances[i, pi] = min(np.linalg.norm(feats[i] - ref) for ref in refs)

    # Numerically-stable softmax: subtract each atom's own minimum
    # distance before exponentiating. Mathematically identical to the
    # naive exp(-d/temperature) for every atom whose distances aren't
    # extreme (softmax is invariant to a constant shift), but fixes a
    # real correctness bug the naive version has: an atom whose feature
    # vector is far from EVERY phase (e.g. a genuinely unrelaxed, highly
    # strained atom right at an un-minimized structure's cleaved edge)
    # could have exp(-d/temperature) underflow to exactly 0.0 for all P
    # phases at once, making membership[i] a 0/0 NaN row -- which then
    # corrupts argmax-based top_phase for that atom silently (confirmed,
    # 2026-11-23, via a real RuntimeWarning on gap-rescaled-but-
    # unminimized reference structures). The shifted version guarantees
    # at least the nearest phase gets exp(0)=1 before normalization, so
    # row_sums is never zero.
    distances_shifted = distances - np.nanmin(distances, axis=1, keepdims=True)
    membership = np.zeros((n, len(phase_labels)))
    valid = ~np.isnan(distances)
    membership[valid] = np.exp(-distances_shifted[valid] / temperature)
    row_sums = membership.sum(axis=1, keepdims=True)
    membership = membership / row_sums

    top_phase, confidence, top_membership, top_phase_or_uncertain = _top_phase_and_confidence(
        membership, phase_labels, uncertain_threshold)

    return {
        'phase_labels': phase_labels,
        'membership': membership,
        'distances': distances,
        'top_phase': top_phase,
        'top_phase_or_uncertain': top_phase_or_uncertain,
        'confidence': confidence,
        'top_membership': top_membership,
        'temperature': temperature,
    }


def calibrate_within_phase_scale(fp, known_region_mask, library, scaler, target_phase):
    """
    In-situ calibration: derives within_phase_scale from a CALLER-SUPPLIED
    boolean mask over fp's own atoms identifying a region already known
    (by the caller's own problem-specific construction -- e.g. "this half
    of the cell was built as pristine crystalline X and these atom
    indices persist across frames") to genuinely be `target_phase` --
    NOT from the pristine reference library's own self-distance (that's
    local_environment_library.self_validate's own PROVISIONAL scale,
    useful only for self-validation itself).

    Calibrating from the SAME regime (temperature, geometry, smoothing
    level) the classifier will actually be applied to was confirmed, on a
    real system, to matter substantially -- using a separate bulk/
    pristine reference's own scale for finite-temperature, confined-
    geometry data was too tight, causing the classifier to call
    confirmed-crystalline atoms far more "Uncertain" than they should be.

    fp: a compute_ace_fingerprints dict for the SAME structure/frame
      known_region_mask refers to.
    known_region_mask: boolean array, len(fp['species']).
    library, scaler: from build_canonical_library.
    target_phase: which phase label the masked atoms are known to be.

    Returns a float (median raw z-scored distance from each masked atom
    to target_phase's own nearest-matching cluster) -- pass as classify_
    structure's within_phase_scale argument.
    """
    mean, std = scaler
    feats = (fp['features'] - mean) / std
    species = fp['species']
    dists = []
    for sp in set(species):
        cluster_keys = [k for k in library if k[0] == target_phase and k[1] == sp]
        if not cluster_keys:
            continue
        refs = np.array([(library[k] - mean) / std for k in cluster_keys])
        mask = (species == sp) & known_region_mask
        if not mask.any():
            continue
        sub_feats = feats[mask]
        d = np.linalg.norm(sub_feats[:, None, :] - refs[None, :, :], axis=2).min(axis=1)
        dists.extend(d.tolist())
    return float(np.median(dists)) if dists else 1.0


def calibrate_uncertain_threshold(top_membership, known_region_mask, percentile):
    """
    In-situ calibration: a percentile of a KNOWN-good region's own
    top_membership distribution (from a classify_structure or smooth_
    membership_by_neighbors call on the SAME structure/frame, at the SAME
    smoothing level the real classification will use). Generalizes a
    "which half of the cell is known-crystalline" heuristic into an
    explicit caller-supplied mask, so this isn't tied to any one system's
    geometry.

    top_membership: (N,) array, from classify_structure's or smooth_
      membership_by_neighbors's own 'top_membership' output.
    known_region_mask: boolean array, len(top_membership).
    percentile: e.g. 10 -- "10% of the atoms in a region we KNOW is
      genuinely the target phase still read this poorly matched; treat
      anything worse than that, anywhere in the real data, as Uncertain."
    """
    return float(np.percentile(top_membership[known_region_mask], percentile))


def smooth_membership_by_neighbors(fp, membership, phase_labels, n_iterations=1,
                                    include_self=True, uncertain_threshold=None):
    """
    Averaged-bond-order-parameter-style neighbor smoothing (Lechner &
    Dellago, J. Chem. Phys. 2008) -- distinguishes "looks locally like a
    phase in isolation" from "is actually part of a coherent, extended
    ordered region." Each pass replaces every atom's membership vector
    with the (optionally self-inclusive) average of its own and its
    Voronoi-adjacent first-shell neighbors' membership vectors, using
    fp['neighbor_indices'] (no new neighbor-finding needed). n_iterations
    extends the effective receptive field by one more shell per pass --
    see this module's own "Exposed parameters" docstring for what's been
    validated about this value on one real system.

    fp: a compute_ace_fingerprints dict (needs 'neighbor_indices').
    membership: (N, P) array to smooth -- e.g. classify_structure's own
      'membership' output.
    phase_labels: column order, same convention as classify_structure's.
    include_self: if True (default), each atom's own pre-smoothing value
      is itself averaged in each pass; if False, pure neighbor consensus.
    uncertain_threshold: same meaning as classify_structure's own --
      applied to the FINAL (post-smoothing) top_membership.

    Returns a dict with the same shape as classify_structure's own:
    'membership' (smoothed, row-normalized), 'top_phase',
    'top_phase_or_uncertain', 'confidence', 'top_membership'.
    """
    neighbor_indices = fp['neighbor_indices']
    n = membership.shape[0]
    current = membership.copy()

    for _ in range(n_iterations):
        next_membership = np.empty_like(current)
        for i in range(n):
            idxs = ([i] + neighbor_indices[i]) if include_self else (neighbor_indices[i] or [i])
            next_membership[i] = current[idxs].mean(axis=0)
        current = next_membership

    row_sums = current.sum(axis=1, keepdims=True)
    current = current / row_sums

    top_phase, confidence, top_membership, top_phase_or_uncertain = _top_phase_and_confidence(
        current, phase_labels, uncertain_threshold)
    return {
        'membership': current,
        'top_phase': top_phase,
        'top_phase_or_uncertain': top_phase_or_uncertain,
        'confidence': confidence,
        'top_membership': top_membership,
    }


def apply_composite_labels(top_phase_or_uncertain, distances, phase_labels, composite_pairs):
    """
    composite_pairs: output of local_environment_library.discover_
      composite_pairs (or an explicit override dict with the same shape:
      {(phase_a, phase_b) sorted tuple: {'label': str,
      'mixed_margin_threshold': float}}).

    For each atom not already labeled 'Uncertain', finds its two nearest
    phases by RAW distance (equivalent to its top-2 phases by membership,
    since membership is a monotonically decreasing function of distance --
    just computed directly here to avoid re-deriving it, and to make the
    raw-distance-gap calculation below explicit). If that pair matches a
    key in composite_pairs AND the raw distance gap between them is at or
    below that pair's own mixed_margin_threshold, relabels the atom with
    the composite label instead of its single top phase. Atoms already
    'Uncertain' are left alone -- "far from everything" and "close between
    two specific things" are different failure modes, and the former
    takes priority.
    """
    idx_sorted = np.argsort(distances, axis=1)   # ascending: nearest phase first
    nearest_idx = idx_sorted[:, 0]
    second_idx = idx_sorted[:, 1]
    nearest = np.array([phase_labels[i] for i in nearest_idx])
    second = np.array([phase_labels[i] for i in second_idx])
    rows = np.arange(len(distances))
    gap = distances[rows, second_idx] - distances[rows, nearest_idx]

    out = top_phase_or_uncertain.copy()
    not_uncertain = out != UNCERTAIN_LABEL
    for (a, b), info in composite_pairs.items():
        pair_mask = ((nearest == a) & (second == b)) | ((nearest == b) & (second == a))
        mixed_mask = pair_mask & not_uncertain & (gap <= info['mixed_margin_threshold'])
        out = np.where(mixed_mask, info['label'], out)
    return out
