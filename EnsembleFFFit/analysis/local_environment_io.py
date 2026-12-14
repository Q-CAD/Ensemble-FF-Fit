"""
Output helpers for the ACE-based local-environment/phase classifier:
a colored per-atom trajectory (extxyz, viewable directly in OVITO), a
per-frame phase-fraction CSV, and a fraction-over-time plot.
"""
import csv
import os

import numpy as np

# Fixed categorical color order (first 5 slots of the dataviz skill's
# default validated theme), assigned to phase_labels in their own fixed
# alphabetical sort order -- never re-cycled or reassigned once a phase's
# color is picked. 'Uncertain' is a status/non-assignment bucket, not a
# 6th identity category -- neutral gray, so it never visually competes
# with the real phases. Composite/"mixed" labels (see local_environment_
# library.discover_composite_pairs) get the midpoint RGB blend of their
# two parent phases' colors -- a SECONDARY encoding, paired with a
# distinct text label (never color-alone), not expected to individually
# pass a categorical color-vision-deficiency separation check the way the
# real phase colors are.
PHASE_CATEGORICAL_COLORS_HEX = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#6a4fa3', '#b85c3f', '#2f8f7a']
UNCERTAIN_COLOR_HEX = '#8a8a8a'


def _hex_to_rgb(h):
    h = h.lstrip('#')
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def build_color_map(phase_labels, composite_labels=()):
    """
    phase_labels: the real phase labels (any order -- sorted internally so
      color assignment is reproducible regardless of caller ordering).
    composite_labels: iterable of (label, parent_a, parent_b) triples --
      each composite label's color is the midpoint RGB blend of its two
      parents' already-assigned colors.

    Returns {label: (r, g, b)} covering every real phase, UNCERTAIN_LABEL,
    and every composite label passed in. Raises if more real phases are
    passed than PHASE_CATEGORICAL_COLORS_HEX has slots -- rather than
    silently cycling colors (which would violate the one real non-
    negotiable of categorical color assignment: never reuse/cycle hues).
    """
    from .local_environment_classify import UNCERTAIN_LABEL

    sorted_labels = sorted(phase_labels)
    if len(sorted_labels) > len(PHASE_CATEGORICAL_COLORS_HEX):
        raise ValueError(
            f"{len(sorted_labels)} phases need distinct categorical colors but only "
            f"{len(PHASE_CATEGORICAL_COLORS_HEX)} are defined -- add more hex colors to "
            "PHASE_CATEGORICAL_COLORS_HEX (and re-validate them, e.g. via the dataviz "
            "skill's validate_palette.js) rather than cycling existing ones."
        )
    color_map = {label: _hex_to_rgb(hexcolor)
                 for label, hexcolor in zip(sorted_labels, PHASE_CATEGORICAL_COLORS_HEX)}
    color_map[UNCERTAIN_LABEL] = _hex_to_rgb(UNCERTAIN_COLOR_HEX)
    for label, parent_a, parent_b in composite_labels:
        ca, cb = color_map[parent_a], color_map[parent_b]
        color_map[label] = tuple((x + y) / 2 for x, y in zip(ca, cb))
    return color_map


def labels_to_rgb_array(labels, color_map):
    """
    Maps a per-atom label array to an (N, 3) float RGB array (0-1 range,
    matplotlib-style). Write this under the literal property name 'Color'
    (ase: atoms.new_array('Color', ...)) when writing extxyz -- OVITO
    recognizes a per-particle property named exactly 'Color' (3 floats)
    natively and renders it immediately on load, with no Color Coding/
    Color by Type modifier setup required.
    """
    return np.array([color_map[label] for label in labels], dtype=float)


def write_colored_trajectory(atoms_list, label_arrays_per_frame, color_map, out_path,
                              extra_arrays_per_frame=None):
    """
    atoms_list: list of ASE Atoms, one per frame.
    label_arrays_per_frame: list of per-atom label arrays (same length as
      atoms_list), used for the baked-in 'Color' property.
    color_map: from build_color_map.
    extra_arrays_per_frame: optional list (same length as atoms_list) of
      {array_name: per-atom array} dicts -- additional per-atom properties
      to write alongside 'Color' (e.g. raw membership columns, confidence).
    """
    import ase.io

    out_frames = []
    for i, atoms in enumerate(atoms_list):
        a = atoms.copy()
        labels = label_arrays_per_frame[i]
        if 'Color' in a.arrays:
            del a.arrays['Color']
        a.new_array('Color', labels_to_rgb_array(labels, color_map))
        if extra_arrays_per_frame is not None:
            for name, values in extra_arrays_per_frame[i].items():
                if name in a.arrays:
                    del a.arrays[name]
                a.new_array(name, np.asarray(values))
        out_frames.append(a)

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    ase.io.write(out_path, out_frames, format='extxyz')
    return out_path


def write_timeseries_csv(rows, out_path):
    """rows: list of flat dicts, one per frame, all sharing the same keys
    (e.g. {'frame':, 'time_ps':, 'frac_Pd3Se10':, ...}). Same csv.
    DictWriter/os.makedirs convention as structural_stability_checker.py's
    own CSV output."""
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def plot_timeseries_fractions(rows, time_key, fraction_keys, out_path, colors=None,
                               title=None, ylabel='Fraction of atoms'):
    """
    rows: list of flat dicts (e.g. from write_timeseries_csv's own input).
    fraction_keys: which row keys to plot as lines over time (e.g.
      ['frac_Pd3Se10', 'frac_Uncertain', 'frac_Pd2Se3 (PdSe2_hex_vdW)']).
    colors: optional {fraction_key: hex_color} -- defaults to a plain
      sequential assignment if omitted (callers plotting REAL phase
      fractions should supply their own color_map-derived colors to stay
      consistent with write_colored_trajectory's own palette).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    times = [r[time_key] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, key in enumerate(fraction_keys):
        color = colors[key] if colors and key in colors else None
        ax.plot(times, [r[key] for r in rows], linewidth=2, label=key, color=color)
    ax.set_xlabel(time_key)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.2)
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return out_path
