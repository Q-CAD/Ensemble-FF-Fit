"""
Per-atom ACE-descriptor fingerprinting for the local-environment/phase
classifier (`local_environment_library.py`/`local_environment_classify.py`).

Scope note (2026-11-23): an earlier, Voronoi-topology-only fingerprint
(coordination number + Voronoi index + species composition + neighbor-
angle histogram, no raw bond length) was tried first and worked, but was
abandoned as the CLASSIFICATION feature source once ACE B-basis
projections were available -- it lacks genuine many-body/angular
correlation and was confirmed (on a real Pd-Se system) to under-
discriminate environments that differ in correlated 3D arrangement but
share similar coordination/composition statistics. This module therefore
exposes exactly ONE public fingerprinting function, `compute_ace_
fingerprints`, not a pluggable choice of backends.

That said, `compute_ace_fingerprints` still DEPENDS on Voronoi-adjacency
internally (`_compute_voronoi_topology`, below) -- it needs a real
neighbor list for two things ACE projections alone don't provide: mapping
pyace's internal integer species-type back to element symbols, and the
`neighbor_indices` that `local_environment_classify.smooth_membership_by_
neighbors` uses for neighbor-shell smoothing. So `ovito` remains a real,
required dependency of this module (the `local_env` extra), even though
Voronoi-derived FEATURES (angle histogram, composition fractions) are no
longer part of the classification fingerprint itself.
"""
import numpy as np

MAX_VORONOI_ORDER = 10
RELATIVE_FACE_THRESHOLD = 0.02   # drop small/noise Voronoi faces (thermal rattling)


def _compute_voronoi_topology(atoms, relative_face_threshold=RELATIVE_FACE_THRESHOLD):
    """
    Private. Returns only what compute_ace_fingerprints needs from a
    Voronoi tessellation: per-atom 'species', 'coordination', and
    'neighbor_indices' (list of length N, each a list of that atom's
    Voronoi-adjacent neighbor indices). Deliberately does NOT compute or
    return the angle histogram / same-other-species-fraction features
    that the earlier Voronoi-fingerprint classification path used -- see
    this module's own docstring for why those were dropped as a
    classification feature source.

    Lazily imports ovito (the `local_env` extra) -- not needed anywhere
    else in Ensemble-FF-Fit, so importing at module scope would force the
    dependency on every caller of this file, not just this function.
    """
    try:
        from ovito.io.ase import ase_to_ovito
        from ovito.pipeline import Pipeline, StaticSource
        from ovito.modifiers import VoronoiAnalysisModifier
    except ImportError as e:
        raise ImportError(
            "Could not import ovito ('from ovito... import ...' failed). The ACE "
            "local-environment classifier needs ovito's Voronoi tessellation internally "
            "for neighbor-adjacency (species mapping, neighbor-shell smoothing) even "
            "though ACE B-basis projections, not Voronoi features, are the classification "
            "signal. Install it via the `local_env` extra: pip install -e \".[local_env]\" "
            "(combine with the `ace` extra: pip install -e \".[ace,local_env]\")."
        ) from e

    import ase.data

    symbols = atoms.get_chemical_symbols()

    data = ase_to_ovito(atoms)
    for t in data.particles_.particle_types_.types:
        Z = ase.data.atomic_numbers[t.name]
        t.radius = float(ase.data.covalent_radii[Z])

    pipeline = Pipeline(source=StaticSource(data=data))
    pipeline.modifiers.append(VoronoiAnalysisModifier(
        use_radii=True, generate_bonds=True, compute_indices=False,
        relative_face_threshold=relative_face_threshold,
    ))
    out = pipeline.compute()

    coordination = np.asarray(out.particles['Coordination'][...])
    topology = np.asarray(out.particles.bonds['Topology'][...])

    n = len(atoms)
    neighbor_indices = [[] for _ in range(n)]
    for a, b in topology:
        neighbor_indices[a].append(b)
        neighbor_indices[b].append(a)

    return {
        'species': np.array(symbols),
        'coordination': coordination,
        'neighbor_indices': neighbor_indices,
    }


def _ensure_full_periodicity_for_ace(atoms, cutoff, padding_margin=1.0):
    """
    pyace's aseatoms_to_atomicenvironment only accepts a FULLY periodic or
    FULLY non-periodic cell, not mixed (e.g. periodic in-plane, vacuum
    along z, as in a slab/interface cell). Rather than reject a mixed
    cell, treat the non-periodic axis/axes as periodic too, but only
    after confirming the real wrap-around vacuum gap along that axis is
    at least `cutoff` wide -- so no atom ever sees a spurious periodic
    image of the opposite surface within cutoff range. If the real gap is
    narrower than that (confirmed to happen mid-trajectory even when a
    single checked frame passes, since a slab's z-extent fluctuates under
    thermal motion), the non-periodic axis is PADDED (lattice vector
    extended, atom Cartesian positions left untouched) until the gap
    comfortably exceeds the cutoff, rather than raising.

    Returns the SAME atoms object unchanged if already fully periodic or
    fully non-periodic; a periodicity-patched COPY otherwise (never
    mutates the caller's atoms). Frames that were already safe come back
    bit-for-bit identical (no padding applied).
    """
    pbc = atoms.get_pbc()
    if all(pbc) or not any(pbc):
        return atoms
    non_periodic_axes = [i for i, p in enumerate(pbc) if not p]
    atoms2 = atoms.copy()
    scaled = atoms2.get_scaled_positions(wrap=False)
    cell = np.array(atoms2.get_cell())
    for ax in non_periodic_axes:
        frac = scaled[:, ax]
        axis_length = np.linalg.norm(cell[ax])
        gap_length = (1.0 - (frac.max() - frac.min())) * axis_length
        if gap_length < cutoff:
            occupied_length = (frac.max() - frac.min()) * axis_length
            new_axis_length = occupied_length + cutoff + padding_margin
            cell[ax] = cell[ax] * (new_axis_length / axis_length)
    atoms2.set_cell(cell, scale_atoms=False)
    atoms2.set_pbc(True)
    return atoms2


def load_ace_basis(basis_path):
    """
    Loads a fitted ACE potential's B-basis configuration for use with
    compute_ace_fingerprints. `basis_path` is a pyace-format FF_*.yaml
    (e.g. a MatEnsemble-produced `FF/generation_N/0/FF_0.yaml`).

    Which basis/generation this points at is itself a real, documented
    tunable of the resulting classification -- see local_environment_
    classify.py's own module docstring for why (basis choice was shown,
    on a real system, to materially shift phase-assignment outcomes, not
    just fitting/validation RMSE).

    Lazily imports pyace (the `ace` extra) -- matching this project's own
    established convention (ace_fit.py/ace_ase.py import pyace lazily
    inside the function that needs it, not at module scope, and without a
    dedicated guard-wrapper function).
    """
    from pyace import BBasisConfiguration, ACEBBasisSet
    return ACEBBasisSet(BBasisConfiguration(basis_path))


def compute_ace_fingerprints(atoms, bset, relative_face_threshold=RELATIVE_FACE_THRESHOLD):
    """
    Per-atom ACE B-basis PROJECTION vectors -- the actual descriptor the
    fitted potential's own energy is linearly built from
    (E_atom = sum_k c_k * projection_k) -- as the classification feature
    vector, under key 'features'. Chemistry-aware by construction (radial
    basis functions are parameterized per central/neighbor species pair):
    confirmed empirically on a real system by swapping one neighbor's
    species at fixed position and observing the central atom's full
    projection vector change substantially (not just a small perturbation).

    atoms: an ASE Atoms object (any periodicity -- mixed periodic/vacuum
      cells are handled via _ensure_full_periodicity_for_ace).
    bset: an ACEBBasisSet, e.g. from load_ace_basis(basis_path).

    Returns a dict with per-atom arrays (all length len(atoms)):
      'species' (array of str), 'coordination' (int, Voronoi-adjacency-
      derived), 'neighbor_indices' (list of length N, each atom's Voronoi-
      adjacent neighbor indices -- used by local_environment_classify's
      neighbor-shell smoothing), 'features' (N x n_basis ACE projections
      -- what classification actually operates on).

    Uses pyace.activelearning.compute_B_projections (pyace's own
    documented active-learning descriptor-extraction route). Runs in well
    under a second per ~3000-atom structure on CPU alone -- no GPU/
    TensorFlow needed.
    """
    from ase import Atoms as ASEAtoms
    from pyace.activelearning import compute_B_projections

    fp = _compute_voronoi_topology(atoms, relative_face_threshold)
    symbols = fp['species']
    unique_symbols = sorted(set(symbols))

    # Map pyace's own integer species_type -> chemical symbol EMPIRICALLY
    # (not assumed from a specific bset attribute name): a lone-atom probe
    # structure of a given symbol gets a (1, n_basis) array under exactly
    # one species_type key (every OTHER species_type key still appears,
    # with a (0, n_basis) array -- the returned dict always covers every
    # species the basis itself knows about, not just what's present).
    species_type_to_symbol = {}
    for sym in unique_symbols:
        probe = ASEAtoms(sym, positions=[[0, 0, 0]], cell=[20, 20, 20], pbc=True)
        probe_proj = compute_B_projections(bset, [probe])
        (species_type,) = [k for k, v in probe_proj.items() if v.shape[0] == 1]
        species_type_to_symbol[species_type] = sym
    symbol_to_species_type = {v: k for k, v in species_type_to_symbol.items()}

    atoms_for_ace = _ensure_full_periodicity_for_ace(atoms, bset.cutoffmax)
    proj = compute_B_projections(bset, [atoms_for_ace])
    n_basis = next(iter(proj.values())).shape[1]
    n = len(atoms)
    features = np.zeros((n, n_basis), dtype=float)
    # Within each species_type's own sub-array, rows appear in the SAME
    # relative order atoms of that species occur in the original atom
    # list -- a simple per-species running cursor re-assembles the
    # original atom ordering (confirmed directly on a real system).
    cursor = {species_type: 0 for species_type in proj}
    for i, sym in enumerate(symbols):
        species_type = symbol_to_species_type[sym]
        row = cursor[species_type]
        features[i] = proj[species_type][row]
        cursor[species_type] += 1

    fp_ace = dict(fp)
    fp_ace['features'] = features
    return fp_ace


def _feature_matrix(fp):
    """Returns the (N, D) ACE-projection feature array a compute_ace_
    fingerprints dict carries under 'features'. Every caller (library-
    building, classification) goes through this one accessor."""
    return fp['features']
