"""DSL strings -> padded numpy arrays for the site-set model.

v1 uses no free coordinates: each site is its element and Wyckoff position,
and each crystal adds its space group and lattice.

Elements are described by their place in the periodic table (group, period,
and position in the f-block), so Na and K share their group from the start.
Index 0 is padding in every integer array, and padded sites have
multiplicity 0, which gives them zero weight in the model.
"""

import math
import string
from functools import lru_cache

import numpy as np
from crystal_dsl import parse
from crystal_dsl.decode import full_lattice
from pymatgen.core import Element
from pyxtal.symmetry import Group

# a..z, then "A" (space group 47 runs past z)
WYCKOFF_LETTERS = string.ascii_lowercase + "A"
N_GROUPS, N_PERIODS, N_FBLOCK = 18, 7, 14
LATTICE_FEATURES = ("log_a", "log_b", "log_c", "cos_alpha", "cos_beta", "cos_gamma",
                    "log_volume_per_atom")


@lru_cache(maxsize=None)
def element_indices(symbol):
    """(group 1-18, period 1-7, f-block position 1-14 or 0).

    pymatgen puts every lanthanide in group 3, period 6, so without the
    f-block position La, Ce, Nd... would all look the same.
    """
    el = Element(symbol)
    fblock = 0
    if el.block == "f":
        fblock = el.Z - 56 if el.Z < 89 else el.Z - 88  # La/Ac -> 1
    return el.group, el.row, fblock


@lru_cache(maxsize=None)
def _lattice_type(sg):
    return Group(sg).lattice_type


def _crystal_features(text):
    crystal = parse(text)
    sites = []
    for element, label, _free in crystal["sites"]:  # v1 ignores free coords
        group, period, fblock = element_indices(element)
        sites.append((group, period, fblock, WYCKOFF_LETTERS.index(label[-1]) + 1, int(label[:-1])))

    lattice = full_lattice(dict(crystal["lattice"]), _lattice_type(crystal["sg"]))
    n_atoms = sum(site[-1] for site in sites)
    lattice_row = [
        *(math.log(x) for x in lattice.abc),
        *(math.cos(math.radians(x)) for x in lattice.angles),
        math.log(lattice.volume / n_atoms),
    ]
    return crystal["sg"], lattice_row, sites


def featurize(dsl_strings):
    """List of DSL strings -> dict of arrays.

    Per site, shape (n, max_sites): group, period, fblock, letter (int),
    multiplicity (float, 0 = padding).
    Per crystal: sg (n,), lattice (n, len(LATTICE_FEATURES)).
    """
    crystals = [_crystal_features(s) for s in dsl_strings]
    n, max_sites = len(crystals), max(len(sites) for _, _, sites in crystals)

    out = {key: np.zeros((n, max_sites), dtype=np.int64)
           for key in ("group", "period", "fblock", "letter")}
    out["multiplicity"] = np.zeros((n, max_sites), dtype=np.float32)
    out["sg"] = np.array([sg for sg, _, _ in crystals], dtype=np.int64)
    out["lattice"] = np.array([lat for _, lat, _ in crystals], dtype=np.float32)

    for i, (_, _, sites) in enumerate(crystals):
        for j, (group, period, fblock, letter, mult) in enumerate(sites):
            out["group"][i, j] = group
            out["period"][i, j] = period
            out["fblock"][i, j] = fblock
            out["letter"][i, j] = letter
            out["multiplicity"][i, j] = mult
    return out
