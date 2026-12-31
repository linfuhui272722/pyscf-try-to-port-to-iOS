"""Quantum-chemistry engine built on top of PySCF.

The module is written so that it can be imported in three different places:

* on a normal desktop / CI machine, for testing,
* inside the embedded CPython interpreter shipped with the iOS app,
* from the command line (``python -m pyscf_mobile.engine``), which is how the
  Swift layer drives it when the in-process bridge is not used.

All public entry points return plain JSON-serialisable dictionaries so that the
Swift bridge only ever has to deal with ``Codable`` structs.
"""

from __future__ import annotations

from . import spectroscopy as spectroscopy_module

import contextlib
import importlib
import io
from collections import OrderedDict
import os
import sys
import time
import traceback
from typing import Any, Iterable

from .builder import cleanup_molecule as run_cleanup_molecule
from . import core_orbitals, e2 as e2_module, ezreson as ezreson_module, geometry, localized_orbitals, natural_orbitals, orbital_localization, orbital_surface, periodic
from .diaglog import crash_probe, get_logger

# --------------------------------------------------------------------------
# Optional PySCF import.  Keeping the import lazy lets the UI start up and show
# a helpful message on builds where the native extensions are missing.
# --------------------------------------------------------------------------

_PYSCF_ERROR: str | None = None
_PYSCF_TRACEBACK: str | None = None
try:
    import numpy as np
    import pyscf
    from pyscf import cc, dft, gto, mp, scf

    # The periodic module tree.  Imported alongside the molecular one because a
    # request may ask for either, and a build that has one without the other
    # should fail here rather than midway through a cell calculation.
    from pyscf.pbc import dft as pbc_dft
    from pyscf.pbc import gto as pbc_gto
    from pyscf.pbc import scf as pbc_scf
except Exception as exc:
    _PYSCF_ERROR = f"{type(exc).__name__}: {exc}"
    _PYSCF_TRACEBACK = traceback.format_exc()
    np = None  # type: ignore[assignment]
    pyscf = None  # type: ignore[assignment]
    pbc_gto = None  # type: ignore[assignment]
    pbc_scf = None  # type: ignore[assignment]
    pbc_dft = None  # type: ignore[assignment]


class EngineUnavailable(RuntimeError):
    """Raised when the PySCF native stack could not be loaded."""


def _require_pyscf() -> None:
    if pyscf is None:
        raise EngineUnavailable(
            "PySCF is not available in this interpreter"
            + (f" ({_PYSCF_ERROR})" if _PYSCF_ERROR else "")
        )


# --------------------------------------------------------------------------
# Basis sets and presets offered by the GUI
# --------------------------------------------------------------------------

BASIS_SETS = (
    "sto-3g",
    "3-21g",
    "6-31g",
    "6-31g*",
    "6-31g**",
    "6-311g",
    "6-311g**",
    "cc-pvdz",
    "cc-pvtz",
    "def2-svp",
    "def2-tzvp",
)

# Gaussian basis sets paired with GTH pseudopotentials for periodic cells.
PERIODIC_BASIS_SETS = (
    "gth-szv",
    "gth-dzvp",
    "gth-tzvp",
)

# Number of basis functions below which a density-fitted mean field is *slower*
# than an exact one, measured on the alkanes in 6-31G: the auxiliary basis
# build and its three-centre integrals are a fixed cost that an exact
# four-centre Fock build does not pay until the matrix products grow.  Methane
# (13 functions) runs 6x slower with DF; ethane (26) is already 1.4x faster, so
# the crossover sits between them and the threshold is set below it.
#
# This matters for the geometry optimiser specifically.  A relaxation of a small
# molecule takes a handful of milliseconds per step, so choosing DF there turns
# a 300 ms optimisation into a 2 s one - the opposite of the intent.
DENSITY_FIT_MIN_BASIS = 24

FUNCTIONALS = (
    "lda",
    "pbe",
    "pbesol",
    "b3lyp",
    "b3pw91",
    "pbe0",
    "m06l",
    "wb97x",
    "wb97x-d",
    "tpss",
    "scan",
    "r2scan",
)

METHODS = ("RHF", "UHF", "ROHF", "RKS", "UKS", "MP2", "CCSD")

# Ceiling handed to PySCF for sizing its integral and DFT grid buffers, in MB.
# PySCF's own default is 2000, which assumes a desktop. The grid loop adapts by
# using smaller blocks, so a higher value buys speed and costs memory rather than
# changing the result.
#
# 3072 is usable only because the app carries
# com.apple.developer.kernel.increased-memory-limit (ios/PySCF.entitlements). The
# default jetsam ceiling on a tablet is well below this, so without the
# entitlement a calculation large enough to reach 3072 MB is killed silently
# before it can finish. On a device that ignores the entitlement, treat this as
# an upper bound the OS will not honour rather than a figure that is actually
# available.
DEFAULT_MAX_MEMORY_MB = 3072

# Runtime OpenMP thread count.  ``None`` leaves the runtime's own choice alone,
# which is what the app does until the user picks a number.  The value is set
# through PySCF's own helper rather than ``OMP_NUM_THREADS``: the runtime reads
# that variable once, when it initialises, so exporting it afterwards has no
# effect on a process that is already running.
_THREADS: int | None = None

# Upper bound for the picker.  The runtime accepts any positive integer, but
# past the core count the extra workers only add scheduling overhead, and a
# mistyped value should not be able to ask for thousands of threads.
MAX_THREADS = 64

# CODATA Bohr radius in Angstrom.  PySCF's coordinate and gradient units are
# Bohr, so the optimiser converts at its boundaries.
_BOHR_TO_ANGSTROM = 0.52917721092

_PRESET_ATOMS: dict[str, str] = {
    "water": "O 0 0 0; H 0 0 0.9584; H 0 0.9267 -0.2421",
    "methane": (
        "C 0 0 0; H 0.6286 0.6286 0.6286; H -0.6286 -0.6286 0.6286; "
        "H -0.6286 0.6286 -0.6286; H 0.6286 -0.6286 -0.6286"
    ),
    "ammonia": (
        "N 0 0 0; H 0.9391 0 0.3816; H -0.4696 0.8133 0.3816; "
        "H -0.4696 -0.8133 0.3816"
    ),
    "hydrogen": "H 0 0 0; H 0 0 0.7414",
    "hydrogen_fluoride": "H 0 0 0; F 0 0 0.9171",
    # Regular hexagon, C-C 1.3965 A and C-H 1.0828 A.
    "benzene": (
        "C 1.3965 0 0; C 0.69825 1.2095 0; C -0.69825 1.2095 0; "
        "C -1.3965 0 0; C -0.69825 -1.2095 0; C 0.69825 -1.2095 0; "
        "H 2.4793 0 0; H 1.23965 2.1472 0; H -1.23965 2.1472 0; "
        "H -2.4793 0 0; H -1.23965 -2.1472 0; H 1.23965 -2.1472 0"
    ),
    "oxygen": "O 0 0 0; O 0 0 1.2075",
    "nitrogen": "N 0 0 0; N 0 0 1.0977",
    "carbon_dioxide": "C 0 0 0; O 0 0 1.16; O 0 0 -1.16",
    "ethanol": (
        "C -1.2 0.2 0; C 0.1 -0.5 0; O 1.2 0.4 0; "
        "H -2.0 0.5 0.6; H -1.3 0.8 -0.8; H -1.3 -0.7 -0.4; "
        "H 0.2 -1.1 0.8; H 0.2 -1.1 -0.8; H 1.9 0.0 0.3"
    ),
}


def presets() -> list[dict]:
    return [
        {
            "id": key,
            "name": key.replace("_", " ").title(),
            "atoms": value,
            "formula": geometry.formula(geometry.parse_atom_spec(value)),
        }
        for key, value in _PRESET_ATOMS.items()
    ]


def diagnostics() -> dict:
    """Describe the interpreter the engine is actually running in.

    Used on device: the iOS build cannot be reproduced on the host, because the
    extension modules are arm64-iOS and will not load there, so this reports what
    the embedded interpreter sees — paths, platform, and a fresh import attempt
    for each dependency — rather than making the caller guess.
    """
    import platform
    import sysconfig

    report: dict[str, Any] = {
        "ok": True,
        "python": sys.version,
        "platform": sys.platform,
        "executable": sys.executable,
        "prefix": sys.prefix,
        "home": os.environ.get("PYTHONHOME"),
        "cwd": os.getcwd(),
        "sysPath": [p for p in sys.path if p],
        "extSuffix": sysconfig.get_config_var("EXT_SUFFIX"),
        "soabi": sysconfig.get_config_var("SOABI"),
        "frozen": getattr(sys, "frozen", False),
        "pyscfError": _PYSCF_ERROR,
        "pyscfTraceback": _PYSCF_TRACEBACK,
    }

    imports: dict[str, Any] = {}
    for name in ("numpy", "scipy", "h5py", "pyscf", "pyscf.lib", "pyscf_mobile.vendor"):
        try:
            module = importlib.import_module(name)
            imports[name] = {
                "ok": True,
                "file": getattr(module, "__file__", None),
                "version": getattr(module, "__version__", None),
            }
        except Exception as exc:
            imports[name] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
    report["imports"] = imports

    # The runtime directories the app staged, and whether they are readable.
    report["paths"] = {}
    for label, path in _runtime_paths().items():
        entry: dict[str, Any] = {"path": path, "exists": os.path.isdir(path)}
        if entry["exists"]:
            try:
                entry["entries"] = sorted(os.listdir(path))[:40]
            except Exception as exc:
                entry["error"] = str(exc)
        report["paths"][label] = entry

    return report


def _runtime_paths() -> dict[str, str]:
    """Locations the packaging script populates, for the diagnostics report."""
    candidates = {
        "pythonHome": os.environ.get("PYTHONHOME"),
    }
    here = os.path.dirname(os.path.abspath(__file__))
    candidates["enginePackage"] = here
    candidates["sitePackages"] = os.path.dirname(here)
    for name in ("numpy", "pyscf", "scipy", "h5py"):
        try:
            module = importlib.import_module(name)
            candidates[name] = os.path.dirname(getattr(module, "__file__", "") or "")
        except Exception:
            candidates[name] = os.path.join(candidates["sitePackages"], name)
    return {k: v for k, v in candidates.items() if v}


def num_threads(n: int | None = None) -> dict:
    """Read or set the OpenMP thread count for subsequent calculations.

    Called with no argument, reports the current setting. Called with ``n``,
    applies it immediately through ``pyscf.lib.num_threads``, which calls
    ``omp_set_num_threads`` — the runtime picks the value up on the next
    parallel region, so a calculation already running is unaffected but the next
    one uses the new count.

    ``n = 0`` means "let the runtime decide" and restores the default, which is
    one thread per available core. This is a distinct state from any particular
    number, so it is reported separately rather than being collapsed into the
    core count.
    """
    _require_pyscf()
    from pyscf import lib as _lib

    global _THREADS
    if n is not None:
        requested = int(n)
        if requested < 0:
            raise ValueError("thread count cannot be negative")
        if requested > MAX_THREADS:
            raise ValueError(f"thread count cannot exceed {MAX_THREADS}")
        if requested == 0:
            _THREADS = None
            # Restoring the default means one thread per core. It cannot be read
            # back from the runtime: ``num_threads()`` reports whatever was set
            # last, so after an override it returns the override. The core count
            # is the value the runtime would have chosen on its own.
            applied = int(_lib.num_threads(os.cpu_count() or 1))
        else:
            _THREADS = requested
            applied = int(_lib.num_threads(requested))
        get_logger().write(
            f"threads: requested={requested} applied={applied} cores={os.cpu_count()}",
            tag="threads",
        )

    return {
        "ok": True,
        "threads": int(_lib.num_threads()),
        "override": _THREADS,
        "maxThreads": MAX_THREADS,
        "cores": os.cpu_count(),
    }


def engine_status() -> dict:
    """Report whether the native PySCF stack loaded correctly."""
    if pyscf is None:
        return {
            "available": False,
            "error": _PYSCF_ERROR,
            "traceback": _PYSCF_TRACEBACK,
            "version": None,
        }
    libs: dict[str, Any] = {}
    from pyscf import lib as _lib

    # libomp is probed alongside the PySCF extensions because it is the one
    # dependency that is not built by PySCF's own CMake: if it failed to load,
    # every extension would fail too, and reporting it separately names the
    # cause instead of leaving three identical "not found" entries.
    for name in ("libcgto", "libdft", "libnp_helper", "libomp"):
        try:
            _lib.load_library(name)
            libs[name] = True
        except Exception as exc:  # pragma: no cover
            libs[name] = False
            libs[f"{name}_error"] = str(exc)

    # The thread count is reported because it is the only way to tell from the
    # device whether OpenMP actually took effect.  Nothing on the build host can
    # observe it: the runtime is linked and the symbols are present either way,
    # and a serial build reports 1 here.  A failure is not fatal, so it is
    # reported alongside rather than raised.
    threads: int | None = None
    threads_error: str | None = None
    try:
        threads = int(_lib.num_threads())
    except Exception as exc:  # pragma: no cover
        threads_error = f"{type(exc).__name__}: {exc}"

    return {
        "available": True,
        "error": None,
        "version": getattr(pyscf, "__version__", "unknown"),
        "numpy": getattr(np, "__version__", "unknown"),
        "libraries": libs,
        "threads": threads,
        "threadsError": threads_error,
        # The user's choice, kept separate from ``threads``: that is what the
        # runtime reports, which equals the override once one is set and the core
        # count otherwise. The UI needs the two apart to show "automatic" as a
        # state rather than as the number it happens to resolve to.
        "threadOverride": _THREADS,
        "maxThreads": MAX_THREADS,
        "cores": os.cpu_count(),
    }


# --------------------------------------------------------------------------
# Job execution
# --------------------------------------------------------------------------


def _coerce_atoms(spec: Any) -> list[dict]:
    if isinstance(spec, str):
        return geometry.parse_atom_spec(spec)
    if isinstance(spec, Iterable):
        atoms = []
        for item in spec:
            if isinstance(item, dict):
                if "element" not in item:
                    raise ValueError(f"atom dict needs an 'element' key: {item!r}")
                element = geometry.resolve(item["element"])
                atoms.append(
                    {
                        "element": element.symbol,
                        "z": element.z,
                        "xyz": [float(v) for v in item["xyz"]],
                    }
                )
            elif isinstance(item, (list, tuple)) and len(item) == 4:
                element = geometry.resolve(item[0])
                atoms.append(
                    {
                        "element": element.symbol,
                        "z": element.z,
                        "xyz": [float(v) for v in item[1:4]],
                    }
                )
            else:
                raise ValueError(f"cannot interpret atom {item!r}")
        if not atoms:
            raise ValueError("empty atom list")
        return atoms
    raise TypeError("atoms must be an XYZ string or a list of atoms")


def _build_cell(atoms: list[dict], basis: str, charge: int, spin: int, params: dict):
    """Build a periodic cell, or return ``None`` when the request is molecular.

    A cell differs from a molecule in three ways, and each has to be right or the
    number that comes out is not the number that was asked for:

    * it carries the lattice vectors, in Bohr;
    * it carries a *periodicity* — three for a crystal, two for a slab, one for a
      wire — which is not inferable from the lattice alone, since a slab and a
      crystal can share a matrix;
    * it carries a pseudopotential, without which PySCF refuses the basis.  Only
      hydrogen and helium can be described by the bare nuclear potential in a
      periodic cell; everything heavier has a cusp that the lattice sums cannot
      represent.

    The basis also has to be a periodic one.  PySCF's ``gth-szv`` and friends are
    Gaussian basis sets designed for cells, and asking for ``6-31g`` in a cell
    is a different (and much more expensive) calculation, so the periodic default
    is stated here rather than inherited from the molecular default.
    """
    lattice = periodic.lattice_from_params(params)
    if lattice is None:
        return None
    dimension = periodic.cell_dimensions(params)
    pseudo = periodic.pseudopotential_for(atoms, params.get("pseudo"))

    unit = str(params.get("unit", "Angstrom"))
    # ``periodic.lattice_from_params`` always returns lattice vectors in Bohr,
    # while PySCF applies ``cell.unit`` to BOTH ``cell.atom`` and ``cell.a``.
    # Setting ``cell.unit = "Angstrom"`` on a Bohr lattice silently scaled the
    # lattice by 1.8897x a second time. Convert atom coordinates to Bohr here
    # and always build the Cell in Bohr so atoms and lattice share one unit.
    coord_scale = 1.0 if unit.strip().lower().startswith("b") else periodic.ANGSTROM_TO_BOHR
    atom_block = [
        (a["element"], tuple(float(v) * coord_scale for v in a["xyz"]))
        for a in atoms
    ]
    _check_electrons(atoms, charge, spin)
    cell = pbc_gto.Cell()
    cell.atom = atom_block
    cell.a = lattice
    cell.basis = basis
    if pseudo:
        cell.pseudo = pseudo
    cell.dimension = int(dimension)
    cell.charge = int(charge)
    cell.spin = int(spin)
    cell.unit = "Bohr"
    cell.verbose = 0
    cell.output = None
    # The number of images summed over decides the accuracy of every lattice
    # integral.  PySCF's automatic figure is tuned for a crystal with a real
    # basis; with a vacuum gap, as in a slab, the cell is long and the default
    # over-sums.  ``precision`` is exposed so a caller can trade cost for it.
    if params.get("precision") is not None:
        cell.precision = float(params["precision"])
    cell.build()
    return cell


def _build_mol(atoms: list[dict], basis: str, charge: int, spin: int, unit: str = "Angstrom"):
    _require_pyscf()
    atom_block = [(a["element"], tuple(float(v) for v in a["xyz"])) for a in atoms]
    _check_electrons(atoms, charge, spin)
    return gto.M(
        atom=atom_block,
        basis=basis,
        charge=int(charge),
        spin=int(spin),
        unit=unit,
        verbose=0,
        output=None,
    )


def _check_electrons(atoms: list[dict], charge: int, spin: int) -> None:
    """Reject a charge/spin pair PySCF cannot satisfy, with a usable message.

    PySCF raises its own error here, but it says "electron number and spin are
    not consistent" without naming either number, and the two settings live in
    separate steppers in the UI, so the user has no obvious way to tell which
    one to change. Restating it with both values turns a puzzle into a fix.
    """
    electrons = sum(a["z"] for a in atoms) - int(charge)
    if electrons < 0:
        raise ValueError(
            f"charge {charge:+d} removes more electrons than the {len(atoms)} atoms provide"
        )
    if (electrons - int(spin)) % 2 != 0:
        # 2S = N_alpha - N_beta, and N_alpha + N_beta = N, so N and 2S must share
        # a parity: an even electron count admits only even spin values.
        # Suggest the neighbour that fixes the parity. Stepping down keeps the
        # suggestion small, which is what a user almost always wants, and stays
        # inside the range the stepper offers; stepping up is the fallback when
        # there is no room below.
        suggestion = spin - 1 if spin - 1 >= 0 else spin + 1
        raise ValueError(
            f"{electrons} electrons with 2S = {spin} is not a valid combination: "
            f"{electrons} and {spin} must have the same parity. "
            f"Use 2S = {suggestion} instead."
        )
    if int(spin) > electrons:
        raise ValueError(f"2S = {spin} needs more than the {electrons} available electrons")


def _homo_lumo(mo_energy, mo_occ):
    occupied = [e for e, o in zip(mo_energy, mo_occ) if o > 1e-6]
    virtual = [e for e, o in zip(mo_energy, mo_occ) if o <= 1e-6]
    homo = max(occupied) if occupied else None
    lumo = min(virtual) if virtual else None
    return homo, lumo


def _mulliken(mf, atoms: list[dict]) -> dict | None:
    try:
        _pop, charges = mf.mulliken_pop(verbose=0)
    except Exception:
        return None
    charges = np.asarray(charges, dtype=float)
    if charges.ndim == 0 or charges.shape[0] != len(atoms):
        return None
    spin_densities = None
    try:
        dm = np.asarray(mf.make_rdm1(), dtype=float)
        if dm.ndim == 3 and dm.shape[0] == 2:
            ovlp = np.asarray(mf.get_ovlp(), dtype=float)
            spin_ao = np.einsum("ij,ji->i", dm[0] - dm[1], ovlp)
            ranges = _ao_ranges(mf)
            spin_densities = [
                round(float(spin_ao[r[0]:r[1]].sum()), 6) for r in ranges
            ]
    except Exception:
        spin_densities = None
    per_atom = []
    for i, (a, c) in enumerate(zip(atoms, charges)):
        item: dict[str, Any] = {
            "index": i,
            "element": a["element"],
            "charge": round(float(c), 6),
        }
        if spin_densities is not None and i < len(spin_densities):
            item["spin"] = spin_densities[i]
        per_atom.append(item)
    totals: dict[str, float] = {}
    for entry in per_atom:
        totals[entry["element"]] = totals.get(entry["element"], 0.0) + entry["charge"]
    out: dict[str, Any] = {
        "perAtom": per_atom,
        "perElement": {k: round(v, 6) for k, v in sorted(totals.items())},
    }
    if spin_densities is not None:
        out["spinDensities"] = spin_densities
    return out


def _lowdin(mf, atoms: list[dict]) -> dict | None:
    try:
        dm = np.asarray(mf.make_rdm1(), dtype=float)
        if dm.ndim == 3:
            dm_tot = dm[0] + dm[1]
        elif dm.ndim == 2:
            dm_tot = dm
        else:
            return None
        ovlp = np.asarray(mf.get_ovlp(), dtype=float)
        eigvals, eigvecs = np.linalg.eigh(ovlp)
        eigvals = np.maximum(eigvals, 1e-12)
        s_half = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T
        pop_ao = np.diag(s_half @ dm_tot @ s_half)
        ranges = _ao_ranges(mf)
        atom_charges = mf.mol.atom_charges()
        per_atom = []
        for i, a in enumerate(atoms):
            pop_i = float(pop_ao[ranges[i][0]:ranges[i][1]].sum())
            chg_i = float(atom_charges[i]) - pop_i
            per_atom.append({
                "index": i,
                "element": a["element"],
                "charge": round(chg_i, 6),
            })
        return {"perAtom": per_atom}
    except Exception:
        return None


def _mayer_bond_orders(mf, atoms: list[dict]) -> dict | None:
    """Mayer bond orders, keyed to the bonds the geometry already perceives.

    Uses Mayer's 1986 spin-resolved definition,

        B_AB = sum_{mu in A} sum_{nu in B} [ (P^S S)_mu,nu (P^S S)_nu,mu
                                           + (P^A S)_mu,nu (P^A S)_nu,mu ]

    with P^S = P^alpha + P^beta and P^A = P^alpha - P^beta, which is the form
    that stays correct for open shells.  The commonly quoted closed-shell
    simplification, taking PS = (P^alpha + P^beta) S and dropping the spin part,
    is what most snippets show; for O2 it returns 1.50 against the correct 2.00,
    and for superoxide 1.00 against 1.50, so the spin term is not optional here.
    A restricted density has no spin part, and splitting it into equal alpha and
    beta halves reproduces the closed-shell formula exactly.

    Bond orders are only meaningful between atoms the geometry considers bonded,
    so the output is filtered to ``geometry.perceive_bonds``.  That also drops
    the diagonal terms and the 1,3 H...H contacts, which carry real but small
    population that would otherwise swamp the display.
    """
    try:
        dm = np.asarray(mf.make_rdm1(), dtype=float)
        overlap = np.asarray(mf.get_ovlp(), dtype=float)
    except Exception:
        return None
    if dm.ndim == 3:
        alpha, beta = dm[0], dm[1]
    elif dm.ndim == 2:
        alpha = beta = dm / 2.0
    else:
        return None

    spin_summed = (alpha + beta) @ overlap
    spin_diff = (alpha - beta) @ overlap
    # (PS)_mu,nu * (PS)_nu,mu for both spin channels, elementwise.
    population = spin_summed * spin_summed.T + spin_diff * spin_diff.T

    ranges = _ao_ranges(mf)
    bonds = []
    for i, j, _length in geometry.perceive_bonds(atoms):
        # Only the (mu in A, nu in B) block is needed: the (nu, mu) half of the
        # pair is its transpose, so summing one block covers both directions.
        block = population[ranges[i][0] : ranges[i][1], ranges[j][0] : ranges[j][1]]
        bonds.append(
            {
                "i": i,
                "j": j,
                "a": atoms[i]["element"],
                "b": atoms[j]["element"],
                "order": round(float(block.sum()), 6),
            }
        )

    n_atoms = len(atoms)
    matrix = [[0.0] * n_atoms for _ in range(n_atoms)]
    for i in range(n_atoms):
        r_i = ranges[i]
        for j in range(i + 1, n_atoms):
            r_j = ranges[j]
            val = float(population[r_i[0]:r_i[1], r_j[0]:r_j[1]].sum())
            rval = round(val, 6)
            matrix[i][j] = rval
            matrix[j][i] = rval
    for i in range(n_atoms):
        matrix[i][i] = round(sum(matrix[i][j] for j in range(n_atoms) if j != i), 6)

    return {
        "bonds": bonds,
        "matrix": matrix,
        "total": round(float(population.sum()), 6),
        # Mayer's sum rule: every B_AB over all atom pairs, diagonal included,
        # equals twice the electron count. A mismatch means the density or the
        # overlap is wrong, so the UI shows it as a self-check.
        "expectedTotal": 2 * int(mf.mol.nelectron),
    }


def _ao_ranges(mf) -> list[tuple[int, int]]:
    """AO index range [start, stop) belonging to each atom, cached on the mol."""
    ranges = getattr(mf.mol, "_mayer_ao_ranges", None)
    if ranges is None:
        ranges = [(int(s), int(e)) for _a, _b, s, e in mf.mol.aoslice_by_atom()]
        mf.mol._mayer_ao_ranges = ranges
    return ranges


def _dipole(mf) -> dict | None:
    try:
        moment = mf.dip_moment(verbose=0)
    except Exception:
        return None
    vec = np.asarray(moment, dtype=float).ravel()[:3]
    return {
        "vector": [round(float(v), 6) for v in vec],
        "magnitude": round(float(np.linalg.norm(vec)), 6),
    }


def _orbital_values(mf, atoms: list[dict], column: np.ndarray,
                    points_per_axis: int, padding: float) -> tuple[np.ndarray, list[float], list[float]]:
    """Evaluate one orbital's AO coefficients on a cubic grid.

    Shared by the cube and the surface so both sample the same box at the same
    spacing; a surface drawn against a differently-placed grid would not sit on
    the molecule it belongs to.
    """
    coords = geometry.atoms_to_coords(atoms)
    lo = coords.min(axis=0) - padding
    hi = coords.max(axis=0) + padding
    axes = [np.linspace(lo[i], hi[i], points_per_axis) for i in range(3)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    flat = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    # The grid is in ångström, the same frame as the atoms, but ``eval_gto``
    # reads its argument in Bohr.  Feeding it ångström stretches the orbital by
    # 1.8897 about the *global* origin, so the envelope is both too large and
    # displaced from its own nuclei -- on a molecule away from the origin the
    # two effects compound.
    #
    # Evaluated in slabs: ``eval_gto`` returns one row per grid point, so a
    # diffuse orbital's grown grid asks for a million-row x nao matrix at once,
    # which peaks near a gigabyte and is a silent jetsam kill on a phone.  A
    # slab of rows bounds that buffer at a few megabytes without changing the
    # values.
    flat = flat / _BOHR_TO_ANGSTROM
    values = np.empty(flat.shape[0], dtype=float)
    chunk = max(1, (1 << 20) // max(int(mf.mol.nao_nr()), 1))
    for start in range(0, flat.shape[0], chunk):
        block = mf.mol.eval_gto("GTOval", flat[start:start + chunk])
        values[start:start + chunk] = block @ column
    values = values.reshape(points_per_axis, points_per_axis, points_per_axis)
    origin = [float(lo[i]) for i in range(3)]
    step = [float((hi[i] - lo[i]) / (points_per_axis - 1)) for i in range(3)]
    return values, origin, step


#: How far past the atoms the sampling box may grow before it is left clipped.
#: A diffuse orbital's envelope can reach several ångström beyond the nuclei;
#: past this the box is large enough that the spacing has coarsened more than
#: the extra completeness is worth.
_MAX_PADDING = 14.0

#: Ceiling on the grid resolution the growth loop is allowed to ask for.  The
#: cost of a cube grid is cubic in this number, so it is what bounds the memory
#: and time the surface RPC can take on a phone: 64^3 samples a diffuse
#: orbital's grown box at a 0.11 A spacing for a ~300 MB peak, against 0.08 A
#: and ~850 MB unbounded.  A jetsam kill is silent, so the bound is on memory
#: rather than on resolution.
_MAX_POINTS_PER_AXIS = 64


def _fitted_orbital_values(mf, atoms: list[dict], column: np.ndarray,
                           points_per_axis: int, fraction: float,
                           padding: float = 1.6) -> tuple[np.ndarray, list[float], list[float], float, bool]:
    """Sample the orbital on a box large enough to contain its isosurface.

    A fixed padding clips a diffuse orbital.  The envelope then meets the box
    wall, and the marching step has to close the surface against that boundary:
    what is drawn is a shell that spans the whole box rather than a lobe, which
    reads on screen as the orbital filling the entire molecule.  The condition
    for a closed surface is that the field is below the isovalue everywhere on
    the six faces, so the box is grown until that holds.

    Growing the box also means growing the point count: holding
    ``points_per_axis`` fixed while the box widens coarsens the spacing, and a
    grid too coarse to resolve the orbital is the same wrong picture by another
    route -- the surface is then a blob whose size tracks the grid, not the
    orbital.  The point count is therefore scaled to keep the spacing at the
    fixed-padding value, up to ``_MAX_POINTS_PER_AXIS``.

    Returns ``(values, origin, step, peak, clipped)``.  ``clipped`` is True only
    when the box hit ``_MAX_PADDING`` while a face was still above the isovalue,
    which the caller reports rather than silently drawing a wrong shape.
    """
    # The spacing of the box that fits the atoms, which is what the resolution
    # should stay at as the box grows.
    span = float(np.ptp(geometry.atoms_to_coords(atoms), axis=0).max()) + 2.0 * padding
    target_step = span / max(points_per_axis - 1, 1)

    while True:
        width = float(np.ptp(geometry.atoms_to_coords(atoms), axis=0).max()) + 2.0 * padding
        points = min(int(np.ceil(width / target_step)) + 1, _MAX_POINTS_PER_AXIS)
        points = max(points, points_per_axis)
        values, origin, step = _orbital_values(mf, atoms, column, points, padding)
        peak = float(np.abs(values).max())
        if peak <= 0.0:
            return values, origin, step, peak, False
        level = fraction * peak
        faces = (values[0], values[-1], values[:, 0], values[:, -1],
                 values[:, :, 0], values[:, :, -1])
        if max(float(np.abs(face).max()) for face in faces) <= level:
            return values, origin, step, peak, False
        if padding >= _MAX_PADDING:
            return values, origin, step, peak, True
        padding = min(padding * 1.5, _MAX_PADDING)


def _fock_for_spin(mf, spin: int) -> np.ndarray:
    """The Fock matrix of one spin channel, for an unrestricted reference.

    ``get_fock()`` returns a single matrix for a restricted reference and either
    a stacked ``(2, nao, nao)`` array or a pair for an unrestricted one, so the
    channel has to be selected before the diagonal element is taken.
    """
    fock = mf.get_fock()
    if isinstance(fock, (tuple, list)):
        return np.asarray(fock[spin], dtype=float)
    stacked = np.asarray(fock, dtype=float)
    if stacked.ndim == 3:
        return stacked[spin]
    return stacked


def _localized_column(mf, atoms: list[dict], kind: str, index: int) -> tuple[np.ndarray, int]:
    """The AO coefficients of one localised occupied orbital, and its spin.

    The intrinsic methods return their orbitals as a block of occupied columns,
    so ``index`` picks one of them.  This is what gives the viewer the familiar
    picture for a localised orbital: the isosurface is built from the same
    coefficients the localisation optimised.

    The spin channel comes back with the column because an unrestricted
    reference has one Fock operator per spin, and the energy the panel reports
    is the diagonal Fock element, which has to be taken in the right one.

    The localisation itself is re-run here rather than carried in from the SCF
    payload.  It is a few sweeps over the occupied pairs, which is cheap next to
    the SCF that preceded it, and keeping the coefficients out of the payload
    keeps a normal run small.
    """
    block, _sweeps, _objective = orbital_localization.localize_coefficients(mf, method=kind)
    coefficients = np.asarray(block, dtype=float)
    if not 0 <= index < coefficients.shape[1]:
        raise ValueError(f"localised orbital index {index} outside 0..{coefficients.shape[1] - 1}")
    spins = orbital_localization.localized_orbital_spins(mf)
    spin = spins[index] if index < len(spins) else 0
    return coefficients[:, index], spin


def _density_values(mf, atoms: list[dict], points_per_axis: int,
                    padding: float) -> tuple[np.ndarray, list[float], list[float]]:
    """Evaluate the total electron density on a cubic grid in ångström.

    Shared by the density cube and the density surface so both sample the same
    box the same way.  ``rho(r) = sum_ij ao_i(r) D_ij ao_j(r)``, evaluated
    directly so the helper works for both RHF and UHF/UKS references without
    API-shape surprises.
    """
    coords = geometry.atoms_to_coords(atoms)
    lo = coords.min(axis=0) - padding
    hi = coords.max(axis=0) + padding
    axes = [np.linspace(lo[i], hi[i], points_per_axis) for i in range(3)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    flat = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    dm = np.asarray(mf.make_rdm1(), dtype=float)
    if dm.ndim == 3:  # unrestricted references carry alpha/beta blocks
        dm = dm[0] + dm[1]
    # Same Bohr/ångström conversion as ``_orbital_values``: the grid is in
    # ångström and ``eval_gto`` wants Bohr.  Evaluated in slabs for the same
    # memory reason: the dense AO matrix for the whole grid is what peaks.
    flat = flat / _BOHR_TO_ANGSTROM
    rho = np.empty(flat.shape[0], dtype=float)
    chunk = max(1, (1 << 20) // max(int(mf.mol.nao_nr()), 1))
    for start in range(0, flat.shape[0], chunk):
        ao = mf.mol.eval_gto("GTOval", flat[start:start + chunk])
        rho[start:start + chunk] = np.einsum("gi,ij,gj->g", ao, dm, ao)
    values = rho.reshape(points_per_axis, points_per_axis, points_per_axis)
    origin = [float(lo[i]) for i in range(3)]
    step = [float((hi[i] - lo[i]) / (points_per_axis - 1)) for i in range(3)]
    return values, origin, step


def _density_grid(mf, atoms: list[dict], points_per_axis: int = 22, padding: float = 1.6) -> dict:
    """Evaluate the total electron density on a coarse cubic grid.

    The UI uses this to draw an isosurface; the grid is deliberately small so
    that the JSON payload stays phone friendly.
    """
    values, origin, step = _density_values(mf, atoms, points_per_axis, padding)
    return {
        "shape": [points_per_axis] * 3,
        "origin": [round(v, 6) for v in origin],
        "step": [round(v, 6) for v in step],
        "values": [round(float(v), 8) for v in np.asarray(values).ravel()],
    }


def _wants_density_fit(mol, params: dict) -> bool:
    """Decide whether to build the mean field with density fitting.

    This is off unless a request asks for it.  The optimiser is the only caller
    that turns it on by itself, and it does so from the molecule size; see
    ``run_geometry_optimisation``.

    Density fitting pays off on the *gradient*, where it removes the four-centre
    two-electron integrals that dominate, but not on a single-point SCF: the
    auxiliary basis build and its three-centre integrals are a fixed cost that
    an exact Fock build spreads more cheaply.  Measured on the alkanes in
    6-31G, a density-fitted SCF is slower at every size tried, from ethane
    (0.30x) up to C16H34 with 208 functions (0.65x).  Leaving it on by default
    would therefore make every single-point calculation slower, so it is opt-in.

    The approximation enters through the two-electron integrals only.  Over
    every basis in ``BASIS_SETS``, on water and on benzene, the energy moves by
    at most 7e-4 Ha and the gradient by at most 5e-5 Ha/Bohr.  The gradient
    bound is the one that governs a relaxation, and it sits an order of
    magnitude below the default ``convTolGrad`` of 3e-4, so the nuclei stop in
    the same place; the energy offset is near constant across the surface and
    does not move the minimum.
    """
    requested = params.get("densityFit")
    if requested is not None:
        return bool(requested)
    return False


def _make_cell_method(cell, method: str, xc: str, params: dict, kpts):
    """The periodic counterpart of ``_make_method``.

    ``kpts`` decides which solvers are used.  A Γ-only sampling can run on the
    ordinary solvers, which are faster and better tested; anything denser needs
    the k-point ones, which are named with a ``K`` prefix.  The choice is made
    here rather than by the caller so that the two cannot disagree.
    """
    method = method.upper()
    if method not in ("RHF", "UHF", "ROHF", "RKS", "UKS"):
        raise ValueError(f"unsupported periodic SCF method: {method}")
    needs_kpoints = kpts is not None and len(kpts) > 1

    if needs_kpoints:
        table = {
            "RHF": pbc_scf.KRHF,
            "UHF": pbc_scf.KUHF,
            "ROHF": pbc_scf.KROHF,
            "RKS": pbc_dft.KRKS,
            "UKS": pbc_dft.KUKS,
        }
        builder = table.get(method)
        if builder is None:
            raise ValueError(f"unsupported periodic SCF method: {method}")
        mf = builder(cell, kpts=kpts)
    else:
        table = {
            "RHF": pbc_scf.RHF,
            "UHF": pbc_scf.UHF,
            "ROHF": pbc_scf.ROHF,
            "RKS": pbc_dft.RKS,
            "UKS": pbc_dft.UKS,
        }
        builder = table.get(method)
        if builder is None:
            raise ValueError(f"unsupported periodic SCF method: {method}")
        mf = builder(cell)

    if method.endswith("KS"):
        mf.xc = xc or "b3lyp"
    if params.get("maxCycle"):
        mf.max_cycle = int(params["maxCycle"])
    if params.get("convTol"):
        mf.conv_tol = float(params["convTol"])
    level = params.get("gridLevel")
    if level is not None and hasattr(mf, "grids"):
        mf.grids.level = int(level)
    return mf


# Static dielectric constants (eps at 298 K) for continuum solvation (ddCOSMO).
# Covers water, common organic solvents, and solid-state / crystal dielectric media.
SOLVENTS: dict[str, float] = {
    "water": 78.3553,
    "dmso": 46.826,
    "dmf": 37.219,
    "acetonitrile": 35.688,
    "methanol": 32.613,
    "ethanol": 24.852,
    "acetone": 20.493,
    "dcm": 8.93,
    "thf": 7.4257,
    "chloroform": 4.7113,
    "diethyl_ether": 4.2400,
    "toluene": 2.3741,
    "hexane": 1.8819,
    "solid_nonpolar": 2.3,
    "solid_crystal": 4.0,
    "solid_polar": 10.0,
}


def _resolve_solvent(params: dict | None) -> tuple[str | None, float | None]:
    """Return ``(solvent_key, eps)`` for ddCOSMO, or ``(None, None)`` for gas phase."""
    if not params:
        return None, None
    raw_name = params.get("solvent")
    raw_eps = params.get("solventEps")
    name = str(raw_name).strip().lower() if raw_name is not None else ""
    if name in ("", "none", "gas", "vacuum"):
        if raw_eps is not None:
            eps = float(raw_eps)
            if eps > 1.0:
                return "custom", eps
        return None, None
    if name == "custom":
        if raw_eps is None:
            raise ValueError("custom solvent requires solventEps > 1.0")
        eps = float(raw_eps)
        if not np.isfinite(eps) or eps <= 1.0:
            return None, None
        return "custom", eps
    if name not in SOLVENTS:
        raise ValueError(f"unsupported solvent: {raw_name}")
    eps = float(raw_eps) if raw_eps is not None else SOLVENTS[name]
    if not np.isfinite(eps) or eps <= 1.0:
        return None, None
    return name, eps


def _solvent_payload(mf, params: dict | None = None) -> dict | None:
    """Summary of the active continuum solvent model attached to ``mf``."""
    sol = getattr(mf, "with_solvent", None)
    if sol is None:
        return None
    name, _eps = _resolve_solvent(params)
    return {
        "model": "ddCOSMO",
        "name": name or "custom",
        "eps": round(float(getattr(sol, "eps", 1.0)), 4),
        "energy": round(float(getattr(sol, "e", 0.0) or 0.0), 10),
    }


def _make_method(mol, method: str, xc: str, params: dict):
    method = method.upper()
    if method == "RHF":
        mf = scf.RHF(mol)
    elif method == "UHF":
        mf = scf.UHF(mol)
    elif method == "ROHF":
        mf = scf.ROHF(mol)
    elif method == "RKS":
        mf = dft.RKS(mol)
    elif method == "UKS":
        mf = dft.UKS(mol)
    else:
        raise ValueError(f"unsupported SCF method: {method}")

    if _wants_density_fit(mol, params):
        mf = mf.density_fit()

    if method.endswith("KS"):
        mf.xc = xc or "b3lyp"
    if params.get("maxCycle"):
        mf.max_cycle = int(params["maxCycle"])
    if params.get("convTol"):
        mf.conv_tol = float(params["convTol"])
    if params.get("initGuess"):
        mf.init_guess = str(params["initGuess"])
    level = params.get("gridLevel")
    if level is not None and hasattr(mf, "grids"):
        mf.grids.level = int(level)
    # PySCF sizes its DFT grid buffers from ``max_memory``, which defaults to
    # 2000 MB — a desktop figure. The value only decides how large a block the
    # grid loop works on; a lower figure means more passes, not a different
    # result. See DEFAULT_MAX_MEMORY_MB for why the ceiling is what it is.
    if hasattr(mf, "max_memory"):
        mf.max_memory = float(params.get("maxMemory", DEFAULT_MAX_MEMORY_MB))
    _sol_name, _sol_eps = _resolve_solvent(params)
    if _sol_eps is not None:
        mf = mf.ddCOSMO()
        mf.with_solvent.eps = float(_sol_eps)
        mf.with_solvent.verbose = 0
    return mf


def _finalise(mf, atoms, method, basis, wall_ms, log, include, localization=None,
              params: dict | None = None) -> dict:
    result: dict[str, Any] = {
        "ok": True,
        "method": f"{method}/{basis}",
        "energy": round(float(mf.e_tot), 10),
        "converged": bool(mf.converged),
        "cycles": int(getattr(mf, "cycles", 0) or 0),
        "wallTimeMs": round(wall_ms, 3),
        "log": log[-4000:],
    }
    sol_info = _solvent_payload(mf, params)
    if sol_info is not None:
        result["solvent"] = sol_info
    result.update(_electronic_structure(mf, atoms, include, localization, params))
    return result


def _is_periodic(mf) -> bool:
    """Whether a converged mean field came from a periodic cell.

    A cell carries a ``dimension``; a molecule does not.  That is the reliable
    marker, because the k-point attributes differ between the Γ-only and
    k-sampled solvers while the cell is the same object either way.
    """
    return getattr(getattr(mf, "mol", None), "dimension", None) is not None


def _flatten_kpoint_arrays(values) -> np.ndarray:
    """Flatten a per-k-point quantity into one array.

    A k-sampled solver reports one array per k-point — ``mo_energy`` is a list of
    them — while a Γ-only one reports a single array.  The payload wants one
    flat list, so the k-point blocks are concatenated.  The order is k-point
    major, which is the order the solver used.
    """
    if values is None:
        return np.zeros(0)
    if isinstance(values, (list, tuple)):
        blocks = [np.asarray(v, dtype=float).ravel() for v in values]
        return np.concatenate(blocks) if blocks else np.zeros(0)
    array = np.asarray(values, dtype=float)
    if array.dtype == object:
        blocks = [np.asarray(v, dtype=float).ravel() for v in array.ravel()]
        return np.concatenate(blocks) if blocks else np.zeros(0)
    return array.ravel()


def _cell_payload(mf, params: dict | None = None) -> dict | None:
    """The cell echoed back in ångström, for a periodic calculation."""
    cell = getattr(mf, "mol", None)
    if not _is_periodic(mf):
        return None
    summary = periodic.lattice_summary(
        np.asarray(cell.a, dtype=float), int(cell.dimension))
    if summary is not None:
        kpts = getattr(mf, "kpts", None)
        # ``mf.kpts`` is the list of sampled k-points, not the mesh that was
        # asked for, so the count is reported under its own name.  Calling it the
        # mesh would read as "sampling 2x2x2" for what is really 2 points.
        summary["nKpts"] = int(np.asarray(kpts).shape[0]) if kpts is not None else 1
        if params is not None:
            summary["kmesh"] = periodic.kmesh_from_params(params)
            # A slab built from a request that never stated its periodicity is a
            # different calculation from the crystal it would otherwise default
            # to, and the two look identical in the payload without this.
            summary["dimensionStated"] = periodic.dimension_was_stated(params)
    return summary


def _electronic_structure(mf, atoms, include, localization: str | None = None,
                          params: dict | None = None) -> dict:
    """Orbital, population and density payloads for one converged calculation.

    ``include`` is the set of extra payloads to compute.  ``localization`` is
    kept out of it because the requested value carries the method name, which a
    set cannot hold; ``None`` means the caller did not ask for localisation at
    all.

    A periodic calculation reports the cell and the orbital data, and leaves out
    the molecular analyses.  Those analyses are built on the NAO transformation,
    which is defined for an atom-centred basis with a molecular overlap matrix;
    a cell's overlap is k-point dependent, and there is no single matrix to feed
    them.  Reporting them as absent is honest; computing them from the Γ-point
    overlap alone would give a number that looks like the molecular one and is
    not the periodic one.
    """
    periodic_run = _is_periodic(mf)
    mo_energy = _flatten_kpoint_arrays(mf.mo_energy)
    mo_occ = _flatten_kpoint_arrays(mf.mo_occ)
    homo, lumo = _homo_lumo(mo_energy, mo_occ)

    result: dict[str, Any] = {
        "nElectrons": int(mf.mol.nelectron),
        "nBasis": int(mf.mol.nao_nr()),
        "nAlpha": int(mf.mol.nelec[0]),
        "nBeta": int(mf.mol.nelec[1]),
        "periodic": bool(periodic_run),
        "homo": round(float(homo), 8) if homo is not None else None,
        "lumo": round(float(lumo), 8) if lumo is not None else None,
        "gap": round(float(lumo - homo), 8) if homo is not None and lumo is not None else None,
        "orbitalEnergies": [round(float(e), 8) for e in mo_energy],
        "occupations": [round(float(o), 6) for o in mo_occ],
    }
    if not periodic_run:
        try:
            result["nuclearRepulsion"] = round(float(mf.mol.energy_nuc()), 10)
        except Exception:
            pass
        try:
            raw_e = np.asarray(mf.mo_energy, dtype=float)
            raw_o = np.asarray(mf.mo_occ, dtype=float)
            if raw_e.ndim == 2 and raw_e.shape[0] == 2:
                result["alphaOrbitalEnergies"] = [round(float(e), 8) for e in raw_e[0]]
                result["betaOrbitalEnergies"] = [round(float(e), 8) for e in raw_e[1]]
                result["alphaOccupations"] = [round(float(o), 6) for o in raw_o[0]]
                result["betaOccupations"] = [round(float(o), 6) for o in raw_o[1]]
        except Exception:
            pass
        try:
            if hasattr(mf, "spin_square") and (int(mf.mol.spin) > 0 or np.asarray(mf.mo_energy).ndim == 2):
                s2, mult = mf.spin_square()
                result["spinSquared"] = round(float(s2), 6)
                result["spinMultiplicity"] = round(float(mult), 6)
        except Exception:
            pass
    if periodic_run:
        result["cell"] = _cell_payload(mf, params)
        result["nLocalizedOrbitals"] = None
        if "_skip_population" not in include:
            # Stated rather than left as a gap in the payload, so the UI can say
            # why the population panels are empty for a cell.
            result["populationUnavailable"] = (
                "population, bond-order and natural-orbital analyses are defined "
                "for a molecular basis; they are not computed for a periodic cell"
            )
        return result

    # The viewer's localised-orbital buttons are one per occupied orbital, which
    # is half the electron count only for a closed shell.  Sent explicitly so an
    # open-shell run does not under-count.
    result["nLocalizedOrbitals"] = int(orbital_localization.localizable_orbital_count(mf))
    if "_skip_population" not in include:
        # The bond scan only reads the energy, so it asks for these to be left
        # out rather than paying for three O(N^2) analyses per geometry.
        result["dipole"] = _dipole(mf)
        result["mulliken"] = _mulliken(mf, atoms)
        result["lowdin"] = _lowdin(mf, atoms)
        # Which atom and which shell each orbital is built from.  Computed here
        # rather than on demand because the viewer's orbital list annotates
        # every entry, so a per-orbital round trip would be one call per button.
        result["orbitalCompositions"] = _orbital_compositions(mf)
        result["mayer"] = _mayer_bond_orders(mf, atoms)
        # NPA, the natural orbitals and the Wiberg bond orders all come out of
        # one NAO transformation.
        result.update(natural_orbitals.analyze(mf, atoms))
        # The localised orbitals reuse that same NAO basis, so they are cheap
        # next to it. CLPO is the default: it is the one that reads as a Lewis
        # structure, which is what a panel of bonds and lone pairs is for.
        result["localizedOrbitals"] = localized_orbitals.localized_orbitals(
            mf, atoms, kind="clpo"
        )
    if "mo" in include:
        result["moCoefficients"] = np.asarray(mf.mo_coeff, dtype=float).tolist()
    if "overlap" in include:
        result["overlap"] = np.asarray(mf.get_ovlp(), dtype=float).tolist()
    if "density" in include:
        result["density"] = np.asarray(mf.make_rdm1(), dtype=float).tolist()
    if "grid" in include:
        result["grid"] = _density_grid(mf, atoms)
    # The intrinsic localisation methods are opt-in.  Edmiston-Ruedenberg is
    # O(N^5) and even the cheap two are a Jacobi sweep over the occupied space,
    # so they are not worth computing for a run whose panel is not being looked
    # at.  An empty string asks for the default method; a name picks one.
    if localization is not None:
        result["localization"] = orbital_localization.localize(
            mf, atoms, method=localization or "pm-mulliken"
        )
    return result


# Small LRU cache of converged mean-field objects so follow-up analyses
# (IR, NMR, EzReson, orbitals, density, E(2)) reuse the SCF wavefunction
# without re-running SCF. Capped at 2 entries to keep iOS memory bounded.
_MF_CACHE: OrderedDict[tuple, tuple] = OrderedDict()
_MF_CACHE_MAX = 2


def _mf_cache_key(params: dict, atoms: list[dict], method: str, xc: str, basis: str, periodic_run: bool) -> tuple:
    atom_key = tuple(
        (str(a["element"]), round(float(a["xyz"][0]), 8), round(float(a["xyz"][1]), 8), round(float(a["xyz"][2]), 8))
        for a in atoms
    )
    sol_key = (None, None) if periodic_run else _resolve_solvent(params)
    lat_key = None
    kmesh_key = None
    if periodic_run:
        lat = params.get("lattice")
        if lat is not None:
            lat_key = tuple(tuple(round(float(v), 8) for v in row) for row in lat)
        kmesh_key = tuple(periodic.kmesh_from_params(params))
    return (
        method,
        xc.lower(),
        basis.lower(),
        int(params.get("charge", 0)),
        int(params.get("spin", 0)),
        str(params.get("unit", "Angstrom")).lower(),
        atom_key,
        periodic_run,
        lat_key,
        kmesh_key,
        sol_key,
        params.get("gridLevel"),
        params.get("maxCycle"),
        params.get("convTol"),
    )


def _run_mean_field(params: dict, dm0=None, use_cache: bool = True):
    """Build the molecule and converge the requested mean field.

    Returns ``(mf, atoms, basis, method, log)``.  Shared by ``run_scf`` and the
    geometry optimiser, which needs the converged object to reach its gradient
    method.

    ``dm0`` seeds the SCF with a density matrix from a previous geometry.  The
    atom-centred basis does not change when the nuclei move, so the matrix stays
    dimensionally valid and a relaxation can walk the surface reusing it.

    A request that carries lattice vectors is built as a periodic cell instead of
    a molecule, and converges through the periodic solvers.  Because every
    calculation in the engine reaches its mean field through here, that one
    branch is what makes the cell inputs available to all of them — SCF, DFT, the
    analyses and the geometry optimiser alike.
    """
    _require_pyscf()
    atoms = _coerce_atoms(params["atoms"])
    method = str(params.get("method", "RHF")).upper()
    xc = str(params.get("xc", "b3lyp"))

    cell_basis = _cell_basis(params)
    cell = _build_cell(atoms, cell_basis, int(params.get("charge", 0)),
                       int(params.get("spin", 0)), params)
    periodic_run = cell is not None
    if periodic_run:
        kpts = cell.make_kpts(periodic.kmesh_from_params(params))
        basis = cell_basis
        mol = cell
    else:
        basis = cell_basis
        kpts = None
        mol = _build_mol(atoms, basis, int(params.get("charge", 0)),
                         int(params.get("spin", 0)), params.get("unit", "Angstrom"))

    cache_key = None
    if use_cache and dm0 is None:
        cache_key = _mf_cache_key(params, atoms, method, xc, basis, periodic_run)
        cached = _MF_CACHE.get(cache_key)
        if cached is not None:
            _MF_CACHE.move_to_end(cache_key)
            c_mf, c_atoms, c_basis, c_method, c_log = cached
            try:
                setattr(c_mf, "_pyscf_mobile_cache_hit", True)
            except Exception:
                pass
            get_logger().write(
                f"scf: cache hit {c_method}/{c_basis} natm={len(c_atoms)} E={c_mf.e_tot:.10f}",
                tag="scf",
            )
            return c_mf, c_atoms, c_basis, c_method, c_log

    buf = io.StringIO()
    # The SCF is the longest single call in the app and the one most likely to
    # be running when the process dies, so it is bracketed in the log.  Written
    # before the call: if it never returns, this line is the last one.
    logger = get_logger()
    _sol_name, _sol_eps = (None, None) if periodic_run else _resolve_solvent(params)
    logger.write(
        f"scf: starting {method}/{basis} xc={xc} natm={len(atoms)} "
        f"periodic={periodic_run} kmesh={periodic.kmesh_from_params(params) if periodic_run else None} "
        f"solvent={f'{_sol_name}({_sol_eps})' if _sol_eps is not None else 'gas'} "
        f"grid={params.get('gridLevel')} dm0={'yes' if dm0 is not None else 'no'}; {crash_probe()}",
        tag="scf",
    )
    with contextlib.redirect_stdout(buf):
        if periodic_run:
            mf = _make_cell_method(cell, method, xc, params, kpts)
        else:
            mf = _make_method(mol, method, xc, params)
        mf.kernel(dm0=dm0)
    logger.write(
        f"scf: finished E={mf.e_tot:.10f} cycles={getattr(mf, 'cycles', '?')} "
        f"converged={mf.converged}; {crash_probe()}",
        tag="scf",
    )
    log_text = buf.getvalue()
    try:
        setattr(mf, "_pyscf_mobile_cache_hit", False)
    except Exception:
        pass
    if cache_key is not None and getattr(mf, "converged", False):
        _MF_CACHE[cache_key] = (mf, atoms, basis, method, log_text)
        _MF_CACHE.move_to_end(cache_key)
        while len(_MF_CACHE) > _MF_CACHE_MAX:
            _MF_CACHE.popitem(last=False)
    return mf, atoms, basis, method, log_text


def _cell_basis(params: dict) -> str:
    """The basis to use for a periodic build.

    A periodic cell needs a periodic basis.  ``gth-szv`` is the smallest of the
    ones PySCF ships for cells and is the default here, because the alternative —
    silently reusing a molecular basis like ``sto-3g`` — gives a calculation that
    runs but whose lattice sums are not what the user asked for.  A caller that
    names a basis gets exactly that basis.
    """
    requested = params.get("basis")
    if requested:
        return str(requested)
    if periodic.lattice_from_params(params) is not None:
        return str(params.get("cellBasis", "gth-szv"))
    return "sto-3g"


def _requested_localization(params: dict) -> str | None:
    """The localisation method a request asks for, or ``None`` if it asks for none.

    The value is read from the ``include`` list rather than a key of its own so
    that it travels the same way as ``grid`` and ``mo``.  A bare ``"localization"``
    entry means the default method; ``"localization:boys"`` names one.
    """
    for entry in params.get("include", []) or []:
        text = str(entry).strip().lower()
        if text == "localization":
            return "pm-mulliken"
        if text.startswith("localization:"):
            return text.split(":", 1)[1] or "pm-mulliken"
    return None


def run_scf(params: dict, full: bool = True) -> dict:
    """Run a Hartree-Fock or Kohn-Sham calculation.

    ``full=False`` skips the population analysis. The bond scan calls this once
    per point and reads only the energy, so computing Mayer bond orders for
    every geometry would add work whose result is discarded.
    """
    include = {str(x).lower() for x in params.get("include", [])}
    if not full:
        include.add("_skip_population")
    start = time.perf_counter()
    mf, atoms, basis, method, log = _run_mean_field(params)
    wall_ms = (time.perf_counter() - start) * 1000.0
    return _finalise(mf, atoms, method, basis, wall_ms, log, include,
                     _requested_localization(params), params)


def _post_hf(params: dict, kind: str) -> dict:
    _require_pyscf()
    atoms = _coerce_atoms(params["atoms"])
    basis = str(params.get("basis", "sto-3g"))
    reference = str(params.get("reference", "RHF"))
    include = {str(x).lower() for x in params.get("include", [])}

    mol = _build_mol(mol_atoms := atoms, basis, int(params.get("charge", 0)), int(params.get("spin", 0)))
    buf = io.StringIO()
    start = time.perf_counter()
    with contextlib.redirect_stdout(buf):
        mf = _make_method(mol, reference, params.get("xc", "b3lyp"), params)
        mf.kernel()
        scf_energy = float(mf.e_tot)
        if kind == "mp2":
            solver = mp.MP2(mf)
        else:
            solver = cc.CCSD(mf)
        solver.kernel()
        e_corr = float(solver.e_corr)
        mf.e_tot = scf_energy + e_corr
    wall_ms = (time.perf_counter() - start) * 1000.0
    label = f"{kind.upper()}({reference.upper()})"
    result = _finalise(mf, mol_atoms, label, basis, wall_ms, buf.getvalue(), include,
                       _requested_localization(params), params)
    result["correlationEnergy"] = round(e_corr, 10)
    result["scfEnergy"] = round(scf_energy, 10)
    return result


def run_mp2(params: dict) -> dict:
    """Run MP2 on top of the requested mean-field reference."""
    return _post_hf(params, "mp2")


def run_ccsd(params: dict) -> dict:
    """Run CCSD on top of the requested mean-field reference."""
    return _post_hf(params, "ccsd")


def run_bond_scan(params: dict) -> dict:
    """Scan the potential energy surface along one bond length."""
    _require_pyscf()
    atoms = _coerce_atoms(params["atoms"])
    i, j = int(params["i"]), int(params["j"])
    if i == j or not (0 <= i < len(atoms)) or not (0 <= j < len(atoms)):
        raise ValueError("i and j must be two different valid atom indices")
    steps = max(2, min(int(params.get("steps", 10)), 40))
    start_r = float(params.get("start", 0.6))
    stop_r = float(params.get("stop", 2.5))

    coords = geometry.atoms_to_coords(atoms)
    axis = coords[j] - coords[i]
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9:
        raise ValueError("selected atoms are at the same position")
    direction = axis / norm

    points = []
    for k in range(steps):
        r = start_r + (stop_r - start_r) * k / (steps - 1)
        shifted = [dict(a) for a in atoms]
        shifted[j] = {**shifted[j], "xyz": [float(v) for v in coords[i] + direction * r]}
        single = dict(params)
        single["atoms"] = shifted
        single["include"] = []
        try:
            res = run_scf(single, full=False)
            points.append({"r": round(r, 4), "energy": res["energy"], "converged": res["converged"]})
        except Exception as exc:  # pragma: no cover - numerical edge cases
            points.append({"r": round(r, 4), "energy": None, "error": str(exc)})
    usable = [p for p in points if p["energy"] is not None]
    minimum = None
    if usable:
        best = min(usable, key=lambda p: p["energy"])
        minimum = {"r": best["r"], "energy": best["energy"]}
    return {
        "ok": True,
        "i": i,
        "j": j,
        "label": f"{atoms[i]['element']}-{atoms[j]['element']}",
        "points": points,
        "minimum": minimum,
    }


def _gradient_method(mf):
    """Return the analytic gradient driver for ``mf``, or raise a clear error.

    Every basis set in ``BASIS_SETS`` is supported, because the gradient driver
    is derived from the mean-field object itself.  A few Kohn-Sham functionals
    have no gradient implementation upstream; PySCF raises its own error for
    those and it is surfaced unchanged.
    """
    try:
        return mf.nuc_grad_method()
    except Exception as exc:
        raise ValueError(
            f"analytic gradients are unavailable for {type(mf).__name__}: {exc}"
        ) from exc


def run_geometry_optimisation(params: dict) -> dict:
    """Relax the molecular geometry and report the optimised coordinates."""
    from . import geomopt

    max_steps = max(1, min(int(params.get("maxSteps", 40)), 200))
    conv_tol_grad = float(params.get("convTolGrad", 3e-4))
    conv_tol_energy = float(params.get("convTolEnergy", 1e-6))
    basis = str(params.get("basis", "sto-3g"))
    method = str(params.get("method", "RHF")).upper()
    xc = str(params.get("xc", "b3lyp"))
    include = {str(x).lower() for x in params.get("include", [])}

    base = {
        "atoms": params["atoms"],
        "basis": basis,
        "charge": int(params.get("charge", 0)),
        "spin": int(params.get("spin", 0)),
        "method": method,
        "xc": xc,
        "solvent": params.get("solvent"),
        "solventEps": params.get("solventEps"),
        "unit": "Angstrom",
    }
    for key in ("maxCycle", "convTol", "initGuess", "densityFit"):
        if params.get(key) is not None:
            base[key] = params[key]

    # A relaxation walks a sequence of very similar geometries, and the XC
    # quadrature dominates every step for a Kohn-Sham reference.  Evaluating the
    # forces on a coarser grid is far cheaper and moves the nuclei to the same
    # place; the reported energy is then taken from a single point on the
    # production grid, so the number that reaches the user is not the cheap one.
    # Hartree-Fock has no quadrature, so this only applies to the KS methods.
    is_dft = method.endswith("KS")
    production_level = int(params["gridLevel"]) if params.get("gridLevel") is not None else None
    if production_level is None:
        production_level = 3
    relax_level = int(params["relaxGridLevel"]) if params.get("relaxGridLevel") is not None else None
    if relax_level is None:
        relax_level = 1 if is_dft else None
    if relax_level is not None:
        relax_level = max(0, min(relax_level, production_level))

    start = time.perf_counter()
    call_log: list[str] = []
    state = {"mf": None, "atoms": None, "dm": None}

    logger = get_logger()
    logger.section(f"optimise {method}/{basis} xc={xc} relaxGrid={relax_level} prodGrid={production_level}")
    logger.write(
        f"optimise: {len(params['atoms']) if isinstance(params.get('atoms'), list) else '?'} atoms, "
        f"maxSteps={max_steps}, charge={base['charge']}, spin={base['spin']}; {crash_probe()}",
        tag="optimise",
    )

    # A periodic relaxation needs its gradient taken numerically, because the
    # analytic lattice gradient omits the nonlocal pseudopotential term and is
    # wrong by about a factor of two — see ``geomopt._numerical_gradient``.  The
    # cell is detected from the request rather than from a converged object, so
    # the decision is made before the first SCF.
    periodic_run = periodic.lattice_from_params(params) is not None
    periodic_keys = ("lattice", "cell", "a", "dimension", "kmesh", "kPoints",
                     "pseudo", "latticeUnit", "precision")
    for key in periodic_keys:
        if params.get(key) is not None:
            base[key] = params[key]
    if periodic_run:
        # Preserve the original lattice unit before inner SCF steps switch
        # ``step_params["unit"] = "Bohr"`` for the Bohr coordinates; otherwise
        # ``periodic.lattice_from_params`` falls back to ``unit="Bohr"`` and
        # misinterprets an Angstrom lattice as Bohr.
        if base.get("latticeUnit") is None:
            base["latticeUnit"] = params.get("unit", "Angstrom")
        logger.write(
            f"optimise: periodic cell, dimension={periodic.cell_dimensions(params)}, "
            f"kmesh={periodic.kmesh_from_params(params)}; gradients will be numerical",
            tag="optimise",
        )

    def periodic_energy(flat, grid_level=relax_level):
        """Energy only, for the finite-difference gradient.

        Deliberately does not overwrite ``state["mf"]``: displaced geometries
        are only for central differences, and clobbering ``state["mf"]`` would
        leave the final electronic-structure payload describing a displaced
        structure instead of the converged equilibrium geometry.
        """
        coords = np.asarray(flat, dtype=float).reshape(-1, 3)
        step_atoms = [
            {"element": a["element"], "z": a["z"], "xyz": [float(v) for v in row]}
            for a, row in zip(initial, coords)
        ]
        step_params = dict(base)
        step_params["atoms"] = step_atoms
        step_params["unit"] = "Bohr"
        if grid_level is not None:
            step_params["gridLevel"] = grid_level
        mf_disp, _built, _basis, _method, _log = _run_mean_field(step_params)
        return float(mf_disp.e_tot)

    def energy_and_grad(flat):
        # PySCF takes and returns Bohr; the UI works in Angstrom.
        coords = np.asarray(flat, dtype=float).reshape(-1, 3)
        atoms = [
            {"element": a["element"], "z": a["z"], "xyz": [float(v) for v in row]}
            for a, row in zip(state["atoms"], coords)
        ]
        step_params = dict(base)
        step_params["atoms"] = atoms
        step_params["unit"] = "Bohr"
        if relax_level is not None:
            step_params["gridLevel"] = relax_level
        # Seeding each step with the previous density matrix keeps the atom
        # basis fixed, so the matrix stays valid across the relaxation.
        #
        # The two calls below are separated by a log line each: an SCF failure
        # and a gradient failure need different fixes, and a crash between them
        # is otherwise indistinguishable from a crash inside either.
        logger.write(f"energy_and_grad: SCF starting (gridLevel={step_params.get('gridLevel')})", tag="optimise")
        mf, built, _basis, _method, log = _run_mean_field(step_params, dm0=state["dm"])
        logger.write(f"energy_and_grad: SCF done, E={mf.e_tot:.10f} converged={mf.converged}", tag="optimise")
        if not mf.converged:
            call_log.append("warning: an SCF cycle during the relaxation did not converge")
        state["mf"] = mf
        state["dm"] = mf.make_rdm1()
        if periodic_run:
            # Numerical, because the analytic lattice gradient is missing the
            # nonlocal pseudopotential term.  The energy for the central
            # difference comes from a fresh SCF at each displaced geometry.
            logger.write("energy_and_grad: numerical gradient starting", tag="optimise")
            gradient = geomopt._numerical_gradient(
                lambda values: periodic_energy(values), np.asarray(flat, dtype=float))
            logger.write(
                f"energy_and_grad: numerical gradient done, "
                f"max|g|={np.max(np.abs(gradient)):.3e}",
                tag="optimise",
            )
            return float(mf.e_tot), gradient
        logger.write("energy_and_grad: gradient starting", tag="optimise")
        gradient = np.asarray(_gradient_method(mf).kernel(), dtype=float).reshape(-1)
        logger.write(
            f"energy_and_grad: gradient done, max|g|={np.max(np.abs(gradient)):.3e}",
            tag="optimise",
        )
        return float(mf.e_tot), gradient

    initial = _coerce_atoms(params["atoms"])
    state["atoms"] = initial
    # PySCF's mol.atom_coords() is in Bohr, and the gradient is Ha/Bohr, so the
    # whole relaxation runs in Bohr and is converted back at the end.
    reference = _build_mol(initial, basis, base["charge"], base["spin"], "Angstrom")
    # A relaxation is the one place density fitting pays: the gradient is the
    # dominant cost there and DF removes the four-centre integrals it is built
    # from.  It is deliberately not enabled for single-point SCF, where it is
    # slower at every size measured.  ``base`` is captured by ``energy_and_grad``
    # above, so setting the key here still reaches every step.
    if "densityFit" not in base:
        base["densityFit"] = reference.nao_nr() >= DENSITY_FIT_MIN_BASIS
    x0 = np.asarray(reference.atom_coords(), dtype=float).reshape(-1)
    logger.write(f"optimise: reference built, {x0.size // 3} atoms, starting minimiser", tag="optimise")

    outcome = geomopt.minimise(
        x0,
        energy_and_grad,
        max_steps=max_steps,
        conv_tol_grad=conv_tol_grad,
        conv_tol_energy=conv_tol_energy,
        # A cell's lattice is held fixed, so only the uniform translations are
        # zero modes; the rotations carry real force and must be kept.  A
        # molecule has no lattice and both are removed.
        projector=geomopt.translation_projector if periodic_run else None,
    )
    wall_ms = (time.perf_counter() - start) * 1000.0
    logger.write(
        f"optimise: minimiser returned after {wall_ms:.0f}ms, "
        f"steps={outcome['steps']} converged={outcome['converged']}",
        tag="optimise",
    )

    # The relaxation grid is deliberately coarse, so re-evaluate the converged
    # geometry on the production grid.  This is what makes the reported energy
    # and gradient trustworthy while the relaxation stays cheap.
    refined = None
    if is_dft and relax_level is not None and relax_level != production_level:
        relaxed_coords = np.asarray(outcome["x"], dtype=float).reshape(-1, 3)
        relaxed_atoms = [
            {"element": a["element"], "z": a["z"], "xyz": [float(v) for v in row]}
            for a, row in zip(initial, relaxed_coords)
        ]
        refine_params = dict(base)
        refine_params["atoms"] = relaxed_atoms
        refine_params["unit"] = "Bohr"
        refine_params["gridLevel"] = production_level
        logger.write(f"optimise: refining on production grid (level {production_level})", tag="optimise")
        mf, _b, _ba, _m, refine_log = _run_mean_field(refine_params, dm0=state["dm"])
        if refine_log.strip():
            call_log.append(refine_log.strip())
        if periodic_run:
            # The same numerical gradient, for the same reason as during the
            # relaxation: the reported gradient has to be the one the relaxation
            # actually converged against.
            refine_base = np.asarray(mf.mol.atom_coords(), dtype=float).reshape(-1)
            refine_grid = refine_params.get("gridLevel")
            gradient = geomopt._numerical_gradient(
                lambda values: periodic_energy(values, grid_level=refine_grid), refine_base)
        else:
            gradient = np.asarray(_gradient_method(mf).kernel(), dtype=float).reshape(-1)
        state["mf"] = mf
        refined = (float(mf.e_tot), gradient)
        logger.write(f"optimise: refined, E={mf.e_tot:.10f}", tag="optimise")

    final_coords = outcome["x"].reshape(-1, 3)
    # geometry.describe expects Angstrom.
    angstrom_atoms = [
        {"element": a["element"], "z": a["z"],
         "xyz": [float(v) * _BOHR_TO_ANGSTROM for v in row]}
        for a, row in zip(initial, final_coords)
    ]
    optimised_spec = geometry.atoms_to_spec(angstrom_atoms)

    mf = state["mf"]
    reported_energy = float(outcome["energy"])
    reported_gradient = np.asarray(outcome["gradient"]).ravel()
    if refined is not None:
        reported_energy, reported_gradient = refined
    result: dict[str, Any] = {
        "ok": True,
        "method": f"{method}/{basis}",
        "functional": xc if method.endswith("KS") else None,
        "converged": bool(outcome["converged"]),
        "message": outcome["message"],
        "steps": int(outcome["steps"]),
        "maxSteps": max_steps,
        "wallTimeMs": round(wall_ms, 3),
        "energy": round(reported_energy, 10),
        "gradient": [round(float(v), 8) for v in reported_gradient],
        "maxGradient": round(geomopt.max_abs(reported_gradient), 8),
        "rmsGradient": round(geomopt.rms(reported_gradient), 8),
        "convTolGrad": conv_tol_grad,
        "gridLevel": production_level if is_dft else None,
        "relaxGridLevel": relax_level if is_dft else None,
        "solvent": _solvent_payload(mf, params) if not periodic_run else None,
        "optimisedAtoms": optimised_spec,
        "atoms": [
            {"element": a["element"], "z": a["z"], "xyz": [round(float(v), 8) for v in a["xyz"]]}
            for a in angstrom_atoms
        ],
        "initialAtoms": geometry.atoms_to_spec(initial),
        "trajectory": [
            {
                "step": point["step"],
                "energy": round(point["energy"], 10),
                "maxGrad": round(point["maxGrad"], 8),
                "rmsGrad": round(point["rmsGrad"], 8),
                "deltaE": None if point["deltaE"] is None else round(point["deltaE"], 10),
            }
            for point in outcome["trajectory"]
        ],
        "geometry": geometry.describe(angstrom_atoms),
        # Which gradient drove the relaxation, so a periodic result is not
        # mistaken for one converged on an analytic gradient.
        "gradientMethod": "numerical (central difference)" if periodic_run else "analytic",
        "periodic": bool(periodic_run),
        "log": "\n".join(call_log)[-4000:],
    }
    if periodic_run:
        # Built here, after ``_electronic_structure`` has run, because that call
        # rebuilds ``cell`` from the mean field and cannot know whether the
        # lattice was held fixed — only how it looks.  Assigning before it would
        # silently drop these three fields.
        cell = periodic.lattice_summary(
            periodic.lattice_from_params(params), periodic.cell_dimensions(params))
        cell["kmesh"] = periodic.kmesh_from_params(params)
        cell["latticeFixed"] = True
        # Said explicitly, because a slab built from a request that did not state
        # its periodicity is a different calculation from the crystal it would
        # otherwise default to, and the two are indistinguishable in the result.
        cell["dimensionStated"] = periodic.dimension_was_stated(params)
    if mf is not None:
        result.update(_electronic_structure(mf, angstrom_atoms, include,
                                            _requested_localization(params), params))
    if periodic_run:
        existing_cell = result.get("cell") or {}
        if "nKpts" in existing_cell:
            cell["nKpts"] = existing_cell["nKpts"]
        else:
            kpts = getattr(mf, "kpts", None) if mf is not None else None
            cell["nKpts"] = int(np.asarray(kpts).shape[0]) if kpts is not None else 1
        result["cell"] = cell
    return result


def run_e2(params: dict) -> dict:
    """Second-order perturbation energies, E(2), from the Lewis orbitals.

    Standalone, so the analysis can be asked for on its own without re-running
    the mean field that produced it.  ``kind`` selects the Lewis orbital set:
    ``"clpo"`` (the default) keeps lone pairs on their own atom, ``"lpo"`` does
    not.  ``thresholdKcal`` is the smallest interaction that is listed; the
    total covers every pair regardless.
    """
    start = time.perf_counter()
    # Refused from the request, before the mean field is run.  A periodic SCF
    # allocates a real-space grid and is orders of magnitude heavier than the
    # molecular ones; running it only to discard the result costs the caller the
    # most expensive part of the request and can exhaust a phone's memory.
    if periodic.is_periodic(params):
        raise ValueError(
            "E(2) is defined on the molecular Lewis orbitals of a finite basis; "
            "it is not computed for a periodic cell"
        )
    mf, atoms, basis, method, _log = _run_mean_field(params)
    wall_ms = (time.perf_counter() - start) * 1000.0
    if _is_periodic(mf):
        raise ValueError(
            "E(2) is defined on the molecular Lewis orbitals of a finite basis; "
            "it is not computed for a periodic cell"
        )
    kind = str(params.get("kind", "clpo")).lower()
    if kind not in ("clpo", "lpo"):
        raise ValueError(f"kind must be 'clpo' or 'lpo', not {kind!r}")
    analysis = e2_module.compute(
        mf,
        atoms,
        kind=kind,
        threshold_kcal=float(params.get("thresholdKcal", e2_module._DEFAULT_THRESHOLD_KCAL)),
        max_interactions=int(params.get("maxInteractions", e2_module._DEFAULT_MAX_INTERACTIONS)),
    )
    return {
        "ok": True,
        "method": f"{method}/{basis}",
        "energy": round(float(mf.e_tot), 10),
        "wallTimeMs": round(wall_ms, 3),
        **analysis,
    }



def run_ezreson(params: dict) -> dict:
    """EzReson WFRT (Wave Function-based Resonance Theory) analysis.

    Open-source wavefunction-based alternative to Natural Resonance Theory (NRT),
    built on the converged molecular wavefunction and JANPA NAOs.
    """
    start = time.perf_counter()
    if periodic.is_periodic(params):
        raise ValueError(
            "EzReson resonance analysis is defined for finite molecular wavefunctions; "
            "it is not computed for a periodic cell"
        )
    mf, atoms, basis, method, _log = _run_mean_field(params)
    if _is_periodic(mf):
        raise ValueError(
            "EzReson resonance analysis is defined for finite molecular wavefunctions; "
            "it is not computed for a periodic cell"
        )
    mode = str(params.get("mode", "auto")).lower()
    weight_scheme = str(params.get("weightScheme", "p2wso")).lower()
    max_lp_raw = params.get("maxLonePairs")
    max_lp = int(max_lp_raw) if max_lp_raw is not None else None
    sub_atoms_raw = params.get("subsystemAtoms")
    sub_atoms = [int(x) for x in sub_atoms_raw] if isinstance(sub_atoms_raw, list) and sub_atoms_raw else None
    max_structures = int(params.get("maxStructures", 25))
    analysis = ezreson_module.compute(
        mf,
        atoms,
        mode=mode,
        weight_scheme=weight_scheme,
        max_lone_pairs=max_lp,
        subsystem_atoms=sub_atoms,
        max_structures=max_structures,
    )
    wall_ms = (time.perf_counter() - start) * 1000.0
    return {
        "ok": True,
        "method": f"{method}/{basis}",
        "energy": round(float(mf.e_tot), 10),
        "wallTimeMs": round(wall_ms, 3),
        **analysis,
    }


def run_ir(params: dict) -> dict:
    """First-principles harmonic IR frequencies & analytical intensities."""
    start = time.perf_counter()
    if periodic.is_periodic(params):
        raise ValueError(
            "IR vibrational spectroscopy is defined for finite molecules; "
            "it is not computed for a periodic cell"
        )
    progress_file = params.get("progressFile")
    spectroscopy_module.write_progress(
        progress_file,
        stage="scf",
        fraction=0.04,
        detail_en="Checking cached SCF wavefunction...",
        detail_zh="正在检查已收敛的 SCF 波函数...",
    )
    mf, atoms, basis, method, _log = _run_mean_field(params)
    if _is_periodic(mf):
        raise ValueError(
            "IR vibrational spectroscopy is defined for finite molecules; "
            "it is not computed for a periodic cell"
        )
    cache_hit = bool(getattr(mf, "_pyscf_mobile_cache_hit", False))
    spectroscopy_module.write_progress(
        progress_file,
        stage="scf_done",
        fraction=0.10,
        detail_en=(
            "Reused converged SCF wavefunction"
            if cache_hit
            else "SCF converged; preparing Hessian"
        ),
        detail_zh=(
            "已复用缓存的 SCF 波函数，准备 Hessian"
            if cache_hit
            else "SCF 已收敛，正在准备解析 Hessian"
        ),
    )
    analysis = spectroscopy_module.run_ir(mf, atoms, params)
    wall_ms = (time.perf_counter() - start) * 1000.0
    return {
        "ok": True,
        "method": f"{method}/{basis}",
        "energy": round(float(mf.e_tot), 10),
        "wallTimeMs": round(wall_ms, 3),
        "scfCacheHit": cache_hit,
        **analysis,
    }


def run_nmr(params: dict) -> dict:
    """First-principles GIAO 1H and 13C NMR chemical shifts."""
    start = time.perf_counter()
    if periodic.is_periodic(params):
        raise ValueError(
            "GIAO NMR spectroscopy is defined for finite molecules; "
            "it is not computed for a periodic cell"
        )
    mf, atoms, basis, method, _log = _run_mean_field(params)
    if _is_periodic(mf):
        raise ValueError(
            "GIAO NMR spectroscopy is defined for finite molecules; "
            "it is not computed for a periodic cell"
        )
    analysis = spectroscopy_module.run_nmr(mf, atoms, params)
    wall_ms = (time.perf_counter() - start) * 1000.0
    return {
        "ok": True,
        "method": f"{method}/{basis}",
        "energy": round(float(mf.e_tot), 10),
        "wallTimeMs": round(wall_ms, 3),
        **analysis,
    }


def analyse_geometry(params: dict) -> dict:
    atoms = _coerce_atoms(params["atoms"])
    return {"ok": True, **geometry.describe(atoms)}


def run_natural_population(params: dict) -> dict:
    """Natural orbital analysis for an existing wavefunction.

    Standalone so the analysis can be asked for directly, without re-running
    the mean field that produced the density.  Returns the NAO/NPA charges, the
    per-orbital detail and the Wiberg bond orders, all from one NAO
    transformation.  ``include`` accepts the same ``_skip_population`` switch as
    the SCF entry points.
    """
    start = time.perf_counter()
    mf, atoms, basis, method, _log = _run_mean_field(params)
    wall_ms = (time.perf_counter() - start) * 1000.0
    analysis = natural_orbitals.analyze(mf, atoms)
    if analysis["npa"] is None:
        raise ValueError("natural orbital analysis is unavailable for this wavefunction")
    return {
        "ok": True,
        "method": f"{method}/{basis}",
        "energy": round(float(mf.e_tot), 10),
        "wallTimeMs": round(wall_ms, 3),
        **analysis,
    }


def run_wiberg(params: dict) -> dict:
    """Wiberg-Mayer bond orders in the NAO basis for an existing wavefunction."""
    start = time.perf_counter()
    mf, atoms, basis, method, _log = _run_mean_field(params)
    wall_ms = (time.perf_counter() - start) * 1000.0
    bonds = natural_orbitals.wiberg_bond_orders(mf, atoms)
    if bonds is None:
        raise ValueError("Wiberg bond orders are unavailable for this wavefunction")
    return {
        "ok": True,
        "method": f"{method}/{basis}",
        "energy": round(float(mf.e_tot), 10),
        "wallTimeMs": round(wall_ms, 3),
        **bonds,
    }


def run_intrinsic_localization(params: dict) -> dict:
    """Pipek-Mezey, Foster-Boys or Edmiston-Ruedenberg localised orbitals.

    ``kind`` selects the objective: ``"pm-mulliken"``, ``"pm-lowdin"``,
    ``"boys"`` or ``"er"``.  These are the intrinsic methods, which optimise a
    property of the occupied orbitals directly, as opposed to the JANPA
    LPO/CLPO orbitals that ``run_localized_orbitals`` returns and which are
    built from natural atomic orbitals.

    The objective is read from ``kind`` rather than ``method`` because
    ``method`` is the mean-field reference (RHF, B3LYP, ...) throughout this
    module.
    """
    start = time.perf_counter()
    mf, atoms, basis, method, _log = _run_mean_field(params)
    wall_ms = (time.perf_counter() - start) * 1000.0
    variant = str(params.get("kind", "pm-mulliken")).lower()
    result = orbital_localization.localize(mf, atoms, method=variant)
    if result is None:
        raise ValueError("orbital localisation is unavailable for this wavefunction")
    return {
        "ok": True,
        "method": f"{method}/{basis}",
        "energy": round(float(mf.e_tot), 10),
        "wallTimeMs": round(wall_ms, 3),
        **result,
    }


def _coefficient_blocks(mf) -> list[np.ndarray]:
    """The MO coefficient matrices, one per spin channel.

    A closed-shell reference stores one ``(nao, nmo)`` block.  An unrestricted
    one stores the alpha and beta blocks stacked, as ``(2, nao, nmo)`` or a
    tuple of two ``(nao, nmo)`` arrays, and the energy ladder the app shows is
    those blocks concatenated in that order, so an index past the first block
    selects from the second.
    """
    coefficients = mf.mo_coeff
    if isinstance(coefficients, (tuple, list)):
        return [np.asarray(block, dtype=float) for block in coefficients]
    stacked = np.asarray(coefficients, dtype=float)
    if stacked.ndim == 3:
        return [stacked[spin] for spin in range(stacked.shape[0])]
    return [stacked]


def _orbital_column(mf, index: int) -> np.ndarray:
    """The AO coefficients of one canonical orbital, as a 1-D column.

    The spin blocks are separated by ``_coefficient_blocks``, so an index into
    the second block picks the right orbital rather than being read against the
    first block's shape and then failing on the shape check.
    """
    blocks = _coefficient_blocks(mf)
    per_block = blocks[0].shape[1]
    if not 0 <= index < per_block * len(blocks):
        raise ValueError(
            f"orbital index {index} outside 0..{per_block * len(blocks) - 1}")
    spin, column = divmod(index, per_block)
    result = blocks[spin][:, column]
    if result.ndim > 1:
        result = result[:, 0]
    return result


def _angular_groups(mol) -> dict[tuple[int, str, str], list[int]]:
    """The AO indices belonging to each ``(atom, element, angular momentum)``.

    Grouped by angular momentum -- s, p, d, f -- and deliberately not by the
    shell label ``ao_labels`` returns.  That label's leading number is a
    per-angular-momentum counter starting at ``l + 1``, not a principal quantum
    number: a split-valence basis puts two genuine valence p shells on oxygen,
    and PySCF numbers them ``2p`` and ``3p``.  Reporting the second as ``3p``
    would name a high-lying atomic orbital the wavefunction does not contain,
    which is a wrong chemical statement rather than a rounding detail.  Both are
    valence 2p functions, so they are summed under ``p``.

    Read from ``mol._bas`` rather than parsed from the labels, matching how
    ``natural_orbitals`` builds its own layout: the label's letter is a
    formatting choice, while the angular momentum is the number PySCF
    integrates with.
    """
    letters = "spdfghik"
    groups: dict[tuple[int, str, str], list[int]] = {}
    index = 0
    for shell in mol._bas:
        atom = int(shell[0])
        angular = int(shell[1])
        functions = int(shell[3]) * (2 * angular + 1)
        # A function beyond the letters PySCF names is still counted, under its
        # own angular momentum, so the shares keep summing to 100 rather than
        # silently losing that population.
        label = letters[angular] if angular < len(letters) else f"l={angular}"
        key = (atom, str(mol.atom_symbol(atom)), label)
        groups.setdefault(key, []).extend(range(index, index + functions))
        index += functions
    return groups


def _compose_column(column: np.ndarray, weighted: np.ndarray,
                    groups: dict[tuple[int, str, str], list[int]],
                    threshold: float) -> dict:
    """One orbital's components, strongest first, and the signed total.

    ``weighted`` is ``S @ C`` for the block ``column`` came from; passing it in
    lets the caller compute it once for every orbital rather than once each.
    """
    populations = column * weighted
    entries = []
    for (atom, element, angular), indices in groups.items():
        share = float(populations[indices].sum()) * 100.0
        entries.append({
            "atom": atom,
            "element": element,
            "angular": angular,
            "percent": round(share, 2),
        })
    entries.sort(key=lambda entry: abs(entry["percent"]), reverse=True)
    kept = [entry for entry in entries if abs(entry["percent"]) >= threshold]
    return {
        "components": kept or entries[:1],
        "total": round(sum(entry["percent"] for entry in entries), 2),
    }


def _column_composition(mf, column: np.ndarray, threshold: float = 1.0) -> dict | None:
    """The composition of a single orbital, given its AO coefficients."""
    try:
        overlap = np.asarray(mf.get_ovlp(), dtype=float)
        groups = _angular_groups(mf.mol)
    except Exception:
        return None
    if not groups:
        return None
    column = np.asarray(column, dtype=float)
    return _compose_column(column, overlap @ column, groups, threshold)


def _orbital_compositions(mf, threshold: float = 1.0) -> dict | None:
    """What each orbital is made of: which atom, which angular momentum, what share.

    The share is the Mulliken population of the orbital summed over one atom's
    functions of one angular momentum, as a percentage.  Water's HOMO comes out
    as the oxygen ``p`` lone pair it is; a delocalised ring orbital comes out as
    the per-carbon share.

    Only the angular momentum is reported, never a principal number.  The shell
    label PySCF prints carries a counter that restarts for each angular
    momentum, so a split-valence oxygen is labelled ``2p`` and ``3p`` for two
    functions that are both valence 2p; a label like ``O 3p`` would assert an
    atomic orbital the basis does not have.  See ``_angular_groups``.

    Signed, not absolute.  Because ``C^T S C = I``, the sum of every per-AO
    Mulliken population over the whole basis is exactly one per orbital, so the
    reported shares add to 100%.  Taking magnitudes elementwise would let a
    small negative overlap term push that total past 100 and break the one
    invariant that makes the numbers readable as a share.  A negative share is
    a real antibonding contribution and is reported as one.

    ``threshold`` drops the components below that percentage from the list --
    a delocalised orbital over a dozen atoms otherwise reports a dozen entries
    of a fraction of a percent.  The largest component is always kept, so a
    long list is trimmed to the ones that identify the orbital and never to
    nothing.
    """
    try:
        overlap = np.asarray(mf.get_ovlp(), dtype=float)
        groups = _angular_groups(mf.mol)
    except Exception:
        return None
    if not groups:
        return None

    per_orbital = []
    core_flags: list[bool] = []
    mo_occ = np.asarray(mf.mo_occ, dtype=float)
    for block in _coefficient_blocks(mf):
        # ``(S C)_mu,i * C_mu,i`` is the Mulliken population of AO mu in
        # orbital i, so one matrix product covers every orbital at once.
        weighted = overlap @ block
        # Classified per block, so an unrestricted reference gets a core count
        # for each spin rather than one shared between them.
        core_flags.extend(core_orbitals.core_flags(mf, block, mo_occ))
        for index in range(block.shape[1]):
            per_orbital.append(
                _compose_column(block[:, index], weighted[:, index], groups, threshold))

    # Attached here rather than inside ``_compose_column`` because the flags come
    # from the whole block at once, not from one column.
    for entry, is_core in zip(per_orbital, core_flags):
        entry["isCore"] = is_core

    return {
        "threshold": threshold,
        # One entry per orbital, in the ladder's own order, so index i here is
        # orbital i on the chart.
        "orbitals": per_orbital,
        # The viewer's "valence only" option reads these.  The indices are into
        # the full ladder, not into a filtered copy, so a button built from one
        # still addresses the orbital it names.
        "valenceOrbitals": [i for i, is_core in enumerate(core_flags) if not is_core],
        "coreOrbitals": [i for i, is_core in enumerate(core_flags) if is_core],
    }


def run_orbital_surface(params: dict) -> dict:
    """The isosurface of one orbital, for the 3D viewer.

    Returns a triangle mesh in absolute ångström, in the same frame as the
    molecule the app is already drawing, so the Swift side can add it to the
    existing ball-and-stick scene and have it land in the right place.

    ``source`` picks what to draw.  ``"mo"`` is a canonical molecular orbital,
    indexed the way the energy ladder numbers them.  Any of the intrinsic
    localisation methods (``"pm-mulliken"``, ``"pm-lowdin"``, ``"boys"``,
    ``"er"``) draws a localised occupied orbital instead, which is the picture
    that reads as a bond or a lone pair rather than as a delocalised MO.

    ``isovalue`` is the amplitude the envelope is drawn at, as a fraction of the
    orbital's own peak.  Both lobes are returned, as separate meshes: an orbital
    is signed, and the two phases are what the picture has to show.
    """
    start = time.perf_counter()
    mf, atoms, basis, method, _log = _run_mean_field(params)
    index = int(params.get("index", 0))
    source = str(params.get("source", "mo")).lower()
    points = int(params.get("pointsPerAxis", 40))
    # A fraction of the peak rather than an absolute amplitude: orbitals differ
    # in scale by orders of magnitude between basis sets, and a fixed absolute
    # isovalue would give an empty picture for one and a ball for another.
    fraction = float(params.get("isovalue", 0.05))
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"isovalue must be a fraction in (0, 1), not {fraction}")

    if source == "mo":
        column = _orbital_column(mf, index)
        label = f"MO {index + 1}"
        energies = np.asarray(mf.mo_energy, dtype=float).ravel()
        occupations = np.asarray(mf.mo_occ, dtype=float).ravel()
        orbital_energy = float(energies[index])
        occupation = float(occupations[index])
    elif source in orbital_localization.METHODS:
        column, spin_channel = _localized_column(mf, atoms, source, index)
        label = f"LMO {index + 1}"
        # A localised occupied orbital carries one electron pair, so its energy
        # is not a single MO eigenvalue; the diagonal Fock element is the
        # meaningful one and is what the panel shows.  An unrestricted
        # reference has one Fock matrix per spin, so the channel matters.
        fock = _fock_for_spin(mf, spin_channel)
        orbital_energy = float(column @ fock @ column)
        # An unrestricted reference stores alpha and beta as separate orbitals,
        # each holding one electron; a restricted one pairs them and reports two.
        occupations = orbital_localization.localized_orbital_occupations(mf)
        occupation = occupations[index] if index < len(occupations) else 2.0
    else:
        raise ValueError(f"unknown orbital source: {source!r}")

    values, origin, step, peak, clipped = _fitted_orbital_values(
        mf, atoms, column, points, fraction)
    if peak <= 0:
        raise ValueError("the selected orbital is zero everywhere on the grid")
    level = fraction * peak

    # The two phases.  Each is the isosurface of a field whose enclosed region
    # is the lobe in question, so they are extracted independently and coloured
    # differently by the viewer.
    positive = orbital_surface.isosurface(
        values, values.shape, np.asarray(origin), np.asarray(step), level
    )
    negative = orbital_surface.isosurface(
        -values, values.shape, np.asarray(origin), np.asarray(step), level
    )

    wall_ms = (time.perf_counter() - start) * 1000.0
    return {
        "ok": True,
        "method": f"{method}/{basis}",
        "energy": round(float(mf.e_tot), 10),
        "wallTimeMs": round(wall_ms, 3),
        "source": source,
        "index": index,
        "label": label,
        "orbitalEnergy": round(orbital_energy, 8),
        "occupation": round(occupation, 6),
        "nBasis": int(mf.mol.nao_nr()),
        # The composition of the orbital actually drawn, which for a localised
        # source is not one of the canonical orbitals the run payload carries.
        "composition": _column_composition(mf, column),
        # Whether the drawn orbital is core, and which orbitals of this same
        # source are valence.  A localised source cannot answer that from the
        # run payload, because its columns come out of a rotation rather than
        # out of the SCF, so the viewer's "valence only" list is built from this.
        "isCore": bool(core_orbitals.core_flags(
            mf, column.reshape(-1, 1), np.array([occupation]))[0]),
        "valenceOrbitals": _source_valence_indices(mf, source),
        "pointsPerAxis": points,
        # The grid the surface was actually sampled on, which exceeds
        # ``pointsPerAxis`` when a diffuse orbital forced the box to grow: the
        # request is a floor on the resolution, not a cap.  ``gridStep`` is the
        # coarsest axis's spacing in ångström -- the box is rectangular, so the
        # axes can differ, and the widest one is what the faceting shows.
        "gridPointsPerAxis": int(values.shape[0]),
        "gridStep": round(max(float(v) for v in step), 6),
        "gridOrigin": [round(float(v), 6) for v in origin],
        "isovalue": round(level, 8),
        "isovalueFraction": fraction,
        "peak": round(peak, 8),
        # True only when the sampling box hit its ceiling while a face was still
        # above the isovalue, so the envelope is cut off by the grid rather than
        # closed by the field.  The viewer warns instead of drawing a shell that
        # spans the box.
        "clipped": clipped,
        "positive": positive,
        "negative": negative,
        "triangles": (len(positive["indices"]) + len(negative["indices"])) // 3,
    }


#: The absolute density, in electrons per cubic Bohr, the 3D density view draws
#: its single surface at.  Absolute rather than a fraction of the peak, unlike
#: the orbital viewer: the peak density sits on a nucleus and varies by orders
#: of magnitude between elements and bases, so a fraction of it would draw a
#: picture whose meaning changed with the molecule.  This value is the familiar
#: "molecular envelope" contour a chemistry textbook uses -- low enough that one
#: closed surface wraps the whole molecule.
DENSITY_CONTOUR = 0.002

#: How far past the atoms the density box starts, and the most it may grow while
#: chasing the surface.  A diffuse cloud can reach several ångström out; past
#: this the box is large enough that the spacing has coarsened more than the
#: extra completeness is worth.
_DENSITY_PADDING = 3.0
_MAX_DENSITY_PADDING = 9.0

#: Ceiling on the density surface's sampling resolution, for the same reason as
#: the orbital viewer's: the cube is cubic in this number, so it bounds the peak
#: memory and time of the RPC on a phone.
_MAX_DENSITY_POINTS_PER_AXIS = 56


def _density_vertex_colours(mf, atoms: list[dict], vertices: list) -> dict:
    """The electron density each surface vertex is coloured by, and its range.

    The surface is drawn at one absolute contour, so the density *on* the
    surface is the same everywhere by construction and colouring a vertex by the
    field at that vertex would paint the whole surface one flat colour.  What
    varies across the surface is which atom the density belongs to, and the
    quantity that answers "how much density is here" is the density at that
    atom's own nucleus: the O nucleus of water carries 291 e/bohr^3 against the
    H nucleus's 0.25, so a surface region over oxygen is genuinely far denser
    than one over hydrogen.

    The atomic blocks of the density matrix partition the basis functions, so
    ``rho_a(R_a) = sum_{i,j in a} ao_i(R_a) D_ij ao_j(R_a)`` is atom ``a``'s own
    electrons at its own nucleus, with no double counting.

    The vertex colour is those nuclear densities blended in the logarithm, and
    the blend is weighted by the inverse square of the distance to each atom.
    The logarithm, because the densities span three orders of magnitude and a
    linear blend would put every light atom within a rounding error of the
    heaviest.  Inverse-square distance rather than the atomic blocks' share of
    the local density: the blocks are exact but their *ratio* far from the
    nuclei is a ratio of small, nearly cancelling numbers, and it swings hard
    enough between neighbouring vertices to band the surface -- measured on
    water at a 0.24 ångström grid step, it moved a quarter of the way along the
    ramp in one step.  Distance weighting is smooth, is exact at each nucleus
    (the weight there is unbounded, so the vertex takes that atom's own value),
    and being a convex combination in the logarithm it can never leave the range
    of the nuclear densities.
    """
    from .elements import BY_SYMBOL

    count = len(vertices)
    if count == 0:
        atoms_json = [
            {
                "index": index,
                "element": str(atom["element"]),
                "color": getattr(BY_SYMBOL.get(str(atom["element"])), "color", "#808080"),
                "nucleusDensity": 0.0,
            }
            for index, atom in enumerate(atoms)
        ]
        return {"atoms": atoms_json, "vertexDensity": [], "densityRange": [0.0, 0.0]}

    ranges = _ao_ranges(mf)
    dm = np.asarray(mf.make_rdm1(), dtype=float)
    if dm.ndim == 3:  # unrestricted references carry alpha/beta blocks
        dm = dm[0] + dm[1]
    coords = np.asarray(vertices, dtype=float).reshape(-1, 3)
    centres = geometry.atoms_to_coords(atoms)

    # The density each atom's electrons carry at that atom's own nucleus.
    nucleus_density = np.zeros(len(ranges), dtype=float)
    for index, (first, last) in enumerate(ranges):
        # ``eval_gto`` reads its argument in Bohr, as everywhere else in this file.
        ao = mf.mol.eval_gto(
            "GTOval", (centres[index:index + 1] / _BOHR_TO_ANGSTROM))[0]
        column = ao[first:last]
        nucleus_density[index] = float(column @ dm[first:last, first:last] @ column)

    atoms_json = [
        {
            "index": index,
            "element": str(atom["element"]),
            "color": getattr(BY_SYMBOL.get(str(atom["element"])), "color", "#808080"),
            "nucleusDensity": round(float(nucleus_density[index]), 8),
        }
        for index, atom in enumerate(atoms)
    ]

    positive = nucleus_density[nucleus_density > 0.0]
    floor = float(positive.min()) if positive.size else 1.0
    log_nucleus = np.log(np.maximum(nucleus_density, floor))

    # Inverse-square distance weights.  The floor keeps a vertex sitting exactly
    # on a nucleus from dividing by zero, and is far below any real interatomic
    # spacing, so it only ever bites on the nucleus itself.
    distances = np.linalg.norm(coords[:, None, :] - centres[None, :, :], axis=2)
    weights = 1.0 / np.maximum(distances, 1e-3) ** 2
    weights /= weights.sum(axis=1, keepdims=True)
    vertex_density = np.exp(weights @ log_nucleus)

    finite = vertex_density[np.isfinite(vertex_density) & (vertex_density > 0.0)]
    low = float(finite.min()) if finite.size else 0.0
    high = float(finite.max()) if finite.size else 0.0

    return {
        "atoms": atoms_json,
        "vertexDensity": [round(float(value), 8) for value in vertex_density],
        "densityRange": [round(low, 8), round(high, 8)],
    }



def _density_vertex_mep(mf, vertices: list[float]) -> dict:
    """Exact molecular electrostatic potential (MEP/ESP) at every surface vertex.

    Evaluates V(r) = sum_A Z_A / |r - R_A| - Tr(P * <mu | 1/|r - r'| | nu>)
    in atomic units (Hartree per elementary charge, Ha/e) using PySCF's
    vectorised ``int1e_grids`` integral in bounded memory chunks.  Negative
    values mark electron-rich regions (e.g. oxygen lone pairs, coloured red in
    WebMO); positive values mark electron-poor regions (e.g. hydrogens, blue).
    """
    if not vertices:
        return {"vertexPotential": [], "potentialRange": [0.0, 0.0]}

    coords_bohr = np.asarray(vertices, dtype=float).reshape(-1, 3) / _BOHR_TO_ANGSTROM
    mol = mf.mol
    dm = np.asarray(mf.make_rdm1(), dtype=float)
    if dm.ndim == 3:  # unrestricted references carry alpha/beta blocks
        dm = dm[0] + dm[1]

    atom_coords = np.asarray(mol.atom_coords(), dtype=float)
    charges = np.asarray(mol.atom_charges(), dtype=float)
    dists = np.linalg.norm(coords_bohr[:, None, :] - atom_coords[None, :, :], axis=2)
    v_nuc = np.sum(charges[None, :] / np.maximum(dists, 1e-6), axis=1)

    n_pts = len(coords_bohr)
    v_elec = np.empty(n_pts, dtype=float)
    chunk = 256
    for start in range(0, n_pts, chunk):
        pts = coords_bohr[start:start + chunk]
        ints = mol.intor("int1e_grids", grids=pts)
        v_elec[start:start + chunk] = -np.einsum("gij,ij->g", ints, dm)

    mep = v_nuc + v_elec
    finite = mep[np.isfinite(mep)]
    low = float(finite.min()) if finite.size else 0.0
    high = float(finite.max()) if finite.size else 0.0
    return {
        "vertexPotential": [round(float(value), 6) for value in mep],
        "potentialRange": [round(low, 6), round(high, 6)],
    }


def run_density_surface(params: dict) -> dict:
    """The total electron density as one isosurface, coloured by density.

    The picture is a single closed surface wrapping the molecule, not a set of
    nested shells: the surface is the contour of the total density at one
    absolute level, and its colour says how much density the molecule carries
    over each part of it.  That removes the one real failure mode of the shell
    version -- with several translucent shells at the same render order, an
    outer shell hides the inner ones from most angles, so only part of the
    colouring is visible.

    The colour is the density at each atom's own nucleus, blended across the
    surface; see ``_density_vertex_colours`` for why the contour's own value
    cannot be the quantity shown.  The Swift side runs that value through a
    red-to-blue ramp, so a region over a heavy atom reads hot and one over
    hydrogen reads cool.

    ``level`` is the contour, in electrons per cubic Bohr.  A low value wraps
    the whole molecule in one surface; a high one tightens onto the atoms and
    eventually breaks into separate lobes.

    The box is fitted so the surface does not meet a wall, exactly as the
    orbital viewer fits its box to its isosurface: a surface that meets the box
    wall is closed against that wall by the marching step and reads as a shape
    spanning the whole box rather than as a cloud around the molecule.  The
    resolution is held at the atoms'-box spacing as the box grows, up to a
    ceiling, because the cost is cubic in the point count and this runs on a
    phone.  ``clipped`` reports when the ceiling was reached with the surface
    still touching a wall.

    Vertices are in absolute ångström, in the same frame as the atoms, so the
    Swift side adds the surface to the ball-and-stick scene without a transform.
    """
    start = time.perf_counter()
    mf, atoms, basis, method, _log = _run_mean_field(params)
    level = float(params.get("level", DENSITY_CONTOUR))
    if level <= 0.0:
        raise ValueError(f"level must be a positive density, not {level}")
    points = int(params.get("pointsPerAxis", 40))
    if points < 8:
        raise ValueError(f"pointsPerAxis must be at least 8, not {points}")

    coords = geometry.atoms_to_coords(atoms)
    # The spacing of the box that fits the atoms, which the resolution should
    # stay at as the box grows to contain the surface.
    span = float(np.ptp(coords, axis=0).max()) + 2.0 * _DENSITY_PADDING
    target_step = span / max(points - 1, 1)

    padding = _DENSITY_PADDING
    while True:
        width = float(np.ptp(coords, axis=0).max()) + 2.0 * padding
        grid_points = min(int(np.ceil(width / target_step)) + 1, _MAX_DENSITY_POINTS_PER_AXIS)
        grid_points = max(grid_points, points)
        values, origin, step = _density_values(mf, atoms, grid_points, padding)
        peak = float(values.max())
        if peak <= 0.0:
            raise ValueError("the density is zero everywhere on the grid")
        faces = (values[0], values[-1], values[:, 0], values[:, -1],
                 values[:, :, 0], values[:, :, -1])
        if max(float(np.abs(face).max()) for face in faces) < level:
            break
        if padding >= _MAX_DENSITY_PADDING:
            break
        padding = min(padding * 1.5, _MAX_DENSITY_PADDING)
    clipped = max(float(np.abs(face).max()) for face in faces) >= level

    mesh = orbital_surface.isosurface(
        values, values.shape, np.asarray(origin), np.asarray(step), level)
    colours = _density_vertex_colours(mf, atoms, mesh["vertices"])
    mep = _density_vertex_mep(mf, mesh["vertices"])

    wall_ms = (time.perf_counter() - start) * 1000.0
    return {
        "ok": True,
        "method": f"{method}/{basis}",
        "energy": round(float(mf.e_tot), 10),
        "wallTimeMs": round(wall_ms, 3),
        "nElectrons": int(mf.mol.nelectron),
        "nBasis": int(mf.mol.nao_nr()),
        "peak": round(peak, 8),
        "level": level,
        "pointsPerAxis": points,
        "gridPointsPerAxis": int(values.shape[0]),
        "gridStep": round(max(float(v) for v in step), 6),
        "gridOrigin": [round(float(v), 6) for v in origin],
        "clipped": clipped,
        "atoms": colours["atoms"],
        "vertexDensity": colours["vertexDensity"],
        "densityRange": colours["densityRange"],
        "vertexPotential": mep["vertexPotential"],
        "potentialRange": mep["potentialRange"],
        "triangles": len(mesh["indices"]) // 3,
        **mesh,
    }


def _source_valence_indices(mf, source: str) -> list[int]:
    """Which orbitals of ``source`` are valence, as indices into that source.

    For a canonical source this is the same list the run payload carries.  For a
    localised one the columns have to be produced before they can be classified,
    and producing them is the expensive part of drawing a localised orbital, so
    the classification rides along with the surface the viewer already asked
    for.  A failure to classify leaves the list empty, which the viewer reads as
    "no filtering available" rather than as "everything is core".
    """
    try:
        if source == "mo":
            return core_orbitals.valence_indices(
                mf, np.asarray(mf.mo_coeff, dtype=float),
                np.asarray(mf.mo_occ, dtype=float))
        # The whole localised set is needed, not the single column the viewer
        # draws, because the classification compares the columns with each other.
        coefficients, _sweeps, _objective = orbital_localization.localize_coefficients(
            mf, method=source)
        return core_orbitals.valence_indices(
            mf, np.asarray(coefficients, dtype=float),
            orbital_localization.localized_orbital_occupations(mf))
    except Exception:
        return []


def run_localized_orbitals(params: dict) -> dict:
    """Localised property-optimised orbitals for an existing wavefunction.

    ``kind`` selects JANPA's two variants: ``"clpo"`` for the chemist's orbitals
    that keep lone pairs on their own atom, ``"lpo"`` for the plain
    property-optimised ones.  Defaults to CLPO, the one that reads as a Lewis
    structure.
    """
    start = time.perf_counter()
    mf, atoms, basis, method, _log = _run_mean_field(params)
    wall_ms = (time.perf_counter() - start) * 1000.0
    kind = str(params.get("kind", "clpo")).lower()
    if kind not in ("clpo", "lpo"):
        raise ValueError(f"kind must be 'clpo' or 'lpo', not {kind!r}")
    result = localized_orbitals.localized_orbitals(mf, atoms, kind=kind)
    if result is None:
        raise ValueError("localised orbital analysis is unavailable for this wavefunction")
    return {
        "ok": True,
        "method": f"{method}/{basis}",
        "energy": round(float(mf.e_tot), 10),
        "wallTimeMs": round(wall_ms, 3),
        **result,
    }


def dispatch(method: str, params: dict) -> dict:
    """Route a request to the matching handler."""
    if method == "elements":
        from .elements import all_elements

        return {"ok": True, "elements": all_elements()}
    if method == "presets":
        return {
            "ok": True,
            "presets": presets(),
            "basisSets": list(BASIS_SETS),
            "periodicBasisSets": list(PERIODIC_BASIS_SETS),
            "functionals": list(FUNCTIONALS),
            "methods": list(METHODS),
        }
    if method == "status":
        return {"ok": True, **engine_status()}
    if method == "diagnostics":
        return diagnostics()
    if method == "openmp":
        from .omp_probe import openmp_report

        return {"ok": True, **openmp_report()}
    if method == "threads":
        # Read when "threads" is absent, set when it is present. A single method
        # for both keeps the two directions from drifting apart.
        return num_threads(params.get("threads"))

    handlers = {
        "scf": run_scf,
        "dft": run_scf,
        "mp2": run_mp2,
        "ccsd": run_ccsd,
        "bond_scan": run_bond_scan,
        "geometry": analyse_geometry,
        "nbo": run_natural_population,
        "wiberg": run_wiberg,
        # E(2) is the name NBO users ask for; "perturbation" is the same
        # analysis spelled out, so a caller that prefers the long form is not
        # sent looking for it under the wrong name.
        "e2": run_e2,
        "perturbation": run_e2,
        "ezreson": run_ezreson,
        "resonance": run_ezreson,
        "ir": run_ir,
        "nmr": run_nmr,
        # The method name is the default variant, so "lpo" does not need an
        # explicit kind while "clpo" can still be asked for anything.
        "lpo": lambda params: run_localized_orbitals({**params, "kind": params.get("kind", "lpo")}),
        "clpo": lambda params: run_localized_orbitals({**params, "kind": params.get("kind", "clpo")}),
        # The intrinsic methods, each named after its objective.  The objective
        # travels in "kind" because "method" is the mean-field reference here.
        "pm": run_intrinsic_localization,
        "pipek_mezey": run_intrinsic_localization,
        "boys": lambda params: run_intrinsic_localization({**params, "kind": "boys"}),
        "er": lambda params: run_intrinsic_localization({**params, "kind": "er"}),
        "optimise": run_geometry_optimisation,
        "orbital_surface": run_orbital_surface,
        "density_surface": run_density_surface,
        "cleanup_molecule": run_cleanup_molecule,
    }
    if method not in handlers:
        raise ValueError(f"unknown method: {method!r}")
    return handlers[method](params or {})


def handle(request: dict) -> dict:
    """Execute one JSON-RPC style request, never raising."""
    req_id = request.get("id")
    method = request.get("method", "")
    params = request.get("params") or {}
    try:
        payload = dispatch(str(method), params)
        return {"jsonrpc": "2.0", "id": req_id, "result": payload}
    except EngineUnavailable as exc:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32001, "message": str(exc), "data": {"kind": "unavailable"}},
        }
    except Exception as exc:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32000,
                "message": f"{type(exc).__name__}: {exc}",
                "data": {"kind": "execution", "traceback": traceback.format_exc()[-2000:]},
            },
        }


def _main() -> int:
    """CLI entry point: read one JSON request from stdin, write one response."""
    import json
    import sys

    raw = sys.stdin.read()
    try:
        request = json.loads(raw)
    except json.JSONDecodeError as exc:
        sys.stdout.write(
            json.dumps(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"parse error: {exc}"}}
            )
        )
        return 1
    sys.stdout.write(json.dumps(handle(request)))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
