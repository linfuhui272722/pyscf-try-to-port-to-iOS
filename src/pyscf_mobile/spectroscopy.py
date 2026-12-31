"""First-principles IR and GIAO NMR spectroscopy for PySCF Mobile.

- IR: analytical Hessian + ``pyscf.hessian.thermo.harmonic_analysis`` +
  exact analytical dipole derivatives (``int1e_irp`` + CPHF ``mo1``)
  for IR intensities (km/mol), internal-coordinate normal-mode assignment,
  and realistic reversed-axis %T Lorentzian spectra.
- NMR: exact gauge-invariant GIAO nuclear magnetic shielding tensors for
  RHF and RKS DFT using libcint GIAO integrals and ``pyscf.scf.cphf``,
  referenced to tetrahedral TMS computed at the exact same method/XC/basis/
  solvent (cached), with equivalence grouping, vicinal n+1 multiplicity,
  and 2D structural coordinates for on-structure ppm annotation.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# (e / sqrt(amu))^2 -> km/mol:
# N_A * pi / (3 * c^2 * 4*pi*eps0) in SI, evaluated in atomic units & amu.
_IR_INTENSITY_FACTOR = 974.88011

# Fine-structure constant squared * 1e6 -> shielding tensor in ppm.
_ALPHA_FINE = 1.0 / 137.035999084
_SHIELDING_PPM = (_ALPHA_FINE ** 2) * 1e6

# Single-bond covalent radii (Angstrom) for topology & mode classification.
_COVALENT_RADII: dict[str, float] = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84,
    "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "Ne": 0.58,
    "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07,
    "S": 1.05, "Cl": 1.02, "Ar": 1.06, "K": 2.03, "Ca": 1.76,
    "Br": 1.20, "I": 1.39,
}

# Standard tetrahedral TMS (Si(CH3)4) geometry in Angstrom (Td symmetry).
def _sym(atom: dict[str, Any]) -> str:
    return str(atom.get("element") or atom.get("symbol") or "")


def _xyz(atom: dict[str, Any]) -> list[float]:
    if "xyz" in atom:
        return [float(v) for v in atom["xyz"]]
    return [float(atom["x"]), float(atom["y"]), float(atom["z"])]


def _tms_atoms() -> list[dict[str, Any]]:
    r_sic = 1.875
    r_ch = 1.093
    s = 1.0 / math.sqrt(3.0)
    dirs = [
        np.array([s, s, s]),
        np.array([s, -s, -s]),
        np.array([-s, s, -s]),
        np.array([-s, -s, s]),
    ]
    atoms: list[dict[str, Any]] = [
        {"element": "Si", "xyz": [0.0, 0.0, 0.0]}
    ]
    for d in dirs:
        c_pos = d * r_sic
        atoms.append({"element": "C", "xyz": [float(c_pos[0]), float(c_pos[1]), float(c_pos[2])]})
        # Build 3 tetrahedral C-H directions around axis d (cos(109.47) = -1/3)
        ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(d, ref)
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        cos_t = 1.0 / 3.0
        sin_t = math.sqrt(8.0) / 3.0
        for k in range(3):
            phi = 2.0 * math.pi * k / 3.0 + math.pi / 6.0
            h_dir = cos_t * d + sin_t * (math.cos(phi) * u + math.sin(phi) * v)
            h_pos = c_pos + h_dir * r_ch
            atoms.append({"element": "H", "xyz": [float(h_pos[0]), float(h_pos[1]), float(h_pos[2])]})
    return atoms


# Cache of TMS isotropic shieldings keyed by (method, xc, basis, solvent_key).
_TMS_CACHE: dict[tuple[str, str, str, str], dict[str, float]] = {}


# ---------------------------------------------------------------------------
# Topology & bond-order helpers
# ---------------------------------------------------------------------------

def _find_small_rings(n: int, adj_idx: list[list[int]], max_len: int = 6) -> list[list[int]]:
    """Find unique simple cycles of length 5 or 6 in the molecular graph."""
    rings: list[list[int]] = []
    seen: set[frozenset[int]] = set()
    for start in range(n):
        stack: list[tuple[int, list[int]]] = [(start, [start])]
        while stack:
            curr, path = stack.pop()
            for nb in adj_idx[curr]:
                if nb == start and len(path) in (5, 6):
                    key = frozenset(path)
                    if key not in seen:
                        seen.add(key)
                        rings.append(list(path))
                elif nb > start and nb not in path and len(path) < max_len:
                    stack.append((nb, path + [nb]))
    return rings


def _detect_bonds(
    atoms: list[dict[str, Any]],
    mayer_orders: dict[tuple[int, int], float] | None = None,
) -> list[dict[str, Any]]:
    """Build covalent bond list with continuous, integer, and aromatic Kekulé orders."""
    n = len(atoms)
    coords = np.array([_xyz(a) for a in atoms], dtype=float)
    bonds: list[dict[str, Any]] = []
    bond_lookup: dict[tuple[int, int], dict[str, Any]] = {}

    for i in range(n):
        si = _sym(atoms[i])
        ri = _COVALENT_RADII.get(si, 0.77)
        for j in range(i + 1, n):
            sj = _sym(atoms[j])
            rj = _COVALENT_RADII.get(sj, 0.77)
            dist = float(np.linalg.norm(coords[i] - coords[j]))
            mayer = 0.0
            if mayer_orders is not None:
                mayer = float(mayer_orders.get((i, j), mayer_orders.get((j, i), 0.0)))
            cutoff = (ri + rj) * 1.28 + 0.12
            if dist <= cutoff or (mayer >= 0.45 and dist <= (ri + rj) * 1.55):
                pair = tuple(sorted((si, sj)))
                # Combine Mayer bond order + geometric multiple-bond check
                if mayer >= 2.30 or (pair == ("C", "N") and dist <= 1.20) or (pair == ("C", "C") and dist <= 1.24):
                    int_order = 3
                elif (
                    mayer >= 1.38
                    or (pair == ("C", "O") and dist <= 1.29)
                    or (pair == ("C", "C") and dist <= 1.37)
                    or (pair == ("C", "N") and dist <= 1.31)
                    or (pair == ("N", "O") and dist <= 1.26)
                ):
                    int_order = 2
                else:
                    int_order = 1
                b = {
                    "a": i,
                    "b": j,
                    "distance": round(dist, 4),
                    "mayer": round(mayer, 3) if mayer > 0.0 else float(int_order),
                    "order": int_order,
                    "aromatic": False,
                }
                bonds.append(b)
                bond_lookup[(i, j)] = b

    # Detect planar conjugated 5- and 6-membered aromatic rings and Kekulize 6-rings
    adj_heavy: list[list[int]] = [[] for _ in range(n)]
    for b in bonds:
        if _sym(atoms[b["a"]]) != "H" and _sym(atoms[b["b"]]) != "H":
            adj_heavy[b["a"]].append(b["b"])
            adj_heavy[b["b"]].append(b["a"])

    rings = _find_small_rings(n, adj_heavy, max_len=6)
    for ring in rings:
        if len(ring) != 6:
            continue
        # Check planarity of ring atoms
        pts = coords[ring]
        centered = pts - pts.mean(axis=0)
        _, svals, _ = np.linalg.svd(centered, full_matrices=False)
        rms_oop = float(svals[-1] / math.sqrt(len(ring))) if len(svals) == 3 else 0.0
        if rms_oop > 0.12:
            continue

        # Check ring atoms are C/N and ring bonds have conjugated Mayer order or aromatic length
        ring_bonds: list[dict[str, Any]] = []
        is_arom = True
        for k in range(6):
            u, v = ring[k], ring[(k + 1) % 6]
            if _sym(atoms[u]) not in ("C", "N"):
                is_arom = False
                break
            key = (u, v) if u < v else (v, u)
            b = bond_lookup.get(key)
            if b is None:
                is_arom = False
                break
            if b["mayer"] < 1.15 and b["distance"] > 1.44:
                is_arom = False
                break
            ring_bonds.append(b)

        if is_arom and len(ring_bonds) == 6:
            for k, b in enumerate(ring_bonds):
                b["aromatic"] = True
                # Assign Kekulé alternating double/single bonds (Clayden convention)
                b["order"] = 2 if (k % 2 == 0) else 1

    return bonds


def _topological_symmetry_classes(
    atoms: list[dict[str, Any]],
    bonds: list[dict[str, Any]],
) -> list[int]:
    """Compute Weisfeiler-Lehman topological symmetry classes for NMR equivalence.

    Uses 'ar' for aromatic ring bonds so Kekulé alternation does not break
    true ring symmetry (e.g., phenol ortho/meta pairs stay strictly equivalent).
    """
    n = len(atoms)
    adj_typed: list[list[tuple[int, str]]] = [[] for _ in range(n)]
    for b in bonds:
        btype = "ar" if b.get("aromatic") else str(int(b["order"]))
        adj_typed[b["a"]].append((b["b"], btype))
        adj_typed[b["b"]].append((b["a"], btype))

    colors = [
        (_sym(atoms[i]), len(adj_typed[i]), tuple(sorted(bt for _, bt in adj_typed[i])))
        for i in range(n)
    ]
    # Map tuples to compact ints
    def reindex(vals):
        mapping: dict[Any, int] = {}
        out: list[int] = []
        for v in vals:
            if v not in mapping:
                mapping[v] = len(mapping)
            out.append(mapping[v])
        return out

    c_ids = reindex(colors)
    for _ in range(max(n, 4)):
        next_vals = [
            (c_ids[i], tuple(sorted((bt, c_ids[nb]) for nb, bt in adj_typed[i])))
            for i in range(n)
        ]
        next_ids = reindex(next_vals)
        if next_ids == c_ids:
            break
        c_ids = next_ids
    return c_ids


def _mayer_map(mf, atoms: list[dict[str, Any]]) -> dict[tuple[int, int], float]:
    """Compute Mayer bond order map (i, j) -> float from a converged SCF."""
    try:
        from .engine import _mayer_bond_orders
        res = _mayer_bond_orders(mf, atoms)
        if res and "bonds" in res:
            out: dict[tuple[int, int], float] = {}
            for b in res["bonds"]:
                i, j = int(b["a"]), int(b["b"])
                if i > j:
                    i, j = j, i
                out[(i, j)] = float(b["order"])
            return out
    except Exception:
        pass
    return {}


def _bond_symbol(order: int) -> str:
    if order >= 3:
        return "≡"
    if order == 2:
        return "="
    return "–"


def _canonical_bond_name(sym_a: str, sym_b: str, order: int) -> str:
    """Format bond name in standard chemical order (C before O/N/H, heavy before H)."""
    priority = {"C": 0, "Si": 1, "N": 2, "P": 3, "S": 4, "O": 5, "F": 6, "Cl": 7, "Br": 8, "I": 9, "H": 10}
    pa = priority.get(sym_a, 5)
    pb = priority.get(sym_b, 5)
    if pa > pb or (pa == pb and sym_a > sym_b):
        sym_a, sym_b = sym_b, sym_a
    return f"{sym_a}{_bond_symbol(order)}{sym_b}"


# ---------------------------------------------------------------------------
# IR Spectroscopy
# ---------------------------------------------------------------------------

def _analytical_dipole_deriv(mf, hobj, mo1) -> np.ndarray:
    """Exact analytical d(mu_alpha)/d(R_{A, beta}) in atomic units (e).

    Returns array of shape (natm, 3, 3) indexed as [atom, cart_R, cart_mu].
    """
    mol = mf.mol
    nao = mol.nao
    natm = mol.natm
    aoslices = mol.aoslice_by_atom()
    irp = mol.intor("int1e_irp", comp=9).reshape(3, 3, nao, nao)
    r_ao = mol.intor("int1e_r", comp=3)
    charges = mol.atom_charges()

    dm0 = mf.make_rdm1()
    is_unrestricted = isinstance(dm0, np.ndarray) and dm0.ndim == 3
    dm0_tot = dm0[0] + dm0[1] if is_unrestricted else dm0

    if is_unrestricted:
        mocca = mf.mo_coeff[0][:, mf.mo_occ[0] > 0]
        moccb = mf.mo_coeff[1][:, mf.mo_occ[1] > 0]
        mo1a, mo1b = mo1
    else:
        mocc = mf.mo_coeff[:, mf.mo_occ > 0]

    dmu = np.zeros((natm, 3, 3), dtype=float)
    for A in range(natm):
        _, _, p0, p1 = aoslices[A]
        for beta in range(3):
            if is_unrestricted:
                dm1 = (
                    mo1a[A][beta] @ mocca.T + mocca @ mo1a[A][beta].T
                    + mo1b[A][beta] @ moccb.T + moccb @ mo1b[A][beta].T
                )
            else:
                dm1 = 2.0 * (mo1[A][beta] @ mocc.T + mocc @ mo1[A][beta].T)
            for alpha in range(3):
                dr = np.zeros((nao, nao), dtype=float)
                dr[:, p0:p1] = -irp[alpha, beta, :, p0:p1]
                dr += dr.T
                nuc = float(charges[A]) if alpha == beta else 0.0
                el_int = float(np.einsum("ij,ji->", dm0_tot, dr))
                el_dm = float(np.einsum("ij,ji->", dm1, r_ao[alpha]))
                dmu[A, beta, alpha] = nuc - el_int - el_dm
    return dmu


def _classify_ir_mode(
    mode_cart: np.ndarray,
    freq: float,
    atoms: list[dict[str, Any]],
    bonds: list[dict[str, Any]],
    masses: np.ndarray,
) -> dict[str, Any]:
    """Assign a normal mode to its dominant internal coordinate (bond stretch or bend)."""
    coords = np.array([_xyz(a) for a in atoms], dtype=float)
    n = len(atoms)
    adj: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(n)]
    for b in bonds:
        adj[b["a"]].append((b["b"], b))
        adj[b["b"]].append((b["a"], b))

    # 1. Stretch energy proxy per bond: mu_ij * (u_ij . e_ij)^2
    stretch_scores: list[tuple[float, dict[str, Any]]] = []
    total_stretch = 0.0
    for b in bonds:
        i, j = b["a"], b["b"]
        vec = coords[j] - coords[i]
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            continue
        e_ij = vec / norm
        du = mode_cart[j] - mode_cart[i]
        proj = float(np.dot(du, e_ij))
        mu_ij = (masses[i] * masses[j]) / max(masses[i] + masses[j], 1e-6)
        score = mu_ij * proj * proj
        stretch_scores.append((score, b))
        total_stretch += score

    # 2. Bend energy proxy per angle i-center-k
    bend_scores: list[tuple[float, int, int, int]] = []
    total_bend = 0.0
    for c in range(n):
        nbrs = adj[c]
        if len(nbrs) < 2:
            continue
        for idx1 in range(len(nbrs)):
            i, b1 = nbrs[idx1]
            v1 = coords[i] - coords[c]
            l1 = float(np.linalg.norm(v1))
            if l1 < 1e-6:
                continue
            e1 = v1 / l1
            for idx2 in range(idx1 + 1, len(nbrs)):
                k, b2 = nbrs[idx2]
                v2 = coords[k] - coords[c]
                l2 = float(np.linalg.norm(v2))
                if l2 < 1e-6:
                    continue
                e2 = v2 / l2
                # Transverse relative motion
                du1 = mode_cart[i] - mode_cart[c]
                du2 = mode_cart[k] - mode_cart[c]
                t1 = du1 - np.dot(du1, e1) * e1
                t2 = du2 - np.dot(du2, e2) * e2
                m_eff = min(masses[i], masses[k])
                score = 0.45 * m_eff * float(np.dot(t1, t1) + np.dot(t2, t2))
                bend_scores.append((score, i, c, k))
                total_bend += score

    stretch_scores.sort(key=lambda x: x[0], reverse=True)
    bend_scores.sort(key=lambda x: x[0], reverse=True)

    # Decide stretch vs bend
    is_stretch = total_stretch >= 0.45 * (total_stretch + total_bend) or freq >= 1650.0
    if is_stretch and stretch_scores:
        top_score, top_bond = stretch_scores[0]
        sa = _sym(atoms[top_bond["a"]])
        sb = _sym(atoms[top_bond["b"]])
        order = int(top_bond["order"])
        bond_label = _canonical_bond_name(sa, sb, order)
        # Check if multiple equivalent bonds of the same type stretch together
        same_type = [
            b for sc, b in stretch_scores
            if sc >= 0.35 * top_score
            and _canonical_bond_name(_sym(atoms[b["a"]]), _sym(atoms[b["b"]]), int(b["order"])) == bond_label
        ]
        sym_tag_en = ""
        sym_tag_zh = ""
        if len(same_type) >= 2:
            # Check symmetric vs asymmetric phase
            phases = []
            for b in same_type[:2]:
                vec = coords[b["b"]] - coords[b["a"]]
                vec /= max(float(np.linalg.norm(vec)), 1e-6)
                phases.append(float(np.dot(mode_cart[b["b"]] - mode_cart[b["a"]], vec)))
            if phases[0] * phases[1] < 0:
                sym_tag_en = " asym"
                sym_tag_zh = "反对称"
            else:
                sym_tag_en = " sym"
                sym_tag_zh = "对称"
        is_single = (order == 1 and float(top_bond["mayer"]) < 1.35)
        return {
            "bond": bond_label,
            "motion": "stretch",
            "bondOrder": order,
            "isSingleBond": is_single,
            "assignmentEn": f"{bond_label}{sym_tag_en} stretch",
            "assignmentZh": f"{bond_label} {sym_tag_zh}伸缩".replace("  ", " "),
            "atoms": sorted({top_bond["a"], top_bond["b"]}),
        }

    if bend_scores:
        _, i, c, k = bend_scores[0]
        si, sc_sym, sk = _sym(atoms[i]), _sym(atoms[c]), _sym(atoms[k])
        if si == "H" and sk == "H":
            group = f"{sc_sym}H₂" if sum(1 for nb, _ in adj[c] if _sym(atoms[nb]) == "H") == 2 else f"{sc_sym}H₃"
            if sc_sym == "O":
                group = "H–O–H"
            return {
                "bond": f"{sc_sym}–H",
                "motion": "bend",
                "bondOrder": 1,
                "isSingleBond": True,
                "assignmentEn": f"{group} bend",
                "assignmentZh": f"{group} 弯曲",
                "atoms": sorted({i, c, k}),
            }
        # Check if any bond in this angle is a multiple bond
        b_orders = [b["order"] for nb, b in adj[c] if nb in (i, k)]
        max_ord = max(b_orders) if b_orders else 1
        label = f"{si}–{sc_sym}–{sk}"
        return {
            "bond": label,
            "motion": "bend",
            "bondOrder": max_ord,
            "isSingleBond": max_ord == 1,
            "assignmentEn": f"{label} bend",
            "assignmentZh": f"{label} 弯曲",
            "atoms": sorted({i, c, k}),
        }

    return {
        "bond": "skeletal",
        "motion": "skeletal",
        "bondOrder": 1,
        "isSingleBond": True,
        "assignmentEn": "Skeletal vibration",
        "assignmentZh": "骨架振动",
        "atoms": [],
    }


def write_progress(
    path: str | None,
    stage: str,
    fraction: float,
    detail_en: str,
    detail_zh: str,
) -> None:
    """Atomically write a small JSON progress snapshot for the iOS UI poller."""
    if not path:
        return
    try:
        payload = {
            "stage": stage,
            "fraction": max(0.0, min(1.0, float(fraction))),
            "detailEn": detail_en,
            "detailZh": detail_zh,
            "timestamp": time.time(),
        }
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp_path, path)
    except Exception:
        pass


def run_ir(mf, atoms: list[dict[str, Any]], params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run first-principles harmonic IR frequency & intensity analysis."""
    from pyscf.hessian import thermo

    t0 = time.perf_counter()
    mol = mf.mol
    if mol.natm < 2:
        raise ValueError("IR spectroscopy requires at least 2 atoms.")

    p = params or {}
    quality_raw = str(p.get("irQuality", "fast")).strip().lower()
    is_fast = quality_raw != "precise"
    ir_quality = "fast" if is_fast else "precise"
    progress_file = p.get("progressFile")
    n_coords = 3 * mol.natm

    # Optionally use a lighter DFT integration grid (level=1) during Hessian in
    # fast mode (~1.8x speedup on DFT with ~1-5 cm^-1 typical shift), restoring
    # mf.grids cleanly in finally so the cached SCF wavefunction is untouched.
    orig_grids = None
    swapped_grids = False
    if is_fast and hasattr(mf, "grids") and mf.grids is not None:
        cur_level = getattr(mf.grids, "level", 3)
        if isinstance(cur_level, int) and cur_level > 1:
            from pyscf import dft as _dft
            write_progress(
                progress_file,
                stage="grid",
                fraction=0.11,
                detail_en="Building fast DFT grid (level 1)...",
                detail_zh="正在构建快速 DFT 积分网格（level 1）...",
            )
            g_fast = _dft.gen_grid.Grids(mol)
            g_fast.level = 1
            g_fast.build(with_non0tab=True)
            orig_grids = mf.grids
            mf.grids = g_fast
            swapped_grids = True

    try:
        # Analytical Hessian + CPHF first-order MO response
        hobj = mf.Hessian()
        hobj.verbose = 0
        if hasattr(hobj, "conv_tol"):
            hobj.conv_tol = 1e-6 if is_fast else 1e-9

        # Wrap Hessian stages to capture mo1 (single CPHF solve) and report
        # real-time progress to the UI.
        captured_mo1: list[Any] = []
        orig_make_h1 = hobj.make_h1
        orig_solve_mo1 = hobj.solve_mo1
        orig_partial_hess = hobj.partial_hess_elec

        def _tracked_partial_hess(*args, **kwargs):
            write_progress(
                progress_file,
                stage="hess_elec",
                fraction=0.16,
                detail_en="Evaluating 2nd-order electronic integrals & XC grid...",
                detail_zh="正在计算二阶电子积分与 DFT 网格导数...",
            )
            res = orig_partial_hess(*args, **kwargs)
            write_progress(
                progress_file,
                stage="hess_elec_done",
                fraction=0.54,
                detail_en="2nd-order integrals done; preparing Fock derivatives...",
                detail_zh="二阶积分已完成，准备构建一阶 Fock 导数...",
            )
            return res

        def _tracked_make_h1(*args, **kwargs):
            write_progress(
                progress_file,
                stage="h1",
                fraction=0.56,
                detail_en=f"Building {n_coords} first-order Fock derivatives...",
                detail_zh=f"正在构建 {n_coords} 个坐标的一阶 Fock 导数...",
            )
            return orig_make_h1(*args, **kwargs)

        def _tracked_solve_mo1(*args, **kwargs):
            write_progress(
                progress_file,
                stage="cphf",
                fraction=0.64,
                detail_en=f"Solving {n_coords} coupled-perturbed (CPHF) equations...",
                detail_zh=f"正在求解 {n_coords} 个 CPHF 耦合微扰方程...",
            )
            res = orig_solve_mo1(*args, **kwargs)
            captured_mo1.append(res[0])
            write_progress(
                progress_file,
                stage="cphf_done",
                fraction=0.88,
                detail_en="CPHF converged; finalizing Hessian...",
                detail_zh="CPHF 已收敛，正在完成 Hessian 组装...",
            )
            return res

        hobj.make_h1 = _tracked_make_h1
        hobj.solve_mo1 = _tracked_solve_mo1
        hobj.partial_hess_elec = _tracked_partial_hess

        hess = hobj.kernel(mo_energy=mf.mo_energy, mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ)
        if captured_mo1:
            mo1 = captured_mo1[0]
        else:
            h1ao = orig_make_h1(mf.mo_coeff, mf.mo_occ)
            mo1, _ = orig_solve_mo1(mf.mo_energy, mf.mo_coeff, mf.mo_occ, h1ao)
    finally:
        if swapped_grids:
            mf.grids = orig_grids

    write_progress(
        progress_file,
        stage="dipole",
        fraction=0.90,
        detail_en="Computing analytical dipole derivatives & IR spectrum...",
        detail_zh="正在计算解析偶极导数与红外吸收谱...",
    )
    harm = thermo.harmonic_analysis(mol, hess, exclude_trans=True, exclude_rot=True, imaginary_freq=True)
    raw_freqs = harm["freq_wavenumber"]
    norm_modes = harm["norm_mode"]  # shape (n_modes, natm, 3)

    # Analytical dipole derivatives d(mu_alpha)/d(R_{A, beta}) in atomic units
    dmu_dR = _analytical_dipole_deriv(mf, hobj, mo1)  # (natm, 3, 3)

    masses = np.asarray(mol.atom_mass_list(isotope_avg=True), dtype=float)
    mayer = _mayer_map(mf, atoms)
    bonds = _detect_bonds(atoms, mayer)

    modes: list[dict[str, Any]] = []
    imaginary_count = 0

    for idx in range(len(raw_freqs)):
        f_val = raw_freqs[idx]
        if np.iscomplexobj(f_val) and abs(np.imag(f_val)) > 1e-3:
            freq_cm1 = -float(abs(np.imag(f_val)))
            imaginary_count += 1
        else:
            freq_cm1 = float(np.real(f_val))
            if freq_cm1 < 0:
                imaginary_count += 1

        # Mass-normalize mode vector L such that sum_A m_A |L_A|^2 = 1
        L = np.asarray(norm_modes[idx], dtype=float)  # (natm, 3)
        mw_norm = math.sqrt(float(np.sum(masses[:, None] * (L ** 2))))
        if mw_norm > 1e-12:
            L_mw = L / mw_norm
        else:
            L_mw = L

        # d(mu_alpha)/d(Q_k) = sum_{A, beta} dmu_dR[A, beta, alpha] * L_mw[A, beta]
        dmu_dQ = np.einsum("aba,ab->a", dmu_dR, L_mw) if False else np.einsum("abc,ab->c", dmu_dR, L_mw)
        intensity_km_mol = float(_IR_INTENSITY_FACTOR * np.dot(dmu_dQ, dmu_dQ))

        info = _classify_ir_mode(L_mw, freq_cm1, atoms, bonds, masses)
        modes.append({
            "index": idx + 1,
            "frequencyCm1": round(freq_cm1, 1),
            "intensityKmMol": round(intensity_km_mol, 2),
            "bond": info["bond"],
            "motion": info["motion"],
            "bondOrder": info["bondOrder"],
            "isSingleBond": info["isSingleBond"],
            "assignmentEn": info["assignmentEn"],
            "assignmentZh": info["assignmentZh"],
            "atoms": info["atoms"],
            "annotateOnChart": False,
            "chartLabel": f"{info['bond']} {round(freq_cm1)}",
        })

    # Determine which peaks to annotate on the IR spectrum chart:
    # Omit hydrocarbon C–H and C–C single-bond stretches to keep the chart uncluttered,
    # while labeling all multiple bonds (C=O, C=C, C≡N, ...) and all other single-bond
    # stretches (O–H, N–H, C–O, C–N, C–F, C–Cl, B–F, S–H, ...).
    real_in_window = [m for m in modes if 400.0 <= m["frequencyCm1"] <= 4000.0]
    max_int = max((m["intensityKmMol"] for m in real_in_window), default=0.0)
    int_thresh = max(4.0, 0.04 * max_int)
    for m in real_in_window:
        is_ch_cc_single = m["isSingleBond"] and m["bond"] in ("C–H", "C–C", "C-H", "C-C")
        if (not is_ch_cc_single) and m["motion"] == "stretch" and m["intensityKmMol"] >= int_thresh:
            m["annotateOnChart"] = True

    # Build realistic reversed-axis IR Transmittance (%T) spectrum (4000 -> 400 cm^-1)
    wavenumbers = np.linspace(4000.0, 400.0, 721)
    absorbance = np.zeros_like(wavenumbers)
    fwhm_default = 24.0
    for m in real_in_window:
        f0 = m["frequencyCm1"]
        inten = m["intensityKmMol"]
        if inten <= 1e-3:
            continue
        # Slightly broader Lorentzian for H-bonded/polar X-H stretches above 3100 cm^-1
        fwhm = 42.0 if (f0 >= 3100.0 and ("O–H" in m["bond"] or "N–H" in m["bond"])) else fwhm_default
        gamma = 0.5 * fwhm
        absorbance += (inten / math.pi) * (gamma / ((wavenumbers - f0) ** 2 + gamma ** 2))

    max_abs = float(np.max(absorbance)) if absorbance.size else 0.0
    if max_abs > 1e-9:
        # Scale strongest peak to A = 0.92 -> T = 10^(-0.92) * 100 = 12.0% T
        abs_norm = absorbance * (0.92 / max_abs)
        transmittance = 100.0 * (10.0 ** (-abs_norm))
    else:
        transmittance = np.full_like(wavenumbers, 100.0)

    # Zero-point vibrational energy in Hartree
    # 1 cm^-1 = 4.5563352529e-6 Ha
    zpe_ha = 0.5 * sum(m["frequencyCm1"] for m in modes if m["frequencyCm1"] > 0) * 4.5563352529e-6

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    write_progress(
        progress_file,
        stage="done",
        fraction=1.0,
        detail_en="IR calculation complete",
        detail_zh="红外光谱计算完成",
    )
    return {
        "irQuality": ir_quality,
        "modes": modes,
        "imaginaryCount": imaginary_count,
        "zpeHa": round(zpe_ha, 6),
        "fwhmCm1": fwhm_default,
        "wavenumberMin": 400.0,
        "wavenumberMax": 4000.0,
        "spectrum": {
            "wavenumbers": [round(float(x), 1) for x in wavenumbers],
            "transmittance": [round(float(y), 2) for y in transmittance],
        },
        "annotatedCount": sum(1 for m in modes if m["annotateOnChart"]),
        "wallMs": wall_ms,
    }


# ---------------------------------------------------------------------------
# First-Principles GIAO NMR Shielding (RHF & RKS DFT)
# ---------------------------------------------------------------------------

def _giao_vxc1(mf, dm0: np.ndarray) -> np.ndarray:
    """First-order GIAO XC potential matrix <i | V_xc^(B) | j> for LDA & GGA."""
    mol = mf.mol
    ni = mf._numint
    xctype = ni._xc_type(mf.xc)
    nao = mol.nao
    vxc1 = np.zeros((3, nao, nao), dtype=float)

    if xctype == "HF":
        return vxc1

    deriv = 0 if xctype == "LDA" else 1
    # AO center coordinates for each basis function
    ao_R = np.zeros((nao, 3), dtype=float)
    aoslices = mol.aoslice_by_atom()
    atom_coords = mol.atom_coords(unit="Bohr")
    for ia in range(mol.natm):
        _, _, p0, p1 = aoslices[ia]
        ao_R[p0:p1] = atom_coords[ia]

    dR = ao_R[:, None, :] - ao_R[None, :, :]  # (nao, nao, 3)

    if getattr(mf.grids, "coords", None) is None:
        mf.grids.build(with_non0tab=True)

    for ao, mask, weight, coords in ni.block_loop(mol, mf.grids, nao, deriv):
        rho = ni.eval_rho(mol, ao, dm0, mask, xctype, hermi=1)
        _, vxc, _, _ = ni.eval_xc_eff(mf.xc, rho, deriv=1, xctype=xctype)
        if xctype == "LDA":
            wv = weight * vxc[0]
            aow = ao * wv[:, None]
            # M[c, i, j] = sum_g r_{g, c} * ao[g, i] * aow[g, j]
            M = np.einsum("gc,gi,gj->cij", coords, ao, aow)
        else:
            # GGA: vxc has shape (4, ngrid): vrho, vgx, vgy, vgz
            wv0 = weight * vxc[0]
            wvg = weight[None, :] * vxc[1:4]
            ao0 = ao[0]
            # Effective weighted AO: 0.5*wv0*ao0 + sum_k wvg[k]*ao[k+1]
            aow = ao0 * (0.5 * wv0)[:, None] + np.einsum("kg,kgi->gi", wvg, ao[1:4])
            M_half = np.einsum("gc,gi,gj->cij", coords, ao0, aow)
            M = M_half + M_half.transpose(0, 2, 1)

        # (dR x M)_x = dR_y * M_z - dR_z * M_y, etc.
        vxc1[0] += 0.5 * (dR[:, :, 1] * M[2] - dR[:, :, 2] * M[1])
        vxc1[1] += 0.5 * (dR[:, :, 2] * M[0] - dR[:, :, 0] * M[2])
        vxc1[2] += 0.5 * (dR[:, :, 0] * M[1] - dR[:, :, 1] * M[0])

    return vxc1


def compute_giao_shielding(mf) -> np.ndarray:
    """Compute exact gauge-invariant GIAO shielding tensors (natm, 3, 3) in ppm.

    Supports closed-shell RHF and RKS DFT (LDA, GGA, hybrid GGA).
    """
    from pyscf.scf import cphf, jk as scf_jk

    mol = mf.mol
    dm0 = mf.make_rdm1()
    if isinstance(dm0, np.ndarray) and dm0.ndim == 3:
        raise ValueError("GIAO NMR currently requires a closed-shell singlet state (spin = 0).")

    mo_coeff = mf.mo_coeff
    mo_energy = mf.mo_energy
    mo_occ = mf.mo_occ
    occ_idx = mo_occ > 0
    vir_idx = mo_occ == 0
    mo_o = mo_coeff[:, occ_idx]
    mo_v = mo_coeff[:, vir_idx]
    eo = mo_energy[occ_idx]

    is_dft = hasattr(mf, "_numint") and hasattr(mf, "xc")
    if is_dft:
        hyb = float(mf._numint.hybrid_coeff(mf.xc, spin=mol.spin))
    else:
        hyb = 1.0

    # 1. First-order GIAO overlap & core Hamiltonian (purely imaginary -> antisymmetric)
    s1 = -mol.intor("int1e_igovlp", comp=3)
    h1 = (
        -0.5 * mol.intor("int1e_giao_irjxp", comp=3)
        - mol.intor("int1e_igkin", comp=3)
        - mol.intor("int1e_ignuc", comp=3)
    )

    # 2. Two-electron GIAO integrals via direct libcint int2e_ig1
    # Note: exchange script MUST be "ijkl,jk->il" for antisymmetric a4ij symmetry.
    vj1, vk1_raw = scf_jk.get_jk(
        mol,
        [dm0, dm0],
        scripts=["ijkl,lk->ij", "ijkl,jk->il"],
        intor="int2e_ig1",
        comp=3,
        aosym="a4ij",
    )
    j1 = -vj1
    k1 = -(vk1_raw - vk1_raw.transpose(0, 2, 1))
    f1 = h1 + j1 - 0.5 * hyb * k1

    if is_dft:
        f1 = f1 + _giao_vxc1(mf, dm0)

    # 3. Occupied-occupied overlap contribution to first-order density
    s1_oo = np.einsum("pi,xpq,qj->xij", mo_o, s1, mo_o)
    s1_vo = np.einsum("pi,xpq,qj->xij", mo_v, s1, mo_o)
    dm1_oo = -2.0 * np.einsum("pi,xij,qj->xpq", mo_o, s1_oo, mo_o)

    if abs(hyb) > 1e-12:
        _, vk_oo = mf.get_jk(mol, dm1_oo, hermi=2)
        f1_oo = -0.5 * hyb * vk_oo
    else:
        f1_oo = np.zeros_like(f1)

    f1_tot = f1 + f1_oo
    f1_vo = np.einsum("pi,xpq,qj->xij", mo_v, f1_tot, mo_o)
    rhs = f1_vo - s1_vo * eo[None, None, :]

    # 4. Solve imaginary CPHF equations for virtual-occupied MO response
    if abs(hyb) > 1e-12:
        def vind(mo1_vo):
            mo1_vo = mo1_vo.reshape(-1, mo_v.shape[1], mo_o.shape[1])
            c_dm = np.einsum("pa,xai,qi->xpq", mo_v, mo1_vo, mo_o)
            dm1_v = 2.0 * (c_dm - c_dm.transpose(0, 2, 1))
            _, vk = mf.get_jk(mol, dm1_v, hermi=2)
            v1_ao = -0.5 * hyb * vk
            return np.einsum("pa,xpq,qi->xai", mo_v, v1_ao, mo_o)

        mo1_vo, _ = cphf.solve(vind, mo_energy, mo_occ, rhs, max_cycle=50, tol=1e-9)
        mo1_vo = mo1_vo.reshape(3, mo_v.shape[1], mo_o.shape[1])
    else:
        # Pure DFT (hyb == 0): uncoupled imaginary response is exact!
        ev = mo_energy[vir_idx]
        denom = ev[:, None] - eo[None, :]
        mo1_vo = -rhs / denom[None, :, :]

    # Total first-order antisymmetric density matrix dm1 = dm1_oo + dm1_vo
    c_vo = np.einsum("pa,xai,qi->xpq", mo_v, mo1_vo, mo_o)
    dm1 = dm1_oo + 2.0 * (c_vo - c_vo.transpose(0, 2, 1))

    # 5. Per-atom diamagnetic + paramagnetic shielding tensors (in ppm)
    msc = np.zeros((mol.natm, 3, 3), dtype=float)
    for atm_id in range(mol.natm):
        with mol.with_rinv_at_nucleus(atm_id):
            h11_a = mol.intor("int1e_giao_a11part", comp=9).reshape(3, 3, mol.nao, mol.nao)
            h11_b = mol.intor("int1e_a01gp", comp=9).reshape(3, 3, mol.nao, mol.nao)
            h01 = mol.intor("int1e_prinvxp", comp=3)
        a_mat = np.einsum("xyij,ji->xy", h11_a, dm0)
        dia_lamb = -(np.trace(a_mat) * np.eye(3) - a_mat)
        dia_giao = np.einsum("xyij,ji->xy", h11_b, dm0)
        para = np.einsum("yij,xji->xy", h01, dm1)
        msc[atm_id] = (dia_lamb + dia_giao + para) * _SHIELDING_PPM

    return msc


def _get_tms_reference(params: dict[str, Any]) -> dict[str, float]:
    """Compute (or retrieve cached) TMS 1H and 13C isotropic shieldings at the same level."""
    from .engine import _build_mol, _coerce_atoms, _make_method, _resolve_solvent

    method = str(params.get("method", "RHF")).upper()
    xc = str(params.get("xc", "b3lyp")).lower() if method in ("RKS", "UKS", "DFT") else ""
    basis = str(params.get("basis", "sto-3g"))
    solv_name, solv_eps = _resolve_solvent(params)
    solv_key = f"{solv_name}:{solv_eps}" if solv_eps is not None else "gas"
    cache_key = (method, xc, basis, solv_key)

    if cache_key in _TMS_CACHE:
        return _TMS_CACHE[cache_key]

    tms_atoms = _coerce_atoms(_tms_atoms())
    tms_mol = _build_mol(tms_atoms, basis=basis, charge=0, spin=0)
    tms_params = {
        "method": "RKS" if method in ("RKS", "UKS", "DFT") else "RHF",
        "xc": xc or "b3lyp",
        "basis": basis,
        "solvent": params.get("solvent"),
        "solventEps": params.get("solventEps"),
    }
    tms_mf = _make_method(tms_mol, tms_params["method"], tms_params["xc"], tms_params)
    tms_mf.conv_tol = 1e-10
    tms_mf.verbose = 0
    tms_mf.kernel()

    msc = compute_giao_shielding(tms_mf)
    iso = np.einsum("aii->a", msc) / 3.0
    h_vals = [float(iso[i]) for i, a in enumerate(tms_atoms) if _sym(a) == "H"]
    c_vals = [float(iso[i]) for i, a in enumerate(tms_atoms) if _sym(a) == "C"]
    ref = {
        "H": round(float(np.mean(h_vals)), 3),
        "C": round(float(np.mean(c_vals)), 3),
    }
    _TMS_CACHE[cache_key] = ref
    return ref


# ---------------------------------------------------------------------------
# NMR Grouping, Multiplicity & Chemical Environment Classification
# ---------------------------------------------------------------------------

def _classify_h_env(
    h_idx: int,
    delta: float,
    atoms: list[dict[str, Any]],
    adj: list[list[tuple[int, int]]],
) -> tuple[str, str]:
    """Return (envEn, envZh) for a proton from its bonding topology & shift."""
    nbrs = adj[h_idx]
    if not nbrs:
        return ("Free H", "游离氢")
    parent, _ = nbrs[0]
    psym = _sym(atoms[parent])
    p_nbrs = adj[parent]

    if psym == "O":
        # Check carboxylic acid -COOH
        for nb, _ in p_nbrs:
            if _sym(atoms[nb]) == "C":
                if any(_sym(atoms[n2]) == "O" and ord2 >= 2 for n2, ord2 in adj[nb]):
                    return ("Carboxylic –COOH", "羧基 –COOH")
        return ("Hydroxyl –OH", "羟基 –OH")
    if psym == "N":
        if any(_sym(atoms[nb]) == "C" and any(_sym(atoms[n2]) == "O" and ord2 >= 2 for n2, ord2 in adj[nb]) for nb, _ in p_nbrs):
            return ("Amide –NH–", "酰胺 –NH–")
        return ("Amine –NH", "氨基 –NH")
    if psym == "S":
        return ("Thiol –SH", "巯基 –SH")
    if psym == "C":
        h_count = sum(1 for nb, _ in p_nbrs if _sym(atoms[nb]) == "H")
        has_co = any(_sym(atoms[nb]) == "O" and ord2 >= 2 for nb, ord2 in p_nbrs)
        has_cc_double = any(_sym(atoms[nb]) == "C" and ord2 == 2 for nb, ord2 in p_nbrs)
        has_cc_triple = any(_sym(atoms[nb]) == "C" and ord2 >= 3 for nb, ord2 in p_nbrs)
        has_hetero = any(_sym(atoms[nb]) in ("O", "N", "F", "Cl", "Br", "S") for nb, _ in p_nbrs)

        if has_co:
            return ("Aldehyde –CHO", "醛基 –CHO")
        if has_cc_triple:
            return ("Alkyne ≡C–H", "炔氢 ≡C–H")
        if has_cc_double:
            if 6.2 <= delta <= 9.0:
                return ("Aromatic Ar–H", "芳环氢 Ar–H")
            return ("Alkene =C–H", "烯氢 =C–H")
        if has_hetero:
            grp = {3: "–CH₃", 2: "–CH₂–", 1: "–CH–"}.get(h_count, "C–H")
            return (f"Heteroatom α {grp}", f"邻杂原子 {grp}")
        # Check alpha to C=O
        alpha_co = any(
            _sym(atoms[nb]) == "C" and any(_sym(atoms[n2]) == "O" and ord2 >= 2 for n2, ord2 in adj[nb])
            for nb, _ in p_nbrs
        )
        if alpha_co:
            grp = {3: "–CH₃", 2: "–CH₂–", 1: "–CH–"}.get(h_count, "C–H")
            return (f"α-Carbonyl {grp}", f"羰基α位 {grp}")
        if h_count == 3:
            return ("Methyl –CH₃", "甲基 –CH₃")
        if h_count == 2:
            return ("Methylene –CH₂–", "亚甲基 –CH₂–")
        if h_count == 1:
            return ("Methine –CH–", "次甲基 –CH–")
        return ("Methane CH₄", "甲烷 CH₄")

    return (f"{psym}–H", f"{psym}–H")


def _classify_c_env(
    c_idx: int,
    delta: float,
    atoms: list[dict[str, Any]],
    adj: list[list[tuple[int, int]]],
) -> tuple[str, str]:
    """Return (envEn, envZh) for a carbon from its bonding topology & shift."""
    nbrs = adj[c_idx]
    h_count = sum(1 for nb, _ in nbrs if _sym(atoms[nb]) == "H")
    has_co_double = any(_sym(atoms[nb]) == "O" and ord2 >= 2 for nb, ord2 in nbrs)
    has_cn_triple = any(_sym(atoms[nb]) == "N" and ord2 >= 3 for nb, ord2 in nbrs)
    has_cc_triple = any(_sym(atoms[nb]) == "C" and ord2 >= 3 for nb, ord2 in nbrs)
    has_cc_double = any(_sym(atoms[nb]) == "C" and ord2 == 2 for nb, ord2 in nbrs)
    has_o_single = any(_sym(atoms[nb]) == "O" and ord2 == 1 for nb, ord2 in nbrs)
    has_n_single = any(_sym(atoms[nb]) == "N" and ord2 == 1 for nb, ord2 in nbrs)
    has_hal = any(_sym(atoms[nb]) in ("F", "Cl", "Br", "I") for nb, _ in nbrs)

    if has_co_double:
        if has_o_single:
            return ("Carboxyl/Ester C=O", "羧基/酯羰基 C=O")
        if has_n_single:
            return ("Amide C=O", "酰胺羰基 C=O")
        if h_count >= 1:
            return ("Aldehyde C=O", "醛羰基 C=O")
        return ("Ketone C=O", "酮羰基 C=O")
    if has_cn_triple:
        return ("Nitrile C≡N", "氰基 C≡N")
    if has_cc_triple:
        return ("Alkyne C≡C", "炔碳 C≡C")
    if has_cc_double:
        if 110.0 <= delta <= 165.0:
            return ("Aromatic / sp² C", "芳碳 / sp²碳")
        return ("Alkene C=C", "烯碳 C=C")
    if has_o_single:
        return ("C–O carbon", "连氧碳 C–O")
    if has_n_single:
        return ("C–N carbon", "连氮碳 C–N")
    if has_hal:
        return ("C–X halogen carbon", "卤代碳 C–X")
    if h_count == 3:
        return ("Methyl –CH₃", "甲基碳 –CH₃")
    if h_count == 2:
        return ("Methylene –CH₂–", "亚甲基碳 –CH₂–")
    if h_count == 1:
        return ("Methine –CH–", "次甲基碳 –CH–")
    return ("Quaternary sp³ C", "季碳 sp³ C")


def _build_nmr_groups(
    element: str,
    shifts: dict[int, float],
    shieldings: dict[int, float],
    atoms: list[dict[str, Any]],
    adj: list[list[tuple[int, int]]],
    sym_classes: list[int],
    aromatic_atoms: set[int],
) -> list[dict[str, Any]]:
    """Group chemically equivalent nuclei by exact topological symmetry classes."""
    by_class: dict[int, list[int]] = {}
    for idx in shifts.keys():
        by_class.setdefault(sym_classes[idx], []).append(idx)

    clusters = sorted(
        by_class.values(),
        key=lambda cl: sum(shifts[k] for k in cl) / len(cl),
        reverse=True,
    )

    atom_to_group: dict[int, int] = {}
    for g_idx, cl in enumerate(clusters):
        for a in cl:
            atom_to_group[a] = g_idx + 1

    groups: list[dict[str, Any]] = []
    for g_idx, cl in enumerate(clusters):
        mean_delta = sum(shifts[k] for k in cl) / len(cl)
        mean_sigma = sum(shieldings[k] for k in cl) / len(cl)
        rep = cl[0]
        if element == "H":
            parent = adj[rep][0][0] if adj[rep] else -1
            if parent in aromatic_atoms:
                env_en, env_zh = ("Aromatic Ar–H", "芳环氢 Ar–H")
            else:
                env_en, env_zh = _classify_h_env(rep, mean_delta, atoms, adj)

            parent_sym = _sym(atoms[parent]) if parent >= 0 else ""
            if parent_sym in ("O", "N", "S"):
                mult = "br s"
                j_hz = 0.0
            else:
                vic_groups: dict[int, int] = {}
                vic_total = 0
                if parent >= 0:
                    for nb, _ in adj[parent]:
                        if _sym(atoms[nb]) != "C":
                            continue
                        for n2, _ in adj[nb]:
                            if _sym(atoms[n2]) == "H":
                                gid = atom_to_group.get(n2, -1)
                                if gid != g_idx + 1 and gid > 0:
                                    vic_groups[gid] = vic_groups.get(gid, 0) + 1
                                    vic_total += 1
                mult_map = {1: "d", 2: "t", 3: "q", 4: "quint", 5: "sext", 6: "sept"}
                if not vic_groups:
                    mult = "s"
                    j_hz = 0.0
                elif len(vic_groups) == 1:
                    n_vic = next(iter(vic_groups.values()))
                    mult = mult_map.get(n_vic, "m")
                    j_hz = 7.6 if parent in aromatic_atoms else 7.1
                elif parent in aromatic_atoms and vic_total <= 3:
                    # Aromatic ortho-couplings (~7.5-8.0 Hz) are nearly equal -> apparent triplet/doublet
                    mult = mult_map.get(vic_total, "m")
                    j_hz = 7.7
                else:
                    mult = "m"
                    j_hz = 7.0
        else:
            if rep in aromatic_atoms:
                has_o = any(_sym(atoms[nb]) == "O" for nb, _ in adj[rep])
                has_n = any(_sym(atoms[nb]) == "N" for nb, _ in adj[rep])
                if has_o:
                    env_en, env_zh = ("Aromatic ipso C–O", "芳环连氧碳 Ar–C–O")
                elif has_n:
                    env_en, env_zh = ("Aromatic ipso C–N", "芳环连氮碳 Ar–C–N")
                else:
                    env_en, env_zh = ("Aromatic Ar–C", "芳环碳 Ar–C")
            else:
                env_en, env_zh = _classify_c_env(rep, mean_delta, atoms, adj)
            mult = "s"
            j_hz = 0.0

        groups.append({
            "groupId": g_idx + 1,
            "label": f"{element}{g_idx + 1}",
            "element": element,
            "deltaPpm": round(mean_delta, 2),
            "shieldingPpm": round(mean_sigma, 2),
            "integration": len(cl),
            "multiplicity": mult,
            "jHz": j_hz,
            "atomIndices": sorted(cl),
            "environmentEn": env_en,
            "environmentZh": env_zh,
        })

    return groups


def _pascal_weights(mult: str) -> list[tuple[float, float]]:
    """Return relative (offset_in_J, weight) tuples for n+1 multiplet rendering."""
    table = {
        "s": [(0.0, 1.0)],
        "br s": [(0.0, 1.0)],
        "d": [(-0.5, 0.5), (0.5, 0.5)],
        "t": [(-1.0, 0.25), (0.0, 0.5), (1.0, 0.25)],
        "q": [(-1.5, 0.125), (-0.5, 0.375), (0.5, 0.375), (1.5, 0.125)],
        "quint": [(-2.0, 0.0625), (-1.0, 0.25), (0.0, 0.375), (1.0, 0.25), (2.0, 0.0625)],
        "sext": [(-2.5, 0.03125), (-1.5, 0.15625), (-0.5, 0.3125), (0.5, 0.3125), (1.5, 0.15625), (2.5, 0.03125)],
        "sept": [(-3.0, 0.0156), (-2.0, 0.0938), (-1.0, 0.2344), (0.0, 0.3125), (1.0, 0.2344), (2.0, 0.0938), (3.0, 0.0156)],
        "m": [(-1.5, 0.14), (-0.75, 0.22), (0.0, 0.28), (0.75, 0.22), (1.5, 0.14)],
    }
    return table.get(mult, [(0.0, 1.0)])


def _simulate_nmr_curve(
    groups: list[dict[str, Any]],
    element: str,
    freq_mhz: float = 400.0,
) -> dict[str, Any]:
    """Generate a realistic reversed-axis Lorentzian NMR spectrum."""
    if not groups:
        pmax, pmin = (12.0, 0.0) if element == "H" else (220.0, 0.0)
        return {
            "ppmMin": pmin,
            "ppmMax": pmax,
            "ppm": [pmax, pmin],
            "intensity": [0.0, 0.0],
        }

    deltas = [g["deltaPpm"] for g in groups]
    if element == "H":
        pmax = max(12.0, math.ceil(max(deltas) + 1.5))
        pmin = min(-0.5, math.floor(min(deltas) - 0.5))
        npts = 1000
    else:
        pmax = max(220.0, math.ceil((max(deltas) + 15.0) / 10.0) * 10.0)
        pmin = min(-5.0, math.floor((min(deltas) - 5.0) / 10.0) * 10.0)
        npts = 1000

    ppm = np.linspace(pmax, pmin, npts)
    spec = np.zeros_like(ppm)

    for g in groups:
        d0 = g["deltaPpm"]
        area = float(g["integration"])
        if element == "H":
            mult = g["multiplicity"]
            j_ppm = float(g["jHz"]) / freq_mhz if g["jHz"] > 0 else 0.0
            gamma = 0.065 if mult == "br s" else 0.016
            for off, w in _pascal_weights(mult):
                center = d0 + off * j_ppm
                spec += (area * w) * (gamma * gamma) / ((ppm - center) ** 2 + gamma * gamma)
        else:
            gamma = 0.35
            spec += area * (gamma * gamma) / ((ppm - d0) ** 2 + gamma * gamma)

    peak_max = float(np.max(spec)) if spec.size else 0.0
    if peak_max > 1e-9:
        spec = spec / peak_max

    return {
        "ppmMin": float(pmin),
        "ppmMax": float(pmax),
        "ppm": [round(float(x), 3) for x in ppm],
        "intensity": [round(float(y), 4) for y in spec],
    }


def run_nmr(mf, atoms: list[dict[str, Any]], params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run first-principles GIAO 1H and 13C NMR with 2D structure coordinates."""
    from .ezreson import _project_molecule_2d

    t0 = time.perf_counter()
    params = params or {}
    msc = compute_giao_shielding(mf)
    iso = np.einsum("aii->a", msc) / 3.0

    tms_ref = _get_tms_reference(params)

    mayer = _mayer_map(mf, atoms)
    bonds = _detect_bonds(atoms, mayer)
    n = len(atoms)
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for b in bonds:
        adj[b["a"]].append((b["b"], int(b["order"])))
        adj[b["b"]].append((b["a"], int(b["order"])))

    h_shifts: dict[int, float] = {}
    h_shieldings: dict[int, float] = {}
    c_shifts: dict[int, float] = {}
    c_shieldings: dict[int, float] = {}
    all_atoms_payload: list[dict[str, Any]] = []

    for i, a in enumerate(atoms):
        sym = _sym(a)
        sig = float(iso[i])
        delta: float | None = None
        if sym == "H":
            delta = round(tms_ref["H"] - sig, 2)
            h_shifts[i] = delta
            h_shieldings[i] = round(sig, 2)
        elif sym == "C":
            delta = round(tms_ref["C"] - sig, 2)
            c_shifts[i] = delta
            c_shieldings[i] = round(sig, 2)
        all_atoms_payload.append({
            "index": i,
            "symbol": sym,
            "shieldingPpm": round(sig, 2),
            "deltaPpm": delta,
        })

    # Compute topological symmetry classes (Weisfeiler-Lehman) and aromatic ring atoms.
    # Room-temperature NMR averages fast-exchanging topologically equivalent sites
    # (rotating -CH3, -OH, symmetric aromatic rings) and strictly prevents false
    # merging of inequivalent sites with accidental shift overlap.
    sym_classes = _topological_symmetry_classes(atoms, bonds)
    aromatic_atoms: set[int] = set()
    for b in bonds:
        if b.get("aromatic"):
            aromatic_atoms.add(b["a"])
            aromatic_atoms.add(b["b"])

    h_groups = _build_nmr_groups("H", h_shifts, h_shieldings, atoms, adj, sym_classes, aromatic_atoms)
    c_groups = _build_nmr_groups("C", c_shifts, c_shieldings, atoms, adj, sym_classes, aromatic_atoms)

    # Propagate symmetry-averaged shifts back onto per-atom entries for clean 2D display
    for g in h_groups:
        for ai in g["atomIndices"]:
            all_atoms_payload[ai]["deltaPpm"] = g["deltaPpm"]
            all_atoms_payload[ai]["shieldingPpm"] = g["shieldingPpm"]
    for g in c_groups:
        for ai in g["atomIndices"]:
            all_atoms_payload[ai]["deltaPpm"] = g["deltaPpm"]
            all_atoms_payload[ai]["shieldingPpm"] = g["shieldingPpm"]

    # Attach groupId back onto per-atom entries
    atom_group_map: dict[int, int] = {}
    for g in h_groups:
        for ai in g["atomIndices"]:
            atom_group_map[ai] = g["groupId"]
    for g in c_groups:
        for ai in g["atomIndices"]:
            atom_group_map[ai] = g["groupId"]

    # Build Clayden-style skeletal 2D coordinates for clean textbook NMR annotation.
    heavy_indices = [i for i in range(n) if _sym(atoms[i]) != "H"]
    use_skeletal = len(heavy_indices) >= 2
    h_group_by_id = {g["groupId"]: g for g in h_groups}
    sub_digits = {2: "₂", 3: "₃", 4: "₄"}

    if use_skeletal:
        heavy_set = set(heavy_indices)
        heavy_bonds = [b for b in bonds if b["a"] in heavy_set and b["b"] in heavy_set]
        heavy_bonded_set = {(b["a"], b["b"]) for b in heavy_bonds}
        proj_atoms, _ = _project_molecule_2d(atoms, heavy_indices, heavy_bonded_set)

        structure_atoms: list[dict[str, Any]] = []
        for idx, pa in enumerate(proj_atoms):
            orig_idx = int(pa.get("index", idx))
            if orig_idx not in heavy_set:
                continue
            sym = _sym(atoms[orig_idx])
            entry = all_atoms_payload[orig_idx]
            h_nbrs = [nb for nb, _ in adj[orig_idx] if _sym(atoms[nb]) == "H"]
            heavy_deg = sum(1 for nb, _ in adj[orig_idx] if _sym(atoms[nb]) != "H")

            seen_gids: list[int] = []
            proton_labels: list[dict[str, Any]] = []
            for hi in h_nbrs:
                gid = atom_group_map.get(hi)
                if gid is not None and gid not in seen_gids:
                    seen_gids.append(gid)
                    g = h_group_by_id[gid]
                    proton_labels.append({
                        "groupId": gid,
                        "label": g["label"],
                        "deltaPpm": g["deltaPpm"],
                        "integration": g["integration"],
                        "multiplicity": g["multiplicity"],
                    })

            if sym == "C":
                if heavy_deg == 0:
                    disp = "C" + (f"H{sub_digits.get(len(h_nbrs), str(len(h_nbrs)) if len(h_nbrs) > 1 else '')}" if h_nbrs else "")
                else:
                    disp = ""
            else:
                if len(h_nbrs) == 0:
                    disp = sym
                elif len(h_nbrs) == 1:
                    disp = f"{sym}H"
                else:
                    disp = f"{sym}H{sub_digits.get(len(h_nbrs), str(len(h_nbrs)))}"

            structure_atoms.append({
                "index": orig_idx,
                "symbol": sym,
                "displayLabel": disp,
                "implicitHCount": len(h_nbrs),
                "heavyDegree": heavy_deg,
                "x": round(float(pa["x"]), 4),
                "y": round(float(pa["y"]), 4),
                "deltaPpm": entry["deltaPpm"],
                "shieldingPpm": entry["shieldingPpm"],
                "groupId": atom_group_map.get(orig_idx),
                "protonLabels": proton_labels,
            })

        structure_bonds = [
            {"a": b["a"], "b": b["b"], "order": int(b["order"]), "aromatic": bool(b.get("aromatic", False))}
            for b in heavy_bonds
        ]
    else:
        chosen = list(range(n))
        bonded_set = {(b["a"], b["b"]) for b in bonds}
        proj_atoms, _ = _project_molecule_2d(atoms, chosen, bonded_set)
        structure_atoms = []
        for idx, pa in enumerate(proj_atoms):
            orig_idx = int(pa.get("index", idx))
            sym = _sym(atoms[orig_idx])
            entry = all_atoms_payload[orig_idx]
            gid = atom_group_map.get(orig_idx)
            proton_labels = []
            if sym == "H" and gid is not None and gid in h_group_by_id:
                g = h_group_by_id[gid]
                proton_labels.append({
                    "groupId": gid,
                    "label": g["label"],
                    "deltaPpm": g["deltaPpm"],
                    "integration": g["integration"],
                    "multiplicity": g["multiplicity"],
                })
            structure_atoms.append({
                "index": orig_idx,
                "symbol": sym,
                "displayLabel": sym,
                "implicitHCount": 0,
                "heavyDegree": len(adj[orig_idx]),
                "x": round(float(pa["x"]), 4),
                "y": round(float(pa["y"]), 4),
                "deltaPpm": entry["deltaPpm"],
                "shieldingPpm": entry["shieldingPpm"],
                "groupId": gid,
                "protonLabels": proton_labels,
            })

        structure_bonds = [
            {"a": b["a"], "b": b["b"], "order": int(b["order"])}
            for b in bonds
        ]

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "tmsReference": {
            "hShieldingPpm": tms_ref["H"],
            "cShieldingPpm": tms_ref["C"],
        },
        "spectrometerMHz": 400.0,
        "proton": {
            "available": len(h_groups) > 0,
            "peaks": h_groups,
            "spectrum": _simulate_nmr_curve(h_groups, "H", freq_mhz=400.0),
        },
        "carbon": {
            "available": len(c_groups) > 0,
            "peaks": c_groups,
            "spectrum": _simulate_nmr_curve(c_groups, "C", freq_mhz=100.6),
        },
        "structure2D": {
            "isSkeletal": use_skeletal,
            "atoms": structure_atoms,
            "bonds": structure_bonds,
        },
        "wallMs": wall_ms,
    }
