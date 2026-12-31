"""EzReson WFRT (Wave Function-based Resonance Theory) analysis for PySCF Mobile.

Implements Yang Wang's Wave Function-based Resonance Theory (EzReson v3.0, GPLv3)
directly on top of PySCF's converged mean-field wavefunction and JANPA's Natural
Atomic Orbitals (NAOs), serving as an open-source, wavefunction-grounded
alternative to Natural Resonance Theory (NRT).

Supports:
  - Closed-shell planar & linear (pi_x x pi_y) conjugated molecules
  - Open-shell radicals (UHF/UKS/ROHF/ROKS, spin > 0) via exact alpha x beta WFRT
  - Hypervalent molecules (3c-4e linear axes like ClF3/SF6/PF5/XeF2 and
    polar-covalent tetrahedral oxyanions like SO4^2-/PO4^3-/ClO4^-)
  - Exact per-structure formal charges and resonance-averaged formal charges

References:
  1. Y. Wang, Phys. Chem. Chem. Phys. 2021, 23, 2331-2348.
  2. Y. Wang, J. Comput. Chem. 2021, 42, 412-417.
  3. Y. Wang, Commun. Comput. Chem. 2026, 8, 151-181.
  4. https://github.com/yangwangmadrid/EzReson (GPLv3)
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from . import core_orbitals, geometry
from .natural_orbitals import _BasisLayout, _build_naos, _density_matrices

AU_TO_KCAL = 627.5094740631

# Supported resonance weight schemes (EzReson default: P2WSO).
WEIGHT_SCHEMES = ("p2wso", "lowdin", "mulliken", "bickelhaupt", "ros_schuit")

_MAX_ACTIVE_FOR_RIDGE = 200

# Standard neutral valence electron counts for formal-charge calculation.
_VALENCE_ELECTRONS: dict[str, int] = {
    "H": 1, "HE": 2,
    "LI": 1, "BE": 2, "B": 3, "C": 4, "N": 5, "O": 6, "F": 7, "NE": 8,
    "NA": 1, "MG": 2, "AL": 3, "SI": 4, "P": 5, "S": 6, "CL": 7, "AR": 8,
    "K": 1, "CA": 2, "GA": 3, "GE": 4, "AS": 5, "SE": 6, "BR": 7, "KR": 8,
    "RB": 1, "SR": 2, "IN": 3, "SN": 4, "SB": 5, "TE": 6, "I": 7, "XE": 8,
    "CS": 1, "BA": 2, "TL": 3, "PB": 4, "BI": 5, "PO": 6, "AT": 7, "RN": 8,
}


def _valence_electrons(symbol: str, atomic_number: int = 0) -> int:
    sym = symbol.strip().upper()
    if sym in _VALENCE_ELECTRONS:
        return _VALENCE_ELECTRONS[sym]
    # Fallback for transition metals / heavier elements: use Z - core electrons.
    if atomic_number > 0:
        for noble in (86, 54, 36, 18, 10, 2):
            if atomic_number > noble:
                return atomic_number - noble
        return atomic_number
    return 0


def _pipek_mezey_nao(
    c_occ_nao: np.ndarray,
    f_nao: np.ndarray,
    ao_ix: list[np.ndarray],
    max_iter: int = 3000,
    tol: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray]:
    """Pipek-Mezey localization in an orthonormal NAO basis (EzReson transform.py)."""
    n_occ = c_occ_nao.shape[1]
    c_lmo = np.array(c_occ_nao, dtype=float, copy=True)
    if n_occ <= 1:
        f_lmo = c_lmo.T @ f_nao @ c_lmo if n_occ == 1 else np.zeros((0, 0))
        return c_lmo, np.diag(f_lmo) if n_occ == 1 else np.zeros((0,), dtype=float)

    n_atoms = len(ao_ix)
    q_mats = np.empty((n_atoms, n_occ, n_occ), dtype=float)
    for a, idx in enumerate(ao_ix):
        if len(idx) == 0:
            q_mats[a] = 0.0
        else:
            ca = c_lmo[idx, :]
            q_mats[a] = ca.T @ ca

    for _ in range(max_iter):
        max_delta = 0.0
        for s in range(n_occ - 1):
            for t in range(s + 1, n_occ):
                q_ss = q_mats[:, s, s]
                q_tt = q_mats[:, t, t]
                q_st = q_mats[:, s, t]
                diff = q_ss - q_tt
                a_st = float(np.dot(q_st, q_st) - 0.25 * np.dot(diff, diff))
                b_st = float(np.dot(q_st, diff))
                r = math.hypot(a_st, b_st)
                if r < 1e-15:
                    continue
                delta = a_st + r
                if delta <= tol:
                    continue
                if delta > max_delta:
                    max_delta = delta

                cos_4g = max(-1.0, min(1.0, -a_st / r))
                gamma = 0.25 * math.acos(cos_4g)
                if b_st < 0.0:
                    gamma = -gamma
                cg = math.cos(gamma)
                sg = math.sin(gamma)

                cs = c_lmo[:, s].copy()
                ct = c_lmo[:, t].copy()
                c_lmo[:, s] = cg * cs + sg * ct
                c_lmo[:, t] = -sg * cs + cg * ct

                qs = q_mats[:, :, s].copy()
                qt = q_mats[:, :, t].copy()
                q_mats[:, :, s] = cg * qs + sg * qt
                q_mats[:, :, t] = -sg * qs + cg * qt
                q_mats[:, s, :] = q_mats[:, :, s]
                q_mats[:, t, :] = q_mats[:, :, t]
                for a, idx in enumerate(ao_ix):
                    if len(idx) == 0:
                        continue
                    vs = c_lmo[idx, s]
                    vt = c_lmo[idx, t]
                    q_mats[a, s, s] = float(np.dot(vs, vs))
                    q_mats[a, t, t] = float(np.dot(vt, vt))
                    q_mats[a, s, t] = float(np.dot(vs, vt))
                    q_mats[a, t, s] = q_mats[a, s, t]

        if max_delta < tol:
            break

    f_lmo = c_lmo.T @ f_nao @ c_lmo
    return c_lmo, np.diag(f_lmo)


def _rao_uni(d0: np.ndarray, ao_ix: list[np.ndarray]) -> np.ndarray:
    """Universal Resonance Atomic Orbitals (EzReson resonance.py::rao_uni)."""
    n_c = len(ao_ix)
    n_bas = d0.shape[0]
    if n_c == 0:
        return np.zeros((n_bas, 0), dtype=float)

    bo = np.zeros((n_c, n_c), dtype=float)
    for i in range(n_c):
        ix = ao_ix[i]
        d_ii = d0[np.ix_(ix, ix)]
        bo[i, i] = -float(np.trace(d_ii @ d_ii))
        for j in range(i + 1, n_c):
            jx = ao_ix[j]
            val = float(np.trace(d0[np.ix_(ix, jx)] @ d0[np.ix_(jx, ix)]))
            bo[i, j] = val
            bo[j, i] = val

    chain = [0]
    pool = list(range(1, n_c))
    while pool:
        best_bo = -1.0
        nearest = pool[0]
        for i in pool:
            for j in chain:
                if bo[i, j] > best_bo:
                    best_bo = bo[i, j]
                    nearest = i
        chain.append(nearest)
        pool.remove(nearest)

    ref_list = [-1] * n_c
    for pos in range(1, n_c):
        iat = chain[pos]
        prev = chain[:pos]
        best_ref = max(prev, key=lambda j: bo[iat, j])
        ref_list[iat] = best_ref

    c_rao = np.zeros((n_bas, n_c), dtype=float)
    u_by_atom: dict[int, np.ndarray] = {}

    for pos, iat in enumerate(chain):
        ix = ao_ix[iat]
        d_ii = d0[np.ix_(ix, ix)]
        d_ii = 0.5 * (d_ii + d_ii.T)
        evals, evecs = np.linalg.eigh(d_ii)
        u = evecs[:, int(np.argmax(evals))].copy()
        if pos == 0:
            if u[int(np.argmax(np.abs(u)))] < 0.0:
                u = -u
        else:
            ref = ref_list[iat]
            u_ref = u_by_atom[ref]
            d_off = d0[np.ix_(ao_ix[ref], ix)]
            phase = float(u_ref @ d_off @ u)
            if phase < 0.0:
                u = -u
        c_rao[ix, iat] = u
        u_by_atom[iat] = u

    return c_rao


def _build_luos(
    c_rao: np.ndarray,
    f_nao: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct all 2c bond and 1c lone-pair Lewis Unit Orbitals (EzReson wfrt.py::luo)."""
    n_at = c_rao.shape[1]
    n_luo = n_at * (n_at + 1) // 2
    at_ix_luo = np.zeros((n_luo, 2), dtype=int)
    q_luo = np.zeros((n_at, n_luo), dtype=float)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    k = 0
    for i in range(n_at):
        for j in range(i + 1, n_at):
            at_ix_luo[k] = (i, j)
            q_luo[i, k] = inv_sqrt2
            q_luo[j, k] = inv_sqrt2
            k += 1
    for i in range(n_at):
        at_ix_luo[k] = (i, -1)
        q_luo[i, k] = 1.0
        k += 1

    s_luo = q_luo.T @ q_luo
    c_luo = c_rao @ q_luo
    f_luo = c_luo.T @ f_nao @ c_luo
    return at_ix_luo, c_luo, s_luo, f_luo


def _enumerate_pairings(nodes: list[int], n_pairs: int) -> list[list[tuple[int, int]]]:
    """All ways to form ``n_pairs`` disjoint pairs from ``nodes``."""
    if n_pairs == 0:
        return [[]]
    if len(nodes) < 2 * n_pairs:
        return []
    out: list[list[tuple[int, int]]] = []

    def _pair_all(rem: tuple[int, ...], acc: list[tuple[int, int]]) -> None:
        if not rem:
            out.append(list(acc))
            return
        first = rem[0]
        for idx in range(1, len(rem)):
            partner = rem[idx]
            rest = rem[1:idx] + rem[idx + 1 :]
            acc.append((first, partner))
            _pair_all(rest, acc)
            acc.pop()

    for subset in itertools.combinations(nodes, 2 * n_pairs):
        _pair_all(subset, [])
    return out


def _enumerate_lewis_structures(
    n_at: int,
    n_pairs: int,
    max_lp: int | None = None,
) -> list[tuple[tuple[int, ...], tuple[tuple[int, int], ...]]]:
    """Enumerate all Lewis configurations ``(1c_centers, 2c_bonds)`` (0-based subsystem indices)."""
    if n_pairs == 0:
        return [((), ())]
    if max_lp is None:
        max_lp = n_pairs
    max_lp = min(max_lp, n_pairs, n_at)
    min_lp = max(0, 2 * n_pairs - n_at)
    all_nodes = list(range(n_at))
    structures: list[tuple[tuple[int, ...], tuple[tuple[int, int], ...]]] = []
    for n_lp in range(min_lp, max_lp + 1):
        n_bd = n_pairs - n_lp
        for lps in itertools.combinations(all_nodes, n_lp):
            lp_set = set(lps)
            rem = [a for a in all_nodes if a not in lp_set]
            for bds in _enumerate_pairings(rem, n_bd):
                bds_sorted = tuple(sorted((min(a, b), max(a, b)) for a, b in bds))
                structures.append((lps, bds_sorted))
    return structures


def _enumerate_kekule_structures(
    n_at: int,
    n_pairs: int,
    adj: list[list[int]],
    max_structures: int = 200,
) -> list[tuple[tuple[int, ...], tuple[tuple[int, int], ...]]]:
    """Enumerate Kekule structures (perfect / near-perfect matchings on ``adj``)."""
    if n_pairs == 0:
        return [((), ())]
    results: list[tuple[tuple[int, ...], tuple[tuple[int, int], ...]]] = []
    used = [False] * n_at

    if 2 * n_pairs == n_at:
        def _bt(acc: list[tuple[int, int]]) -> None:
            if len(results) >= max_structures:
                return
            if len(acc) == n_pairs:
                results.append(((), tuple(sorted(acc))))
                return
            u = -1
            best_deg = 10**9
            for i in range(n_at):
                if not used[i]:
                    deg = sum(1 for v in adj[i] if not used[v])
                    if deg < best_deg:
                        best_deg = deg
                        u = i
            if u == -1 or best_deg == 0:
                return
            used[u] = True
            for v in adj[u]:
                if not used[v]:
                    used[v] = True
                    acc.append((min(u, v), max(u, v)))
                    _bt(acc)
                    acc.pop()
                    used[v] = False
            used[u] = False

        _bt([])
        return results

    min_lp = max(0, 2 * n_pairs - n_at)
    max_lp = min(n_pairs, min_lp + 2)
    nodes = list(range(n_at))
    for n_lp in range(min_lp, max_lp + 1):
        n_bd = n_pairs - n_lp
        for lps in itertools.combinations(nodes, n_lp):
            if len(results) >= max_structures:
                break
            lp_set = set(lps)
            rem_nodes = [i for i in nodes if i not in lp_set]
            used_local = {i: False for i in rem_nodes}

            def _bt_sub(start_idx: int, acc: list[tuple[int, int]]) -> None:
                if len(results) >= max_structures:
                    return
                if len(acc) == n_bd:
                    results.append((lps, tuple(sorted(acc))))
                    return
                if start_idx >= len(rem_nodes):
                    return
                u = rem_nodes[start_idx]
                if used_local[u]:
                    _bt_sub(start_idx + 1, acc)
                    return
                used_local[u] = True
                for v in adj[u]:
                    if v in used_local and not used_local[v] and v > u:
                        used_local[v] = True
                        acc.append((u, v))
                        _bt_sub(start_idx + 1, acc)
                        acc.pop()
                        used_local[v] = False
                used_local[u] = False
                rem_unmatched = sum(1 for x in rem_nodes[start_idx + 1 :] if not used_local[x])
                if rem_unmatched >= 2 * (n_bd - len(acc)):
                    _bt_sub(start_idx + 1, acc)

            _bt_sub(0, [])
    return results


def _obeys_rumer(bds: tuple[tuple[int, int], ...]) -> bool:
    """Rumer's non-crossing rule on a circle 0..N-1 (identical to EzReson wfrt.py)."""
    n_bd = len(bds)
    for i in range(n_bd):
        a, b = bds[i]
        for j in range(i + 1, n_bd):
            c, d = bds[j]
            if (a < c < b < d) or (c < a < d < b):
                return False
    return True


def _overlap_fock_lewis(
    luo_ix: np.ndarray,
    s_luo: np.ndarray,
    f_luo: np.ndarray,
    *,
    spin_single: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Overlap and Fock matrices between Lewis determinants (closed-shell or single-spin)."""
    n_ls, n_p = luo_ix.shape
    s_mat = np.eye(n_ls, dtype=float)
    f_mat = np.zeros((n_ls, n_ls), dtype=float)
    if n_p == 0:
        return s_mat, f_mat, n_ls

    for i in range(n_ls):
        ix_i = luo_ix[i]
        f_mat[i, i] = float(np.sum(f_luo[ix_i, ix_i]))
        for j in range(i + 1, n_ls):
            ix_j = luo_ix[j]
            a_mat = s_luo[np.ix_(ix_i, ix_j)]
            det_a = float(np.linalg.det(a_mat))
            s_ij = det_a if spin_single else (det_a * det_a)
            s_mat[i, j] = s_ij
            s_mat[j, i] = s_ij

            f_sub = f_luo[np.ix_(ix_i, ix_j)]
            f_ij = 0.0
            for r in range(n_p):
                b_mat = a_mat.copy()
                b_mat[r, :] = f_sub[r, :]
                det_b = float(np.linalg.det(b_mat))
                f_ij += det_b if spin_single else (det_a * det_b)
            f_mat[i, j] = f_ij
            f_mat[j, i] = f_ij

    if not spin_single:
        f_mat *= 2.0
    _, svals, _ = np.linalg.svd(s_mat)
    rank = int(np.sum(svals > 1e-6))
    return s_mat, f_mat, rank


def _compute_weights(c_vec: np.ndarray, s_mat: np.ndarray, p_vec: np.ndarray) -> dict[str, np.ndarray]:
    """All five EzReson weight schemes: P2WSO, Lowdin, Mulliken, Bickelhaupt, Ros-Schuit."""
    n = len(c_vec)
    c = c_vec.reshape(-1)
    p = p_vec.reshape(-1)
    if n == 1:
        ones = np.array([1.0], dtype=float)
        return {k: ones.copy() for k in WEIGHT_SCHEMES}

    w_mull = c * (s_mat @ c)
    c2 = c * c
    c2_sum = float(np.sum(c2))
    w_rs = c2 / c2_sum if c2_sum > 0 else np.full(n, 1.0 / n)

    w_bick = np.zeros(n, dtype=float)
    for i in range(n):
        if c[i] == 0.0:
            continue
        for j in range(n):
            if c[j] == 0.0:
                continue
            w_bick[i] += (2.0 * c2[i] / (c2[i] + c2[j])) * c[i] * c[j] * s_mat[i, j]

    evals, evecs = np.linalg.eigh(0.5 * (s_mat + s_mat.T))
    evals_clamped = np.maximum(evals, 1e-12)
    q_lowd = evecs @ np.diag(1.0 / np.sqrt(evals_clamped)) @ evecs.T
    c_lowd = np.linalg.pinv(q_lowd) @ c
    w_lowd = c_lowd * c_lowd
    if float(np.sum(w_lowd)) > 0:
        w_lowd = w_lowd / float(np.sum(w_lowd))

    a = 1e-8
    p_sq = np.clip(p * p, 0.0, 1.0 - 1e-7)
    p_reg = 1.0 / (1.0 - p_sq + a)
    pd = np.diag(p_reg + a)
    mat = pd @ s_mat @ pd
    mat = 0.5 * (mat + mat.T)
    e_p, u_p = np.linalg.eigh(mat)
    e_p_clamped = np.maximum(e_p, 1e-15)
    q_p2 = pd @ u_p @ np.diag(1.0 / np.sqrt(e_p_clamped)) @ u_p.T
    c_p2 = np.linalg.pinv(q_p2) @ c
    w_p2 = c_p2 * c_p2
    if float(np.sum(w_p2)) > 0:
        w_p2 = w_p2 / float(np.sum(w_p2))

    return {
        "p2wso": w_p2,
        "lowdin": w_lowd,
        "mulliken": w_mull,
        "bickelhaupt": w_bick,
        "ros_schuit": w_rs,
    }


def _p_shells(mol, layout: _BasisLayout) -> list[tuple[int, int, int]]:
    """Return (ix, iy, iz) index triples for every radial p-shell in the basis."""
    labels = mol.ao_labels(fmt=False)
    groups: dict[tuple[int, str], dict[str, int]] = {}
    for idx in range(min(len(layout.angular), len(labels))):
        if layout.angular[idx] != 1:
            continue
        atom_id, _sym, shell, comp = labels[idx]
        c = str(comp).lower().strip()
        if c in ("x", "px"):
            axis = "x"
        elif c in ("y", "py"):
            axis = "y"
        elif c in ("z", "pz"):
            axis = "z"
        else:
            continue
        groups.setdefault((int(atom_id), str(shell)), {})[axis] = idx
    return [
        (m["x"], m["y"], m["z"])
        for m in groups.values()
        if "x" in m and "y" in m and "z" in m
    ]


def _p_direction_projector(
    n_nao: int,
    p_shells: list[tuple[int, int, int]],
    axis: np.ndarray,
) -> np.ndarray:
    """Orthogonal projector onto all p-NAOs oriented along unit vector ``axis``."""
    u = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(u))
    if norm < 1e-12:
        return np.zeros((n_nao, n_nao), dtype=float)
    u = u / norm
    outer = np.outer(u, u)
    proj = np.zeros((n_nao, n_nao), dtype=float)
    for ix, iy, iz in p_shells:
        idx = (ix, iy, iz)
        proj[np.ix_(idx, idx)] += outer
    return proj


def _orthonormal_perp_pair(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return two orthonormal unit vectors perpendicular to ``axis``."""
    u = axis / (float(np.linalg.norm(axis)) + 1e-15)
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.85 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u, ref)
    e1 /= float(np.linalg.norm(e1)) + 1e-15
    e2 = np.cross(u, e1)
    e2 /= float(np.linalg.norm(e2)) + 1e-15
    return e1, e2


def _split_linear_pi_channels(
    c_pi: np.ndarray,
    coords: np.ndarray,
    p_shells: list[tuple[int, int, int]],
    e1_override: np.ndarray | None = None,
    e2_override: np.ndarray | None = None,
) -> tuple[list[np.ndarray], tuple[np.ndarray, np.ndarray] | None]:
    """Rotationally-invariant split of a linear molecule's pi space into (pi_1, pi_2)."""
    n_nao, n_pi = c_pi.shape
    if n_pi == 0 or coords.shape[0] < 2:
        return [c_pi], None

    centered = coords - np.mean(coords, axis=0)
    _, svals, vt = np.linalg.svd(centered, full_matrices=True)
    if coords.shape[0] >= 3 and (svals.size > 1 and svals[1] > 5e-2):
        return [c_pi], None

    if e1_override is not None and e2_override is not None:
        e1, e2 = e1_override, e2_override
    else:
        e1, e2 = _orthonormal_perp_pair(vt[0])

    p1 = _p_direction_projector(n_nao, p_shells, e1)
    p2 = _p_direction_projector(n_nao, p_shells, e2)
    p_perp = p1 + p2

    m_perp = c_pi.T @ p_perp @ c_pi
    m_perp = 0.5 * (m_perp + m_perp.T)
    ev_perp, u_perp = np.linalg.eigh(m_perp)
    keep_pi = ev_perp > 0.70
    if not np.any(keep_pi):
        return [c_pi], None
    c_pure_pi = c_pi @ u_perp[:, keep_pi]

    m1 = c_pure_pi.T @ p1 @ c_pure_pi
    m1 = 0.5 * (m1 + m1.T)
    ev1, u1 = np.linalg.eigh(m1)
    mask1 = ev1 > 0.65
    mask2 = ev1 < 0.35
    if int(np.sum(mask1) + np.sum(mask2)) == c_pure_pi.shape[1] and (np.any(mask1) or np.any(mask2)):
        ch1 = c_pure_pi[:, :0] if not np.any(mask1) else (c_pure_pi @ u1[:, mask1])
        ch2 = c_pure_pi[:, :0] if not np.any(mask2) else (c_pure_pi @ u1[:, mask2])
        if ch1.shape[1] > 0 and ch2.shape[1] > 0:
            return [ch1, ch2], (e1, e2)
        if e1_override is not None:
            return [ch1, ch2], (e1, e2)
    return [c_pure_pi], None


def _lmo_atom_populations(c_lmo: np.ndarray, ao_ix: list[np.ndarray]) -> np.ndarray:
    n_lmo = c_lmo.shape[1]
    n_atoms = len(ao_ix)
    pops = np.zeros((n_lmo, n_atoms), dtype=float)
    for k in range(n_lmo):
        v2 = c_lmo[:, k] ** 2
        norm2 = float(np.sum(v2)) or 1.0
        for a, ix in enumerate(ao_ix):
            pops[k, a] = float(np.sum(v2[ix])) / norm2
    return pops


def _detect_hypervalent_channels(
    atoms: list[dict],
    c_lmo: np.ndarray,
    pops: np.ndarray,
    bonded_orig: set[tuple[int, int]],
) -> tuple[list[int], list[tuple[list[int], list[int]]], str] | None:
    """Detect hypervalent 3c-4e trans axes (ClF3, SF4, PF5, XeF2, XeF4, SF6)
    or polar-covalent tetrahedral oxyanion shells (SO4^2-, PO4^3-, ClO4^-).

    Returns ``(all_atoms, [(channel_atoms, lmo_indices), ...], label)`` or ``None``.
    """
    n_atoms = len(atoms)
    n_lmo = c_lmo.shape[1]
    coords = np.array([atoms[i]["xyz"] for i in range(n_atoms)], dtype=float)

    adj: dict[int, list[int]] = {i: [] for i in range(n_atoms)}
    for i, j in bonded_orig:
        adj[i].append(j)
        adj[j].append(i)

    # Identify candidate hypervalent central atoms:
    #   - Period >= 3 p-block / noble gas (Z >= 14: Si, P, S, Cl, As, Se, Br, Te, I, Xe)
    #   - Or any atom with >= 2 collinear trans heavy ligands (angle > 160 deg)
    hyper_elements = {"SI", "P", "S", "CL", "AS", "SE", "BR", "SB", "TE", "I", "XE", "KR"}

    def _sym(idx: int) -> str:
        return str((atoms[idx].get("element") or atoms[idx].get("symbol") or "")).upper()

    # Map each bonding LMO (ipr > 1.35) to its top-2 atoms.
    bonding_by_pair: dict[tuple[int, int], list[int]] = {}
    for k in range(n_lmo):
        p_row = pops[k]
        ipr = 1.0 / max(float(np.sum(p_row ** 2)), 1e-9)
        if ipr < 1.30:
            continue
        top2 = np.argsort(-p_row)[:2]
        if p_row[top2[0]] + p_row[top2[1]] > 0.78 and p_row[top2[1]] > 0.14:
            pair = (min(int(top2[0]), int(top2[1])), max(int(top2[0]), int(top2[1])))
            bonding_by_pair.setdefault(pair, []).append(k)

    # 1. Look for collinear 3c-4e trans hypervalent axes (L1 - M - L2, angle >= 160 deg).
    for center in range(n_atoms):
        if _sym(center) not in hyper_elements:
            continue
        nbrs = [nb for nb in adj[center] if _sym(nb) != "H"]
        if len(nbrs) < 2:
            continue
        trans_axes: list[tuple[int, int, list[int]]] = []
        used_nbrs: set[int] = set()
        for i_idx, n1 in enumerate(nbrs):
            if n1 in used_nbrs:
                continue
            v1 = coords[n1] - coords[center]
            v1 /= float(np.linalg.norm(v1)) + 1e-12
            for n2 in nbrs[i_idx + 1 :]:
                if n2 in used_nbrs:
                    continue
                v2 = coords[n2] - coords[center]
                v2 /= float(np.linalg.norm(v2)) + 1e-12
                if float(np.dot(v1, v2)) < -0.94:  # angle > ~160 deg
                    p1 = (min(center, n1), max(center, n1))
                    p2 = (min(center, n2), max(center, n2))
                    lmos1 = bonding_by_pair.get(p1, [])
                    lmos2 = bonding_by_pair.get(p2, [])
                    if len(lmos1) == 1 and len(lmos2) == 1:
                        trans_axes.append((n1, n2, sorted([lmos1[0], lmos2[0]])))
                        used_nbrs.add(n1)
                        used_nbrs.add(n2)
                        break

        if trans_axes:
            all_at_set = {center}
            ch_specs: list[tuple[list[int], list[int]]] = []
            for n1, n2, lmo_ids in trans_axes:
                ch_at = sorted([center, n1, n2])
                all_at_set.update(ch_at)
                ch_specs.append((ch_at, lmo_ids))
            all_atoms = sorted(all_at_set)
            n_ax = len(trans_axes)
            tot_e = 4 * n_ax
            if n_ax == 1:
                label = f"Hypervalent 3c-4e σ axis ({len(all_atoms)}c-{tot_e}e)"
            else:
                label = f"Hypervalent {n_ax}×(3c-4e) σ axes ({len(all_atoms)}c-{tot_e}e)"
            return all_atoms, ch_specs, label

    # 2. Tetrahedral hypervalent / polar-covalent oxyanions & halides (SO4^2-, PO4^3-, ClO4^-, SiF4).
    for center in range(n_atoms):
        if _sym(center) not in hyper_elements:
            continue
        nbrs = [nb for nb in adj[center] if _sym(nb) != "H"]
        if len(nbrs) < 3 or len(nbrs) > 4:
            continue
        # Ensure non-planar (planar like SO3 is handled by pi-conjugation).
        pts = coords[[center] + nbrs]
        pts_c = pts - np.mean(pts, axis=0)
        _, sv, _ = np.linalg.svd(pts_c, full_matrices=False)
        if sv.size > 2 and sv[2] < 0.15:
            continue
        ch_specs = []
        for nb in sorted(nbrs):
            pair = (min(center, nb), max(center, nb))
            lmos = bonding_by_pair.get(pair, [])
            if len(lmos) == 1:
                ch_specs.append((sorted([center, nb]), lmos))
        if len(ch_specs) == len(nbrs):
            all_atoms = sorted([center] + nbrs)
            tot_e = 2 * len(ch_specs)
            label = f"Hypervalent {len(ch_specs)}×(2c-2e) polar-covalent ({len(all_atoms)}c-{tot_e}e)"
            return all_atoms, ch_specs, label

    return None


def _detect_subsystems(
    atoms: list[dict],
    c_lmo: np.ndarray,
    layout: _BasisLayout,
    ao_ix: list[np.ndarray],
    mol,
    bonded_orig: set[tuple[int, int]],
) -> tuple[list[int], list[tuple[list[int], np.ndarray]], np.ndarray, str, bool, dict[str, Any]]:
    """Detect active resonance channels.

    Returns ``(all_atoms, [(ch_atoms, c_ch), ...], active_projector_cols, label, is_pi, meta)``.
    ``active_projector_cols`` has shape ``(n_nao, n_active_lmo)`` spanning the exact
    active orbital subspace so spectator (inactive) LMOs can be separated cleanly
    for formal-charge calculation and open-shell beta-spin projection.
    """
    n_atoms = len(atoms)
    n_lmo = c_lmo.shape[1]
    if n_lmo == 0 or n_atoms == 0:
        return [], [], np.zeros((c_lmo.shape[0], 0)), "none", False, {}

    n_nao = c_lmo.shape[0]
    nao_l = np.array([layout.angular[i] for i in range(n_nao)], dtype=int)
    s_mask = nao_l == 0
    p_mask = nao_l == 1
    p_shells = _p_shells(mol, layout)
    pops = _lmo_atom_populations(c_lmo, ao_ix)

    s_frac = np.zeros(n_lmo, dtype=float)
    p_frac = np.zeros(n_lmo, dtype=float)
    for k in range(n_lmo):
        v2 = c_lmo[:, k] ** 2
        norm2 = float(np.sum(v2)) or 1.0
        s_frac[k] = float(np.sum(v2[s_mask])) / norm2
        p_frac[k] = float(np.sum(v2[p_mask])) / norm2

    heavy_list = sorted(
        i for i, a in enumerate(atoms) if str((a.get("element") or a.get("symbol") or "")).upper() != "H"
    )
    heavy_atoms = set(heavy_list)
    coords_all = np.array([atoms[i]["xyz"] for i in range(n_atoms)], dtype=float)

    # Step 0: Check hypervalent 3c-4e trans axes / tetrahedral oxyanions FIRST
    # when the molecule has a non-planar/T-shaped/octahedral hypervalent center
    # (so ClF3/SF6/SO4^2- don't accidentally grab F/O lone pairs as a fake pi system).
    hyper = _detect_hypervalent_channels(atoms, c_lmo, pops, bonded_orig)
    if hyper is not None:
        h_atoms, h_specs, h_label = hyper
        # Verify it's not a simple planar pi molecule (e.g. SO2/SO3 already excluded above).
        channels = [(ch_at, c_lmo[:, lmo_ids]) for ch_at, lmo_ids in h_specs]
        active_ids = sorted({idx for _, lmo_ids in h_specs for idx in lmo_ids})
        return (
            h_atoms,
            channels,
            c_lmo[:, active_ids],
            h_label,
            False,
            {"kind": "hypervalent", "ch_atoms_list": [ch_at for ch_at, _ in h_specs]},
        )

    # Step 1: Pure pi orbitals (s < 8%, p > 70%, on heavy atoms).
    pi_candidates: list[int] = []
    for k in range(n_lmo):
        heavy_pop = sum(pops[k, a] for a in heavy_atoms)
        if s_frac[k] < 0.08 and p_frac[k] > 0.70 and heavy_pop > 0.85:
            pi_candidates.append(k)

    if pi_candidates and len(heavy_list) >= 2:
        h_coords = coords_all[heavy_list]
        h_centered = h_coords - np.mean(h_coords, axis=0)
        _, h_svals, h_vt = np.linalg.svd(h_centered, full_matrices=True)
        is_linear_heavy = len(heavy_list) == 2 or (h_svals.size > 1 and h_svals[1] < 5e-2)
        is_planar_heavy = (not is_linear_heavy) and len(heavy_list) >= 3 and (h_svals.size > 2 and h_svals[2] < 5e-2)

        if is_linear_heavy:
            c_pi_all = c_lmo[:, pi_candidates]
            ch_mats, axes_pair = _split_linear_pi_channels(c_pi_all, h_coords, p_shells)
            agg = np.sum(np.hstack(ch_mats) ** 2, axis=1)
            atom_pops = [float(np.sum(agg[ao_ix[a]])) for a in range(n_atoms)]
            chosen_atoms = sorted(a for a in heavy_list if atom_pops[a] > 0.12)
            if len(chosen_atoms) >= 2 and all(1 <= ch.shape[1] <= len(chosen_atoms) for ch in ch_mats):
                total_e = 2 * sum(ch.shape[1] for ch in ch_mats)
                label = (
                    f"πx ⊗ πy subsystem ({len(chosen_atoms)}c-{total_e}e)"
                    if len(ch_mats) == 2
                    else f"π-conjugated subsystem ({len(chosen_atoms)}c-{total_e}e)"
                )
                channels = [(chosen_atoms, ch) for ch in ch_mats]
                meta = {"kind": "linear_pi", "axes": axes_pair, "chosen_atoms": chosen_atoms}
                return chosen_atoms, channels, np.hstack(ch_mats), label, True, meta

        elif is_planar_heavy:
            n_vec = h_vt[2]
            p_norm = _p_direction_projector(n_nao, p_shells, n_vec)
            planar_pi = [
                k for k in pi_candidates
                if float(c_lmo[:, k] @ p_norm @ c_lmo[:, k]) > 0.72
            ]
            if planar_pi:
                agg = np.sum(pops[planar_pi, :], axis=0)
                chosen_atoms = sorted(a for a in heavy_list if agg[a] > 0.12)
                if len(chosen_atoms) >= 2 and 1 <= len(planar_pi) <= len(chosen_atoms):
                    c_pi = c_lmo[:, planar_pi]
                    label = f"π-conjugated subsystem ({len(chosen_atoms)}c-{2 * len(planar_pi)}e)"
                    meta = {"kind": "planar_pi", "normal": n_vec, "chosen_atoms": chosen_atoms}
                    return chosen_atoms, [(chosen_atoms, c_pi)], c_pi, label, True, meta

    # 1b. Non-planar 3D molecule with a local conjugated or linear pi fragment.
    if pi_candidates:
        adj_pi: dict[int, set[int]] = {k: set() for k in pi_candidates}
        atom_support = {k: {a for a in heavy_list if pops[k, a] > 0.12} for k in pi_candidates}
        for i_idx, k1 in enumerate(pi_candidates):
            for k2 in pi_candidates[i_idx + 1 :]:
                if atom_support[k1] & atom_support[k2]:
                    adj_pi[k1].add(k2)
                    adj_pi[k2].add(k1)
        visited: set[int] = set()
        components: list[list[int]] = []
        for k in pi_candidates:
            if k in visited:
                continue
            comp: list[int] = []
            stack = [k]
            visited.add(k)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in adj_pi[cur]:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            components.append(sorted(comp))

        def _comp_atoms(comp: list[int]) -> list[int]:
            agg = np.sum(pops[comp, :], axis=0)
            return sorted(a for a in heavy_list if agg[a] > 0.12)

        best_comp = max(components, key=lambda cl: (len(_comp_atoms(cl)), len(cl)))
        chosen_atoms = _comp_atoms(best_comp)
        if len(chosen_atoms) >= 2:
            sub_coords = coords_all[chosen_atoms]
            c_sub = c_lmo[:, best_comp]
            ch_mats, axes_pair = _split_linear_pi_channels(c_sub, sub_coords, p_shells)
            if all(1 <= ch.shape[1] <= len(chosen_atoms) for ch in ch_mats):
                total_e = 2 * sum(ch.shape[1] for ch in ch_mats)
                label = (
                    f"πx ⊗ πy subsystem ({len(chosen_atoms)}c-{total_e}e)"
                    if len(ch_mats) == 2
                    else f"π-conjugated subsystem ({len(chosen_atoms)}c-{total_e}e)"
                )
                channels = [(chosen_atoms, ch) for ch in ch_mats]
                meta = {"kind": "local_pi", "axes": axes_pair, "chosen_atoms": chosen_atoms}
                return chosen_atoms, channels, np.hstack(ch_mats), label, True, meta

    # Step 2: Delocalized valence LMOs (IPR > 2.05).
    ipr = np.array([1.0 / max(float(np.sum(pops[k] ** 2)), 1e-9) for k in range(n_lmo)])
    deloc = [k for k in range(n_lmo) if ipr[k] > 2.05]
    if deloc:
        agg = np.sum(pops[deloc, :], axis=0)
        chosen_atoms = sorted(a for a in range(n_atoms) if agg[a] > 0.15)
        if 2 <= len(chosen_atoms) <= 8 and len(deloc) <= len(chosen_atoms):
            c_sel = c_lmo[:, sorted(deloc)]
            return (
                chosen_atoms,
                [(chosen_atoms, c_sel)],
                c_sel,
                f"Delocalized valence subsystem ({len(chosen_atoms)}c-{2 * len(deloc)}e)",
                False,
                {"kind": "valence", "chosen_atoms": chosen_atoms},
            )

    # Step 3: Small molecule fallback (e.g. H2, HF, H2O, NH3).
    if n_atoms <= 6:
        max_pairs = min(n_lmo, max(1, n_atoms - 1) if n_atoms >= 3 else n_atoms)
        bonding_lmos = sorted(np.argsort(-ipr)[:max_pairs].tolist())
        agg = np.sum(pops[bonding_lmos, :], axis=0)
        chosen_atoms = sorted(a for a in range(n_atoms) if agg[a] > 0.10)
        if len(chosen_atoms) >= 2 and len(bonding_lmos) <= len(chosen_atoms):
            c_sel = c_lmo[:, bonding_lmos]
            return (
                chosen_atoms,
                [(chosen_atoms, c_sel)],
                c_sel,
                f"Valence bonding subsystem ({len(chosen_atoms)}c-{2 * len(bonding_lmos)}e)",
                False,
                {"kind": "valence", "chosen_atoms": chosen_atoms},
            )

    top_lmos = sorted(np.argsort(-ipr)[: min(4, n_lmo)].tolist())
    agg = np.sum(pops[top_lmos, :], axis=0)
    chosen_atoms = sorted(np.argsort(-agg)[: min(5, n_atoms)].tolist())
    c_sel = c_lmo[:, top_lmos]
    return (
        chosen_atoms,
        [(chosen_atoms, c_sel)],
        c_sel,
        f"Top delocalized valence subsystem ({len(chosen_atoms)}c-{2 * len(top_lmos)}e)",
        False,
        {"kind": "valence", "chosen_atoms": chosen_atoms},
    )


def _match_beta_channels(
    c_lmo_b: np.ndarray,
    layout: _BasisLayout,
    ao_ix: list[np.ndarray],
    mol,
    atoms: list[dict],
    alpha_channels: list[tuple[list[int], np.ndarray]],
    meta: dict[str, Any],
) -> tuple[list[tuple[list[int], np.ndarray]], np.ndarray]:
    """Extract beta-spin active channels matching the alpha-spin subsystem geometry."""
    n_nao = c_lmo_b.shape[0]
    n_b = c_lmo_b.shape[1]
    if n_b == 0:
        return [(ch_at, np.zeros((n_nao, 0))) for ch_at, _ in alpha_channels], np.zeros((n_nao, 0))

    p_shells = _p_shells(mol, layout)
    nao_l = np.array([layout.angular[i] for i in range(n_nao)], dtype=int)
    s_mask = nao_l == 0
    p_mask = nao_l == 1
    pops_b = _lmo_atom_populations(c_lmo_b, ao_ix)
    kind = meta.get("kind", "")

    if kind in ("linear_pi", "local_pi") and meta.get("axes") is not None:
        chosen_atoms = meta["chosen_atoms"]
        e1, e2 = meta["axes"]
        p1 = _p_direction_projector(n_nao, p_shells, e1)
        p2 = _p_direction_projector(n_nao, p_shells, e2)
        p_perp = p1 + p2
        cand = []
        for k in range(n_b):
            v = c_lmo_b[:, k]
            v2 = v * v
            n2 = float(np.sum(v2)) or 1.0
            on_sub = sum(pops_b[k, a] for a in chosen_atoms)
            if float(np.sum(v2[s_mask])) / n2 < 0.08 and float(v @ p_perp @ v) > 0.70 and on_sub > 0.80:
                cand.append(k)
        if not cand:
            return [(ch_at, np.zeros((n_nao, 0))) for ch_at, _ in alpha_channels], np.zeros((n_nao, 0))
        coords = np.array([atoms[a]["xyz"] for a in chosen_atoms], dtype=float)
        ch_mats, _ = _split_linear_pi_channels(c_lmo_b[:, cand], coords, p_shells, e1, e2)
        if len(ch_mats) < len(alpha_channels):
            ch_mats = ch_mats + [np.zeros((n_nao, 0))] * (len(alpha_channels) - len(ch_mats))
        out = [(alpha_channels[i][0], ch_mats[i]) for i in range(len(alpha_channels))]
        non_empty = [m for _, m in out if m.shape[1] > 0]
        return out, (np.hstack(non_empty) if non_empty else np.zeros((n_nao, 0)))

    if kind == "planar_pi" and "normal" in meta:
        chosen_atoms = meta["chosen_atoms"]
        p_norm = _p_direction_projector(n_nao, p_shells, meta["normal"])
        cand = []
        for k in range(n_b):
            v = c_lmo_b[:, k]
            v2 = v * v
            n2 = float(np.sum(v2)) or 1.0
            on_sub = sum(pops_b[k, a] for a in chosen_atoms)
            if float(np.sum(v2[s_mask])) / n2 < 0.08 and float(np.sum(v2[p_mask])) / n2 > 0.70 and float(v @ p_norm @ v) > 0.70 and on_sub > 0.80:
                cand.append(k)
        c_sel = c_lmo_b[:, cand] if cand else np.zeros((n_nao, 0))
        return [(chosen_atoms, c_sel)], c_sel

    # Generic overlap matching against each alpha channel's orbital subspace.
    used_b: set[int] = set()
    out_channels: list[tuple[list[int], np.ndarray]] = []
    all_selected: list[int] = []
    for ch_at, c_a in alpha_channels:
        if c_a.shape[1] == 0:
            out_channels.append((ch_at, np.zeros((n_nao, 0))))
            continue
        p_a = c_a @ c_a.T
        scores = [(k, float(c_lmo_b[:, k] @ p_a @ c_lmo_b[:, k])) for k in range(n_b) if k not in used_b]
        picked = [k for k, sc in sorted(scores, key=lambda kv: -kv[1]) if sc > 0.55][: c_a.shape[1]]
        used_b.update(picked)
        all_selected.extend(picked)
        out_channels.append((ch_at, c_lmo_b[:, sorted(picked)] if picked else np.zeros((n_nao, 0))))
    c_all_b = c_lmo_b[:, sorted(all_selected)] if all_selected else np.zeros((n_nao, 0))
    return out_channels, c_all_b


def _spectator_electrons_per_atom(
    c_lmo_all: np.ndarray,
    c_active: np.ndarray,
    ao_ix: list[np.ndarray],
    electrons_per_orbital: float,
) -> np.ndarray:
    """Count integer/half-integer spectator (inactive) valence electrons owned by each atom.

    Projects out the active subspace ``c_active`` from ``c_lmo_all``, then classifies
    each remaining inactive LMO as either a 1-center lone pair (+e on top atom) or a
    2-center bond (+e/2 on top 2 atoms). By construction, the sum across all atoms
    equals ``electrons_per_orbital * (n_total - n_active)`` exactly.
    """
    n_atoms = len(ao_ix)
    owned = np.zeros(n_atoms, dtype=float)
    n_tot = c_lmo_all.shape[1]
    if n_tot == 0:
        return owned

    if c_active.shape[1] > 0:
        p_act = c_active @ c_active.T
        # Find orbitals orthogonal to the active subspace via SVD of (I - P_act) C_all.
        c_rem = c_lmo_all - p_act @ c_lmo_all
        # Keep columns with significant remaining norm (> 0.5 -> inactive LMOs).
        norms = np.linalg.norm(c_rem, axis=0)
        inact_cols = [k for k in range(n_tot) if norms[k] > 0.50]
        if not inact_cols:
            return owned
        # Orthonormalize inactive columns via symmetric orthogonalization to stay localized.
        c_in = c_rem[:, inact_cols]
        s_in = c_in.T @ c_in
        ev, u = np.linalg.eigh(0.5 * (s_in + s_in.T))
        ev = np.maximum(ev, 1e-10)
        c_in = c_in @ (u @ np.diag(1.0 / np.sqrt(ev)) @ u.T)
    else:
        c_in = c_lmo_all

    pops = _lmo_atom_populations(c_in, ao_ix)
    for k in range(c_in.shape[1]):
        row = pops[k]
        order = np.argsort(-row)
        if row[order[0]] >= 0.72 or n_atoms == 1:
            owned[int(order[0])] += electrons_per_orbital
        else:
            owned[int(order[0])] += 0.5 * electrons_per_orbital
            owned[int(order[1])] += 0.5 * electrons_per_orbital
    return owned


def _format_formal_charge_sup(q: int) -> str:
    if q == 0:
        return ""
    if q == 1:
        return "⁺"
    if q == -1:
        return "⁻"
    sup = str(abs(q)).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{sup}⁺" if q > 0 else f"{sup}⁻"


def _format_lewis_label(
    lp_counts: dict[int, int],
    rad_counts: dict[int, int],
    bond_orders: dict[tuple[int, int], float],
    formal_charges: dict[int, int],
    atoms: list[dict],
    bonded_orig: set[tuple[int, int]],
    is_pi: bool,
) -> str:
    """Human-readable Lewis structure label with bond symbols (=, ≡, ··, –), radicals (•), and formal charges."""
    def _tag(orig_idx: int) -> str:
        sym = str((atoms[orig_idx].get("element") or atoms[orig_idx].get("symbol") or "?"))
        q = formal_charges.get(orig_idx, 0)
        return f"{sym}{orig_idx + 1}{_format_formal_charge_sup(q)}"

    parts: list[str] = []
    for a in sorted(set(lp_counts) | set(rad_counts)):
        lp = lp_counts.get(a, 0)
        rd = rad_counts.get(a, 0)
        dots = (":" * lp) + ("•" * rd)
        if dots:
            parts.append(f"{_tag(a)}{dots}")
    for (a, b) in sorted(bond_orders):
        bo = bond_orders[(a, b)]
        if bo <= 1e-6:
            continue
        is_sig = (a, b) in bonded_orig
        tot = (1.0 + bo) if (is_pi and is_sig) else bo
        if abs(tot - 3.0) < 0.15:
            sym = "≡"
        elif abs(tot - 2.5) < 0.15:
            sym = "⩧"
        elif abs(tot - 2.0) < 0.15:
            sym = "="
        elif abs(tot - 1.5) < 0.15:
            sym = "≒"
        elif abs(tot - 0.5) < 0.15:
            sym = "⋯"
        else:
            sym = "–"
        parts.append(f"{_tag(a)}{sym}{_tag(b)}")
    # If an atom has a non-zero formal charge not yet shown in parts, append it.
    shown = set(lp_counts) | set(rad_counts) | {a for pair in bond_orders for a in pair}
    for a, q in sorted(formal_charges.items()):
        if q != 0 and a not in shown:
            parts.append(_tag(a))
    return "  ".join(parts) if parts else "—"


def _subsystem_adjacency(
    atoms: list[dict],
    atom_indices: list[int],
    bonded_orig: set[tuple[int, int]],
) -> list[list[int]]:
    sub_map = {orig: sub for sub, orig in enumerate(atom_indices)}
    adj: list[list[int]] = [[] for _ in atom_indices]
    for i, j in bonded_orig:
        if i in sub_map and j in sub_map:
            si, sj = sub_map[i], sub_map[j]
            adj[si].append(sj)
            adj[sj].append(si)
    for row in adj:
        row.sort()
    return adj


def _project_molecule_2d(
    atoms: list[dict],
    chosen_atoms: list[int],
    bonded_orig: set[tuple[int, int]],
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Project 3D molecular coordinates onto a clean 2D plane (with slight tilt for 3D hypervalent)."""
    n_atoms = len(atoms)
    sub_set = set(chosen_atoms)
    if n_atoms <= 28:
        keep_indices = list(range(n_atoms))
    else:
        keep_set = set(chosen_atoms)
        for i, j in bonded_orig:
            if i in sub_set or j in sub_set:
                keep_set.add(i)
                keep_set.add(j)
        keep_indices = sorted(keep_set)

    keep_set = set(keep_indices)
    coords_all = np.array([atoms[i]["xyz"] for i in range(n_atoms)], dtype=float)
    sub_coords = coords_all[chosen_atoms] if chosen_atoms else coords_all[keep_indices]
    center = np.mean(sub_coords, axis=0)

    centered_sub = sub_coords - center
    if centered_sub.shape[0] >= 2:
        _, svals, vt = np.linalg.svd(centered_sub, full_matrices=True)
        # If 3D symmetric (e.g. Td SO4^2- or Oh SF6), apply a mild isometric tilt so
        # no two ligands project on top of each other!
        if svals.size > 2 and svals[2] > 0.25 * max(svals[0], 1e-6):
            # Isometric-style camera basis.
            u_axis = np.array([0.8660, -0.3536, 0.3536])
            v_axis = np.array([0.0, 0.7071, 0.7071])
            u_axis /= np.linalg.norm(u_axis)
            v_axis = v_axis - np.dot(v_axis, u_axis) * u_axis
            v_axis /= np.linalg.norm(v_axis)
        else:
            u_axis = vt[0]
            if svals.size > 1 and svals[1] > 1e-4:
                v_axis = vt[1]
            else:
                ref = np.array([0.0, 0.0, 1.0]) if abs(u_axis[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
                v_axis = np.cross(u_axis, ref)
                v_axis /= np.linalg.norm(v_axis) + 1e-12
    else:
        u_axis = np.array([1.0, 0.0, 0.0])
        v_axis = np.array([0.0, 1.0, 0.0])

    kept_coords = coords_all[keep_indices] - center
    xs = kept_coords @ u_axis
    ys = kept_coords @ v_axis
    max_extent = float(max(np.max(np.abs(xs)), np.max(np.abs(ys)), 1e-6))
    xs_norm = xs / max_extent
    ys_norm = ys / max_extent

    layout_atoms: list[dict[str, Any]] = []
    for pos, orig_idx in enumerate(keep_indices):
        sym = str((atoms[orig_idx].get("element") or atoms[orig_idx].get("symbol") or "?"))
        layout_atoms.append(
            {
                "index": int(orig_idx),
                "symbol": sym,
                "label": f"{sym}{orig_idx + 1}",
                "x": round(float(xs_norm[pos]), 4),
                "y": round(float(ys_norm[pos]), 4),
                "inSubsystem": orig_idx in sub_set,
            }
        )

    skeleton_bonds = [
        [int(i), int(j)] for (i, j) in sorted(bonded_orig) if i in keep_set and j in keep_set
    ]
    return layout_atoms, skeleton_bonds


def _run_channel_wfrt(
    c_sub_lmo: np.ndarray,
    f_nao: np.ndarray,
    ao_ix: list[np.ndarray],
    chosen_atoms: list[int],
    adj: list[list[int]],
    req_mode: str,
    scheme: str,
    max_lone_pairs: int | None,
    *,
    spin_single: bool = False,
) -> dict[str, Any]:
    """Run EzReson WFRT on one orthogonal channel (closed-shell or single-spin)."""
    n_at = len(chosen_atoms)
    n_p = c_sub_lmo.shape[1]
    if n_p == 0:
        return {
            "mode": "full",
            "totalEnumerated": 1,
            "rumerExcluded": 0,
            "activeCount": 1,
            "overlapRank": 1,
            "reproducibility": 1.0,
            "resonanceEnergyAu": 0.0,
            "items": [
                {
                    "lps": (),
                    "bds": (),
                    "projection": 1.0,
                    "coefficient": 1.0,
                    "weights": {k: 1.0 for k in WEIGHT_SCHEMES},
                    "re_rel_kcal": 0.0,
                }
            ],
        }

    scale_e = 1.0 if spin_single else 2.0
    e_tot_lmo = scale_e * float(np.trace(c_sub_lmo.T @ f_nao @ c_sub_lmo))
    d0 = scale_e * (c_sub_lmo @ c_sub_lmo.T)

    sub_ao_ix = [ao_ix[a] for a in chosen_atoms]
    c_rao = _rao_uni(d0, sub_ao_ix)
    at_ix_luo, c_luo, s_luo, f_luo = _build_luos(c_rao, f_nao)

    luo_lookup: dict[tuple[int, int], int] = {
        (int(at_ix_luo[idx, 0]), int(at_ix_luo[idx, 1])): idx for idx in range(len(at_ix_luo))
    }

    use_kekule = req_mode == "kekule" or (req_mode == "auto" and n_at > 6)
    if not use_kekule:
        est_count = 0
        eff_max_lp = n_p if max_lone_pairs is None else min(max_lone_pairs, n_p)
        min_lp = max(0, 2 * n_p - n_at)
        for n_lp in range(min_lp, min(eff_max_lp, n_at) + 1):
            n_bd = n_p - n_lp
            rem = n_at - n_lp
            if rem < 2 * n_bd:
                continue
            c_lp = math.comb(n_at, n_lp)
            c_bd = math.comb(rem, 2 * n_bd) * math.factorial(2 * n_bd) // (
                (2**n_bd) * math.factorial(n_bd)
            )
            est_count += c_lp * c_bd
        if est_count > 1200 and req_mode == "auto":
            use_kekule = True

    if use_kekule:
        raw_structures = _enumerate_kekule_structures(n_at, n_p, adj)
        effective_mode = "kekule"
        if not raw_structures:
            raw_structures = _enumerate_lewis_structures(n_at, n_p, max_lone_pairs)
            effective_mode = "full"
    else:
        raw_structures = _enumerate_lewis_structures(n_at, n_p, max_lone_pairs)
        effective_mode = "full"

    if not raw_structures:
        raise ValueError("No valid Lewis structures could be enumerated for this subsystem.")

    luo_ix_all = np.zeros((len(raw_structures), n_p), dtype=int)
    for s_idx, (lps, bds) in enumerate(raw_structures):
        col = 0
        for a, b in bds:
            luo_ix_all[s_idx, col] = luo_lookup[(a, b)]
            col += 1
        for a in lps:
            luo_ix_all[s_idx, col] = luo_lookup[(a, -1)]
            col += 1

    s_luo_lmo = c_luo.T @ c_sub_lmo
    projections = np.zeros(len(raw_structures), dtype=float)
    for i in range(len(raw_structures)):
        det_val = float(np.linalg.det(s_luo_lmo[luo_ix_all[i], :]))
        projections[i] = det_val if spin_single else (det_val * det_val)

    order = np.argsort(-np.abs(projections))
    raw_structures = [raw_structures[i] for i in order]
    luo_ix_all = luo_ix_all[order]
    projections = projections[order]
    total_enumerated = len(raw_structures)

    if effective_mode == "full":
        keep_idx = [i for i, (_lps, bds) in enumerate(raw_structures) if _obeys_rumer(bds)]
        rumer_excluded = total_enumerated - len(keep_idx)
    else:
        keep_idx = list(range(total_enumerated))
        rumer_excluded = 0

    if not keep_idx:
        keep_idx = [0]
    if len(keep_idx) > _MAX_ACTIVE_FOR_RIDGE:
        keep_idx = keep_idx[:_MAX_ACTIVE_FOR_RIDGE]

    pr = projections[keep_idx].reshape(-1, 1)
    luo_ix_r = luo_ix_all[keep_idx]

    sr, fr, rank = _overlap_fock_lewis(luo_ix_r, s_luo, f_luo, spin_single=spin_single)
    ridge_a = 1e-10
    cr = np.linalg.pinv(sr @ sr + ridge_a * np.eye(len(keep_idx))) @ sr @ pr
    norm_sq = float((cr.T @ sr @ cr).item())
    if norm_sq > 1e-15:
        cr = cr / math.sqrt(norm_sq)

    reprod_raw = float((pr.T @ cr).item())
    if reprod_raw < 0.0:
        cr = -cr
        reprod_raw = -reprod_raw
    reproducibility = max(0.0, min(1.0, reprod_raw))
    weights_by_scheme = _compute_weights(cr, sr, pr)

    er = np.diag(fr)
    er_min = float(np.min(er))
    resonance_energy_au = er_min - e_tot_lmo
    re_rel_kcal = (er - er_min) * AU_TO_KCAL

    active_items: list[dict[str, Any]] = []
    for local_i, global_i in enumerate(keep_idx):
        lps, bds = raw_structures[global_i]
        orig_lps = tuple(sorted(chosen_atoms[a] for a in lps))
        orig_bds = tuple(
            sorted((min(chosen_atoms[a], chosen_atoms[b]), max(chosen_atoms[a], chosen_atoms[b])) for a, b in bds)
        )
        active_items.append(
            {
                "lps": orig_lps,
                "bds": orig_bds,
                "projection": abs(float(projections[global_i])),
                "coefficient": float(cr[local_i, 0]),
                "weights": {k: float(v[local_i]) for k, v in weights_by_scheme.items()},
                "re_rel_kcal": float(re_rel_kcal[local_i]),
            }
        )

    return {
        "mode": effective_mode,
        "totalEnumerated": total_enumerated,
        "rumerExcluded": rumer_excluded,
        "activeCount": len(keep_idx),
        "overlapRank": rank,
        "reproducibility": reproducibility,
        "resonanceEnergyAu": resonance_energy_au,
        "items": active_items,
    }


def _combine_channels(
    channel_results: list[dict[str, Any]],
    channel_spins: list[str],
    scheme: str,
    max_per_channel: int = 12,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Take the exact direct product of independent channels (spatial and/or alpha x beta),
    merging chemically identical Lewis structures.

    ``channel_spins[i]`` is ``"both"`` (closed-shell paired channel), ``"alpha"``, or ``"beta"``.
    """
    # Trim ultra-tiny tail structures per channel only when product would explode (> 2000).
    trimmed_lists: list[list[dict[str, Any]]] = []
    est_prod = 1
    for res in channel_results:
        est_prod *= max(1, len(res["items"]))
    for res in channel_results:
        items = sorted(res["items"], key=lambda it: -it["weights"][scheme])
        if est_prod > 1500:
            items = items[:max_per_channel]
        trimmed_lists.append(items)

    merged: dict[Any, dict[str, Any]] = {}
    for combo in itertools.product(*trimmed_lists):
        a_1c: dict[int, int] = {}
        b_1c: dict[int, int] = {}
        bond_half: dict[tuple[int, int], int] = {}  # counts in units of 0.5 bond order
        w_prod = {k: 1.0 for k in WEIGHT_SCHEMES}
        p_prod = 1.0
        c_prod = 1.0
        e_prod = 0.0

        for it, sp in zip(combo, channel_spins):
            for k in WEIGHT_SCHEMES:
                w_prod[k] *= it["weights"][k]
            p_prod *= it["projection"]
            c_prod *= it["coefficient"]
            e_prod += it["re_rel_kcal"]

            if sp == "both":
                for a in it["lps"]:
                    a_1c[a] = a_1c.get(a, 0) + 1
                    b_1c[a] = b_1c.get(a, 0) + 1
                for pair in it["bds"]:
                    bond_half[pair] = bond_half.get(pair, 0) + 2
            elif sp == "alpha":
                for a in it["lps"]:
                    a_1c[a] = a_1c.get(a, 0) + 1
                for pair in it["bds"]:
                    bond_half[pair] = bond_half.get(pair, 0) + 1
            else:  # beta
                for a in it["lps"]:
                    b_1c[a] = b_1c.get(a, 0) + 1
                for pair in it["bds"]:
                    bond_half[pair] = bond_half.get(pair, 0) + 1

        # Pair alpha and beta 1c electrons on the same atom into lone pairs (••);
        # leftover unpaired electrons are radicals (•).
        lp_counts: dict[int, int] = {}
        rad_counts: dict[int, int] = {}
        for a in set(a_1c) | set(b_1c):
            na = a_1c.get(a, 0)
            nb = b_1c.get(a, 0)
            lp = min(na, nb)
            rd = abs(na - nb)
            if lp > 0:
                lp_counts[a] = lp
            if rd > 0:
                rad_counts[a] = rd

        key = (
            tuple(sorted(lp_counts.items())),
            tuple(sorted(rad_counts.items())),
            tuple(sorted(bond_half.items())),
        )
        if key not in merged:
            merged[key] = {
                "lp_counts": lp_counts,
                "rad_counts": rad_counts,
                "bond_half": bond_half,
                "projection": p_prod,
                "coefficient": c_prod,
                "weights": w_prod,
                "re_rel_kcal": e_prod,
            }
        else:
            entry = merged[key]
            for k in WEIGHT_SCHEMES:
                entry["weights"][k] += w_prod[k]
            entry["projection"] = max(entry["projection"], p_prod)
            entry["coefficient"] = math.copysign(
                math.hypot(entry["coefficient"], c_prod), entry["coefficient"]
            )
            entry["re_rel_kcal"] = min(entry["re_rel_kcal"], e_prod)

    combined = list(merged.values())
    # Renormalize weights cleanly if trimming dropped tiny tail contributions.
    for k in WEIGHT_SCHEMES:
        tot = sum(it["weights"][k] for it in combined)
        if tot > 1e-12 and abs(tot - 1.0) > 1e-6:
            for it in combined:
                it["weights"][k] /= tot

    # Shift relative energies so minimum is 0.0.
    if combined:
        e_min = min(it["re_rel_kcal"] for it in combined)
        for it in combined:
            it["re_rel_kcal"] = max(0.0, it["re_rel_kcal"] - e_min)

    reprod = 1.0
    tot_enum = 1
    rumer_ex = 0
    rank_prod = 1
    re_au = 0.0
    for res in channel_results:
        reprod *= res["reproducibility"]
        tot_enum *= res["totalEnumerated"]
        rumer_ex += res["rumerExcluded"]
        rank_prod *= res["overlapRank"]
        re_au += res["resonanceEnergyAu"]

    stats = {
        "mode": channel_results[0]["mode"],
        "totalEnumerated": tot_enum,
        "rumerExcluded": rumer_ex,
        "activeCount": len(combined),
        "overlapRank": rank_prod,
        "reproducibility": reprod,
        "resonanceEnergyAu": re_au,
    }
    return combined, stats


def compute(
    mf,
    atoms: list[dict],
    *,
    mode: str = "auto",
    weight_scheme: str = "p2wso",
    max_lone_pairs: int | None = None,
    subsystem_atoms: list[int] | None = None,
    max_structures: int = 25,
) -> dict[str, Any]:
    """Run EzReson WFRT resonance analysis on a converged molecular mean-field object.

    Supports both closed-shell (RHF/RKS) and open-shell (UHF/UKS/ROHF/ROKS) wavefunctions,
    as well as linear multi-pi systems and hypervalent molecules.
    """
    mol = mf.mol
    spin = int(getattr(mol, "spin", 0))
    is_open_shell = spin != 0

    scheme = weight_scheme.lower().strip()
    if scheme not in WEIGHT_SCHEMES:
        scheme = "p2wso"

    overlap, _density, sds = _density_matrices(mf)
    layout = _BasisLayout(mol)
    nao_basis = _build_naos(mol, overlap, sds, layout)
    nao_to_ao = nao_basis.nao_to_ao
    ao_ix = [np.where(layout.atom == a)[0].astype(int) for a in range(layout.n_atoms)]
    n_core = core_orbitals.n_core_orbitals(mol)

    bonds_raw = geometry.perceive_bonds(atoms)
    bonded_orig: set[tuple[int, int]] = set()
    for b in bonds_raw:
        i, j = (int(b["i"]), int(b["j"])) if isinstance(b, dict) else (int(b[0]), int(b[1]))
        bonded_orig.add((min(i, j), max(i, j)))

    req_mode = mode.lower().strip()
    if req_mode not in ("auto", "full", "kekule"):
        req_mode = "auto"

    mo_coeff = np.asarray(mf.mo_coeff, dtype=float)
    mo_occ = np.asarray(mf.mo_occ, dtype=float)
    f_ao_raw = mf.get_fock()

    if not is_open_shell and mo_coeff.ndim == 2:
        occ_idx = np.where(mo_occ > 1.5)[0]
        val_occ_idx = occ_idx[n_core:] if len(occ_idx) > n_core else occ_idx
        if len(val_occ_idx) == 0:
            raise ValueError("No occupied valence orbitals available for resonance analysis.")

        f_ao = np.asarray(f_ao_raw, dtype=float)
        f_nao = nao_to_ao @ f_ao @ nao_to_ao.T
        f_nao = 0.5 * (f_nao + f_nao.T)

        c_val_nao = nao_to_ao @ overlap @ mo_coeff[:, val_occ_idx]
        c_lmo, _e_lmo = _pipek_mezey_nao(c_val_nao, f_nao, ao_ix)

        if subsystem_atoms:
            chosen_atoms = sorted({int(a) for a in subsystem_atoms if 0 <= int(a) < len(atoms)})
            if len(chosen_atoms) < 2:
                raise ValueError("Resonance subsystem requires at least 2 atoms.")
            chosen_lmos = [
                k for k in range(c_lmo.shape[1])
                if sum(float(np.sum((c_lmo[:, k] ** 2)[ao_ix[a]])) for a in chosen_atoms) > 0.65
            ]
            if not chosen_lmos:
                raise ValueError("No localized valence orbitals reside on the selected atoms.")
            c_act = c_lmo[:, chosen_lmos]
            channels = [(chosen_atoms, c_act)]
            sub_label = f"Custom subsystem ({len(chosen_atoms)}c-{2 * len(chosen_lmos)}e)"
            is_pi_subsystem = False
        else:
            chosen_atoms, channels, c_act, sub_label, is_pi_subsystem, _meta = _detect_subsystems(
                atoms, c_lmo, layout, ao_ix, mol, bonded_orig
            )

        n_e = 2 * sum(c_ch.shape[1] for _, c_ch in channels)
        total_pairs = n_e // 2
        if len(chosen_atoms) < 2 or total_pairs < 1:
            raise ValueError("Could not identify a multi-center resonance subsystem for this molecule.")

        spectator_e = _spectator_electrons_per_atom(c_lmo, c_act, ao_ix, electrons_per_orbital=2.0)
        spectator_rad_counts: dict[int, int] = {}

        channel_results = []
        channel_spins = []
        for ch_atoms, c_ch in channels:
            ch_adj = _subsystem_adjacency(atoms, ch_atoms, bonded_orig)
            channel_results.append(
                _run_channel_wfrt(
                    c_ch, f_nao, ao_ix, ch_atoms, ch_adj, req_mode, scheme, max_lone_pairs, spin_single=False
                )
            )
            channel_spins.append("both")
    else:
        # Open-shell (UHF/UKS or ROHF/ROKS): exact alpha x beta spin-separated WFRT.
        if mo_coeff.ndim == 3:
            c_a_ao, c_b_ao = mo_coeff[0], mo_coeff[1]
            occ_a, occ_b = mo_occ[0], mo_occ[1]
            f_a_ao = np.asarray(f_ao_raw[0], dtype=float)
            f_b_ao = np.asarray(f_ao_raw[1], dtype=float)
            idx_a = np.where(occ_a > 0.5)[0]
            idx_b = np.where(occ_b > 0.5)[0]
        else:
            c_a_ao = c_b_ao = mo_coeff
            f_a_ao = f_b_ao = np.asarray(f_ao_raw, dtype=float)
            idx_a = np.where(mo_occ >= 0.5)[0]
            idx_b = np.where(mo_occ >= 1.5)[0]

        val_a = idx_a[n_core:] if len(idx_a) > n_core else idx_a
        val_b = idx_b[n_core:] if len(idx_b) > n_core else idx_b
        if len(val_a) == 0:
            raise ValueError("No occupied alpha valence orbitals available for resonance analysis.")

        f_nao_a = 0.5 * (nao_to_ao @ f_a_ao @ nao_to_ao.T + (nao_to_ao @ f_a_ao @ nao_to_ao.T).T)
        f_nao_b = 0.5 * (nao_to_ao @ f_b_ao @ nao_to_ao.T + (nao_to_ao @ f_b_ao @ nao_to_ao.T).T)

        c_lmo_a, _ = _pipek_mezey_nao(nao_to_ao @ overlap @ c_a_ao[:, val_a], f_nao_a, ao_ix)
        c_lmo_b, _ = (
            _pipek_mezey_nao(nao_to_ao @ overlap @ c_b_ao[:, val_b], f_nao_b, ao_ix)
            if len(val_b) > 0
            else (np.zeros((nao_to_ao.shape[0], 0)), np.zeros((0,)))
        )

        if subsystem_atoms:
            chosen_atoms = sorted({int(a) for a in subsystem_atoms if 0 <= int(a) < len(atoms)})
            if len(chosen_atoms) < 2:
                raise ValueError("Resonance subsystem requires at least 2 atoms.")
            lmos_a = [
                k for k in range(c_lmo_a.shape[1])
                if sum(float(np.sum((c_lmo_a[:, k] ** 2)[ao_ix[a]])) for a in chosen_atoms) > 0.65
            ]
            c_act_a = c_lmo_a[:, lmos_a]
            alpha_channels = [(chosen_atoms, c_act_a)]
            is_pi_subsystem = False
            meta = {"kind": "custom", "chosen_atoms": chosen_atoms}
        else:
            chosen_atoms, alpha_channels, c_act_a, _base_label, is_pi_subsystem, meta = _detect_subsystems(
                atoms, c_lmo_a, layout, ao_ix, mol, bonded_orig
            )

        beta_channels, c_act_b = _match_beta_channels(
            c_lmo_b, layout, ao_ix, mol, atoms, alpha_channels, meta
        )

        n_e_a = sum(c_ch.shape[1] for _, c_ch in alpha_channels)
        n_e_b = sum(c_ch.shape[1] for _, c_ch in beta_channels)
        n_e = n_e_a + n_e_b
        total_pairs = (n_e + 1) // 2
        if len(chosen_atoms) < 2 or n_e < 1:
            raise ValueError("Could not identify a multi-center open-shell resonance subsystem.")

        kind = meta.get("kind", "")
        if kind == "linear_pi" and len(alpha_channels) == 2:
            sub_label = f"Open-shell πx ⊗ πy ({len(chosen_atoms)}c-{n_e}e, {n_e_a}α/{n_e_b}β)"
        elif is_pi_subsystem:
            sub_label = f"Open-shell π subsystem ({len(chosen_atoms)}c-{n_e}e, {n_e_a}α/{n_e_b}β)"
        else:
            sub_label = f"Open-shell valence ({len(chosen_atoms)}c-{n_e}e, {n_e_a}α/{n_e_b}β)"

        spec_a = _spectator_electrons_per_atom(c_lmo_a, c_act_a, ao_ix, electrons_per_orbital=1.0)
        spec_b = _spectator_electrons_per_atom(c_lmo_b, c_act_b, ao_ix, electrons_per_orbital=1.0)
        spectator_e = spec_a + spec_b
        spectator_spin = spec_a - spec_b
        n_spec_unpaired = max(0, int(round(abs(float(np.sum(spectator_spin))))))
        spectator_rad_counts: dict[int, int] = {}
        if n_spec_unpaired > 0:
            rem = n_spec_unpaired
            for a_idx in sorted(chosen_atoms, key=lambda idx: -abs(float(spectator_spin[idx]))):
                if rem <= 0:
                    break
                cnt = int(round(abs(float(spectator_spin[a_idx]))))
                if cnt <= 0 and abs(float(spectator_spin[a_idx])) >= 0.45:
                    cnt = 1
                if cnt > 0:
                    take = min(cnt, rem)
                    spectator_rad_counts[a_idx] = take
                    rem -= take

        channel_results = []
        channel_spins = []
        f_nao_avg = 0.5 * (f_nao_a + f_nao_b)
        for (ch_atoms, c_a), (_, c_b) in zip(alpha_channels, beta_channels):
            ch_adj = _subsystem_adjacency(atoms, ch_atoms, bonded_orig)
            use_paired = False
            if c_a.shape[1] > 0 and c_a.shape[1] == c_b.shape[1]:
                svals = np.linalg.svd(c_a.T @ c_b, compute_uv=False)
                if len(svals) > 0 and float(np.min(svals)) > 0.85:
                    use_paired = True
            if use_paired:
                # Spin-paired active channel inside a sigma-radical (e.g. NO2 pi_3^4):
                # run closed-shell paired WFRT on the channel natural orbitals to avoid
                # unphysical alpha/beta Linnett cross-terms.
                p_ch = c_a @ c_a.T + c_b @ c_b.T
                _evals, evecs = np.linalg.eigh(0.5 * (p_ch + p_ch.T))
                c_paired = evecs[:, -c_a.shape[1]:]
                channel_results.append(
                    _run_channel_wfrt(
                        c_paired, f_nao_avg, ao_ix, ch_atoms, ch_adj, req_mode, scheme, max_lone_pairs, spin_single=False
                    )
                )
                channel_spins.append("both")
            else:
                channel_results.append(
                    _run_channel_wfrt(
                        c_a, f_nao_a, ao_ix, ch_atoms, ch_adj, req_mode, scheme, max_lone_pairs, spin_single=True
                    )
                )
                channel_spins.append("alpha")
                channel_results.append(
                    _run_channel_wfrt(
                        c_b, f_nao_b, ao_ix, ch_atoms, ch_adj, req_mode, scheme, max_lone_pairs, spin_single=True
                    )
                )
                channel_spins.append("beta")

    combined_items, stats = _combine_channels(channel_results, channel_spins, scheme)

    # Valence electron counts per atom for exact formal-charge computation.
    val_e_atom = [
        _valence_electrons(
            str((atoms[a].get("element") or atoms[a].get("symbol") or "")),
            int(mol.atom_charge(a)) if a < mol.natm else 0,
        )
        for a in range(len(atoms))
    ]

    # Compute formal charges per structure and resonance-averaged bond orders / charges.
    res_bond_orders: dict[tuple[int, int], float] = {}
    avg_lp_electrons = {a: 0.0 for a in chosen_atoms}
    avg_radical_electrons = {a: 0.0 for a in chosen_atoms}
    avg_formal_charge = {a: 0.0 for a in chosen_atoms}

    for it in combined_items:
        lp_counts = it["lp_counts"]
        rad_counts = it["rad_counts"]
        bond_half = it["bond_half"]
        bond_orders_it = {pair: 0.5 * half for pair, half in bond_half.items()}
        it["bond_orders"] = bond_orders_it

        # Exact formal charge on each active atom: V(a) - (spectator_e[a] + active_owned[a]).
        f_charges: dict[int, int] = {}
        for a in chosen_atoms:
            active_owned = 2.0 * lp_counts.get(a, 0) + 1.0 * rad_counts.get(a, 0)
            for (i, j), bo in bond_orders_it.items():
                if i == a or j == a:
                    active_owned += bo
            q_val = val_e_atom[a] - (spectator_e[a] + active_owned)
            q_int = int(round(q_val))
            if q_int != 0:
                f_charges[a] = q_int
        it["formal_charges"] = f_charges

        w = float(it["weights"][scheme])
        for a in chosen_atoms:
            avg_lp_electrons[a] += 2.0 * lp_counts.get(a, 0) * w
            avg_radical_electrons[a] += 1.0 * (rad_counts.get(a, 0) + spectator_rad_counts.get(a, 0)) * w
            avg_formal_charge[a] += float(f_charges.get(a, 0)) * w
        for pair, bo in bond_orders_it.items():
            res_bond_orders[pair] = res_bond_orders.get(pair, 0.0) + bo * w

    bond_order_rows: list[dict[str, Any]] = []
    for (orig_i, orig_j), pi_bo in sorted(res_bond_orders.items(), key=lambda kv: -kv[1]):
        if pi_bo < 0.01:
            continue
        is_sigma_bonded = (orig_i, orig_j) in bonded_orig
        base_sigma = 1.0 if (is_sigma_bonded and is_pi_subsystem) else 0.0
        bond_order_rows.append(
            {
                "i": orig_i,
                "j": orig_j,
                "label": f"{(atoms[orig_i].get('element') or atoms[orig_i].get('symbol') or '?')}{orig_i + 1}–{(atoms[orig_j].get('element') or atoms[orig_j].get('symbol') or '?')}{orig_j + 1}",
                "resonanceOrder": round(pi_bo, 4),
                "totalOrder": round(base_sigma + pi_bo, 4),
                "bonded": is_sigma_bonded,
            }
        )

    combined_items.sort(key=lambda it: -it["weights"][scheme])
    structure_rows: list[dict[str, Any]] = []
    for rank_idx, it in enumerate(combined_items[:max_structures]):
        w_sel = float(it["weights"][scheme])
        if rank_idx >= 5 and w_sel < 0.001:
            continue
        # Expand lp_counts and rad_counts into flat index lists for JSON/Swift compatibility.
        lps_flat: list[int] = []
        for a, cnt in sorted(it["lp_counts"].items()):
            lps_flat.extend([int(a)] * cnt)
        display_rad_counts = dict(it["rad_counts"])
        for a, cnt in spectator_rad_counts.items():
            display_rad_counts[a] = display_rad_counts.get(a, 0) + cnt
        rads_flat: list[int] = []
        for a, cnt in sorted(display_rad_counts.items()):
            rads_flat.extend([int(a)] * cnt)
        # Expand full bonds (2 half-bonds = 1 entry) + track half-bonds separately.
        bds_flat: list[list[int]] = []
        half_bds_flat: list[list[int]] = []
        for (i, j), half in sorted(it["bond_half"].items()):
            full_cnt = half // 2
            rem_half = half % 2
            for _ in range(full_cnt):
                bds_flat.append([int(i), int(j)])
            if rem_half:
                half_bds_flat.append([int(i), int(j)])

        fc_json = {str(a): int(q) for a, q in sorted(it["formal_charges"].items()) if q != 0}

        structure_rows.append(
            {
                "rank": rank_idx + 1,
                "label": _format_lewis_label(
                    it["lp_counts"],
                    display_rad_counts,
                    it["bond_orders"],
                    it["formal_charges"],
                    atoms,
                    bonded_orig,
                    is_pi_subsystem,
                ),
                "lonePairs": lps_flat,
                "radicals": rads_flat,
                "bonds": bds_flat,
                "halfBonds": half_bds_flat,
                "formalCharges": fc_json,
                "projection": round(float(it["projection"]), 6),
                "coefficient": round(float(it["coefficient"]), 6),
                "weight": round(w_sel, 6),
                "weightPercent": round(w_sel * 100.0, 2),
                "weights": {k: round(float(v) * 100.0, 2) for k, v in it["weights"].items()},
                "relativeEnergyKcal": round(float(it["re_rel_kcal"]), 2),
            }
        )

    atom_summary = [
        {
            "index": a,
            "symbol": str((atoms[a].get("element") or atoms[a].get("symbol") or "?")),
            "label": f"{(atoms[a].get('element') or atoms[a].get('symbol') or '?')}{a + 1}",
            "lonePairElectrons": round(float(avg_lp_electrons.get(a, 0.0)), 3),
            "radicalElectrons": round(float(avg_radical_electrons.get(a, 0.0)), 3),
            "formalCharge": round(float(avg_formal_charge.get(a, 0.0)), 3),
        }
        for a in chosen_atoms
    ]

    layout_atoms, skeleton_bonds = _project_molecule_2d(atoms, chosen_atoms, bonded_orig)
    # Attach average formal charge to layout atoms so the hybrid diagram can show them too.
    for la in layout_atoms:
        idx = la["index"]
        la["formalCharge"] = round(float(avg_formal_charge.get(idx, 0.0)), 2)

    resonance_energy_au = stats["resonanceEnergyAu"]
    resonance_energy_kcal = resonance_energy_au * AU_TO_KCAL

    return {
        "mode": stats["mode"],
        "isPiSubsystem": is_pi_subsystem,
        "isOpenShell": is_open_shell,
        "layoutAtoms": layout_atoms,
        "skeletonBonds": skeleton_bonds,
        "weightScheme": scheme,
        "subsystemLabel": sub_label,
        "atomIndices": chosen_atoms,
        "atomLabels": [f"{(atoms[a].get('element') or atoms[a].get('symbol') or '?')}{a + 1}" for a in chosen_atoms],
        "electronCount": n_e,
        "pairCount": total_pairs,
        "totalEnumerated": stats["totalEnumerated"],
        "rumerExcluded": stats["rumerExcluded"],
        "activeCount": stats["activeCount"],
        "overlapRank": stats["overlapRank"],
        "reproducibility": round(stats["reproducibility"], 6),
        "reproducibilityPercent": round(stats["reproducibility"] * 100.0, 2),
        "resonanceEnergyAu": round(resonance_energy_au, 6),
        "resonanceEnergyKcal": round(resonance_energy_kcal, 2),
        "structures": structure_rows,
        "bondOrders": bond_order_rows,
        "atoms": atom_summary,
        "analysisMethod": (
            "EzReson WFRT (Yang Wang, PCCP 2021 / Commun. Comput. Chem. 2026) "
            "on JANPA NAOs & Pipek–Mezey LMOs"
        ),
    }
