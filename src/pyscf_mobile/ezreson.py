"""EzReson WFRT (Wave Function-based Resonance Theory) analysis for PySCF Mobile.

Implements Yang Wang's Wave Function-based Resonance Theory (EzReson v3.0, GPLv3)
directly on top of PySCF's converged mean-field wavefunction and JANPA's Natural
Atomic Orbitals (NAOs), serving as an open-source, wavefunction-grounded
alternative to Natural Resonance Theory (NRT).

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

# Maximum number of Lewis structures before automatically applying a projection
# cutoff (or switching to Kekule mode for large pi systems) so mobile runs stay
# responsive.
_MAX_FULL_LEWIS = 250
_MAX_ACTIVE_FOR_RIDGE = 200


def _pipek_mezey_nao(
    c_occ_nao: np.ndarray,
    f_nao: np.ndarray,
    ao_ix: list[np.ndarray],
    max_iter: int = 3000,
    tol: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray]:
    """Pipek-Mezey localization in an orthonormal NAO basis (EzReson transform.py).

    Returns ``(c_lmo, e_lmo)`` where ``c_lmo`` has shape ``(n_nao, n_occ)`` and
    ``e_lmo`` is the diagonal of ``c_lmo.T @ f_nao @ c_lmo``.
    """
    n_occ = c_occ_nao.shape[1]
    c_lmo = np.array(c_occ_nao, dtype=float, copy=True)
    if n_occ <= 1:
        f_lmo = c_lmo.T @ f_nao @ c_lmo
        return c_lmo, np.diag(f_lmo)

    n_atoms = len(ao_ix)
    # Precompute per-atom overlap-in-LMO-basis matrices: Q[a, s, t] = c_s[a]^T c_t[a]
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

                # Update Q matrices for rows/cols s and t across all atoms.
                qs = q_mats[:, :, s].copy()
                qt = q_mats[:, :, t].copy()
                q_mats[:, :, s] = cg * qs + sg * qt
                q_mats[:, :, t] = -sg * qs + cg * qt
                q_mats[:, s, :] = q_mats[:, :, s]
                q_mats[:, t, :] = q_mats[:, :, t]
                # Recompute 2x2 diagonal block accurately.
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
    """Universal Resonance Atomic Orbitals (EzReson resonance.py::rao_uni).

    Constructs one orthonormal RAO per atom in ``ao_ix`` by taking the
    principal eigenvector of each atomic block of ``d0``, phase-aligned along
    the maximum-bond-order spanning tree.
    """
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
    # Choose which 2*n_pairs nodes participate, then pair the first remaining node
    # with every partner to avoid duplicate matchings.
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
    """Enumerate all closed-shell Lewis structures ``(lps, bds)`` (0-based subsystem indices)."""
    if max_lp is None:
        max_lp = n_pairs
    max_lp = min(max_lp, n_pairs, n_at)
    # Need at least enough remaining atoms for bonds: n_at - n_lp >= 2 * (n_pairs - n_lp)
    # => n_lp >= 2 * n_pairs - n_at.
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
    results: list[tuple[tuple[int, ...], tuple[tuple[int, int], ...]]] = []
    used = [False] * n_at

    if 2 * n_pairs == n_at:
        # Classic Kekule: perfect matchings (0 lone pairs, n_pairs bonds).
        def _bt(acc: list[tuple[int, int]]) -> None:
            if len(results) >= max_structures:
                return
            if len(acc) == n_pairs:
                results.append(((), tuple(sorted(acc))))
                return
            # Pick first unmatched node with minimum available degree (MRV heuristic).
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

    # General conjugated graph where n_pairs != n_at / 2 (e.g. odd-atom anion/cation
    # or heteroatom lone-pair system): allow minimal lone pairs + bonded pairs.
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
                # Try matching u with a neighbor v > u.
                used_local[u] = True
                for v in adj[u]:
                    if v in used_local and not used_local[v] and v > u:
                        used_local[v] = True
                        acc.append((u, v))
                        _bt_sub(start_idx + 1, acc)
                        acc.pop()
                        used_local[v] = False
                used_local[u] = False
                # If there are excess unused nodes, u can also remain empty (cation center).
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
) -> tuple[np.ndarray, np.ndarray, int]:
    """Overlap and Fock matrices between closed-shell Lewis determinants (EzReson wfrt.py)."""
    n_ls, n_p = luo_ix.shape
    s_mat = np.eye(n_ls, dtype=float)
    f_mat = np.zeros((n_ls, n_ls), dtype=float)

    for i in range(n_ls):
        ix_i = luo_ix[i]
        f_mat[i, i] = float(np.sum(f_luo[ix_i, ix_i]))
        for j in range(i + 1, n_ls):
            ix_j = luo_ix[j]
            a_mat = s_luo[np.ix_(ix_i, ix_j)]
            det_a = float(np.linalg.det(a_mat))
            s_ij = det_a * det_a
            s_mat[i, j] = s_ij
            s_mat[j, i] = s_ij

            f_sub = f_luo[np.ix_(ix_i, ix_j)]
            f_ij = 0.0
            for r in range(n_p):
                b_mat = a_mat.copy()
                b_mat[r, :] = f_sub[r, :]
                f_ij += det_a * float(np.linalg.det(b_mat))
            f_mat[i, j] = f_ij
            f_mat[j, i] = f_ij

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

    # 1. Mulliken
    w_mull = c * (s_mat @ c)

    # 2. Ros-Schuit
    c2 = c * c
    c2_sum = float(np.sum(c2))
    w_rs = c2 / c2_sum if c2_sum > 0 else np.full(n, 1.0 / n)

    # 3. Bickelhaupt
    w_bick = np.zeros(n, dtype=float)
    for i in range(n):
        if c[i] == 0.0:
            continue
        for j in range(n):
            if c[j] == 0.0:
                continue
            w_bick[i] += (2.0 * c2[i] / (c2[i] + c2[j])) * c[i] * c[j] * s_mat[i, j]

    # 4. Lowdin
    evals, evecs = np.linalg.eigh(0.5 * (s_mat + s_mat.T))
    evals_clamped = np.maximum(evals, 1e-12)
    q_lowd = evecs @ np.diag(1.0 / np.sqrt(evals_clamped)) @ evecs.T
    c_lowd = np.linalg.pinv(q_lowd) @ c
    w_lowd = c_lowd * c_lowd
    if float(np.sum(w_lowd)) > 0:
        w_lowd = w_lowd / float(np.sum(w_lowd))

    # 5. P2WSO (EzReson recommended default)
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
) -> list[np.ndarray]:
    """Rotationally-invariant split of a linear molecule's pi space into (pi_1, pi_2).

    Diagonalizes C_pi^T P_{e1} C_pi where P_{e1} projects onto p-orbitals along an
    axis e1 perpendicular to the molecular axis. Because pi_1 and pi_2 are strictly
    orthogonal, eigenvalues are ~1 for pi_1 and ~0 for pi_2 regardless of 3D
    molecular orientation or Pipek-Mezey mixing.
    """
    n_nao, n_pi = c_pi.shape
    if n_pi < 2 or coords.shape[0] < 2:
        return [c_pi]

    centered = coords - np.mean(coords, axis=0)
    _, svals, vt = np.linalg.svd(centered, full_matrices=True)
    # Must be collinear (2 atoms, or 2nd singular value near zero).
    if coords.shape[0] >= 3 and (svals.size > 1 and svals[1] > 5e-2):
        return [c_pi]

    e1, e2 = _orthonormal_perp_pair(vt[0])
    p1 = _p_direction_projector(n_nao, p_shells, e1)
    p2 = _p_direction_projector(n_nao, p_shells, e2)
    p_perp = p1 + p2

    # First filter out any pure p_sigma orbital that slipped into c_pi.
    m_perp = c_pi.T @ p_perp @ c_pi
    m_perp = 0.5 * (m_perp + m_perp.T)
    ev_perp, u_perp = np.linalg.eigh(m_perp)
    keep_pi = ev_perp > 0.70
    if not np.any(keep_pi):
        return [c_pi]
    c_pure_pi = c_pi @ u_perp[:, keep_pi]
    if c_pure_pi.shape[1] < 2:
        return [c_pure_pi]

    m1 = c_pure_pi.T @ p1 @ c_pure_pi
    m1 = 0.5 * (m1 + m1.T)
    ev1, u1 = np.linalg.eigh(m1)
    mask1 = ev1 > 0.65
    mask2 = ev1 < 0.35
    if np.any(mask1) and np.any(mask2) and int(np.sum(mask1) + np.sum(mask2)) == c_pure_pi.shape[1]:
        ch1 = c_pure_pi @ u1[:, mask1]
        ch2 = c_pure_pi @ u1[:, mask2]
        return [ch1, ch2]
    return [c_pure_pi]


def _detect_subsystems(
    atoms: list[dict],
    c_lmo: np.ndarray,
    layout: _BasisLayout,
    ao_ix: list[np.ndarray],
    mol,
) -> tuple[list[int], list[np.ndarray], str, bool]:
    """Automatically detect the resonance subsystem ``(atom_indices_0, channel_matrices, label, is_pi)``.

    Rotationally invariant for both planar pi-conjugated molecules (benzene, ozone,
    carbonate, formamide) and linear molecules with two orthogonal pi planes
    (CO2, CO, N2, N2O, C2H2, HCN, CH3CN), returning BOTH orthogonal pi channel
    matrices so WFRT can compute their exact direct product (pi_1 x pi_2).
    """
    n_atoms = len(atoms)
    n_lmo = c_lmo.shape[1]
    if n_lmo == 0 or n_atoms == 0:
        return [], [], "none", False

    n_nao = c_lmo.shape[0]
    nao_l = np.array([layout.angular[i] for i in range(n_nao)], dtype=int)
    s_mask = nao_l == 0
    p_mask = nao_l == 1
    p_shells = _p_shells(mol, layout)

    pops = np.zeros((n_lmo, n_atoms), dtype=float)
    s_frac = np.zeros(n_lmo, dtype=float)
    p_frac = np.zeros(n_lmo, dtype=float)

    for k in range(n_lmo):
        v = c_lmo[:, k]
        v2 = v * v
        norm2 = float(np.sum(v2)) or 1.0
        s_frac[k] = float(np.sum(v2[s_mask])) / norm2
        p_frac[k] = float(np.sum(v2[p_mask])) / norm2
        for a, ix in enumerate(ao_ix):
            pops[k, a] = float(np.sum(v2[ix])) / norm2

    heavy_list = sorted(
        i for i, a in enumerate(atoms) if str((a.get("element") or a.get("symbol") or "")).upper() != "H"
    )
    heavy_atoms = set(heavy_list)
    coords_all = np.array([atoms[i]["xyz"] for i in range(n_atoms)], dtype=float)

    pi_candidates: list[int] = []
    for k in range(n_lmo):
        heavy_pop = sum(pops[k, a] for a in heavy_atoms)
        if s_frac[k] < 0.08 and p_frac[k] > 0.70 and heavy_pop > 0.85:
            pi_candidates.append(k)

    # 1a. Linear heavy-atom skeleton (CO2, CO, N2, C2H2, HCN, N2O):
    #     Use exact rotationally-invariant perpendicular p-projectors (pi_1, pi_2).
    if pi_candidates and len(heavy_list) >= 2:
        h_coords = coords_all[heavy_list]
        h_centered = h_coords - np.mean(h_coords, axis=0)
        _, h_svals, h_vt = np.linalg.svd(h_centered, full_matrices=True)
        is_linear_heavy = len(heavy_list) == 2 or (h_svals.size > 1 and h_svals[1] < 5e-2)
        is_planar_heavy = (not is_linear_heavy) and len(heavy_list) >= 3 and (h_svals.size > 2 and h_svals[2] < 5e-2)

        if is_linear_heavy:
            c_pi_all = c_lmo[:, pi_candidates]
            channels = _split_linear_pi_channels(c_pi_all, h_coords, p_shells)
            agg = np.sum(np.hstack(channels) ** 2, axis=1)
            atom_pops = [float(np.sum(agg[ao_ix[a]])) for a in range(n_atoms)]
            chosen_atoms = sorted(a for a in heavy_list if atom_pops[a] > 0.12)
            if len(chosen_atoms) >= 2 and all(1 <= ch.shape[1] <= len(chosen_atoms) for ch in channels):
                total_e = 2 * sum(ch.shape[1] for ch in channels)
                if len(channels) == 2:
                    label = f"πx ⊗ πy subsystem ({len(chosen_atoms)}c-{total_e}e)"
                else:
                    label = f"π-conjugated subsystem ({len(chosen_atoms)}c-{total_e}e)"
                return chosen_atoms, channels, label, True

        elif is_planar_heavy:
            # Pure planar molecule (any 3D orientation): project onto plane normal h_vt[2].
            p_norm = _p_direction_projector(n_nao, p_shells, h_vt[2])
            planar_pi = [
                k for k in pi_candidates
                if float(c_lmo[:, k] @ p_norm @ c_lmo[:, k]) > 0.72
            ]
            if planar_pi:
                agg = np.sum(pops[planar_pi, :], axis=0)
                chosen_atoms = sorted(a for a in heavy_list if agg[a] > 0.12)
                if len(chosen_atoms) >= 2 and 1 <= len(planar_pi) <= len(chosen_atoms):
                    label = f"π-conjugated subsystem ({len(chosen_atoms)}c-{2 * len(planar_pi)}e)"
                    return chosen_atoms, [c_lmo[:, planar_pi]], label, True

    # 1b. Non-planar 3D molecule containing a local planar or linear pi fragment (e.g. CH3CN, toluene).
    if pi_candidates:
        # Group pi_candidates by shared heavy-atom connectivity rather than Cartesian axis.
        adj_pi: dict[int, set[int]] = {k: set() for k in pi_candidates}
        atom_support = {
            k: {a for a in heavy_list if pops[k, a] > 0.12} for k in pi_candidates
        }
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
            channels = _split_linear_pi_channels(c_sub, sub_coords, p_shells)
            if all(1 <= ch.shape[1] <= len(chosen_atoms) for ch in channels):
                total_e = 2 * sum(ch.shape[1] for ch in channels)
                if len(channels) == 2:
                    label = f"πx ⊗ πy subsystem ({len(chosen_atoms)}c-{total_e}e)"
                else:
                    label = f"π-conjugated subsystem ({len(chosen_atoms)}c-{total_e}e)"
                return chosen_atoms, channels, label, True

    # Step 2: Delocalized valence LMOs (IPR > 2.05).
    ipr = np.array([1.0 / max(float(np.sum(pops[k] ** 2)), 1e-9) for k in range(n_lmo)])
    deloc = [k for k in range(n_lmo) if ipr[k] > 2.05]
    if deloc:
        agg = np.sum(pops[deloc, :], axis=0)
        chosen_atoms = sorted(a for a in range(n_atoms) if agg[a] > 0.15)
        if 2 <= len(chosen_atoms) <= 8 and len(deloc) <= len(chosen_atoms):
            return (
                chosen_atoms,
                [c_lmo[:, sorted(deloc)]],
                f"Delocalized valence subsystem ({len(chosen_atoms)}c-{2 * len(deloc)}e)",
                False,
            )

    # Step 3: Small molecule fallback (e.g. H2, HF, H2O, NH3).
    if n_atoms <= 6:
        max_pairs = min(n_lmo, max(1, n_atoms - 1) if n_atoms >= 3 else n_atoms)
        bonding_lmos = sorted(np.argsort(-ipr)[:max_pairs].tolist())
        agg = np.sum(pops[bonding_lmos, :], axis=0)
        chosen_atoms = sorted(a for a in range(n_atoms) if agg[a] > 0.10)
        if len(chosen_atoms) >= 2 and len(bonding_lmos) <= len(chosen_atoms):
            return (
                chosen_atoms,
                [c_lmo[:, bonding_lmos]],
                f"Valence bonding subsystem ({len(chosen_atoms)}c-{2 * len(bonding_lmos)}e)",
                False,
            )

    top_lmos = sorted(np.argsort(-ipr)[: min(4, n_lmo)].tolist())
    agg = np.sum(pops[top_lmos, :], axis=0)
    chosen_atoms = sorted(np.argsort(-agg)[: min(5, n_atoms)].tolist())
    return (
        chosen_atoms,
        [c_lmo[:, top_lmos]],
        f"Top delocalized valence subsystem ({len(chosen_atoms)}c-{2 * len(top_lmos)}e)",
        False,
    )

def _format_lewis_label(
    lp_counts: dict[int, int],
    bond_counts: dict[tuple[int, int], int],
    atoms: list[dict],
    bonded_orig: set[tuple[int, int]],
    is_pi: bool,
) -> str:
    """Human-readable Lewis structure label using chemical bond symbols (=, ≡, –) and lone pairs."""
    def _tag(orig_idx: int) -> str:
        sym = str((atoms[orig_idx].get("element") or atoms[orig_idx].get("symbol") or "?"))
        return f"{sym}{orig_idx + 1}"

    parts: list[str] = []
    for a in sorted(lp_counts):
        cnt = lp_counts[a]
        if cnt == 1:
            parts.append(f"{_tag(a)}:")
        elif cnt >= 2:
            parts.append(f"{_tag(a)}::")
    for (a, b) in sorted(bond_counts):
        cnt = bond_counts[(a, b)]
        is_sig = (a, b) in bonded_orig
        if is_pi and is_sig:
            sym = "≡" if cnt >= 2 else "="
        elif cnt >= 2:
            sym = "="
        else:
            sym = "–"
        parts.append(f"{_tag(a)}{sym}{_tag(b)}")
    return "  ".join(parts) if parts else "—"


def _subsystem_adjacency(
    atoms: list[dict],
    atom_indices: list[int],
) -> tuple[list[list[int]], set[tuple[int, int]]]:
    """Build covalent adjacency list (in subsystem indices) and original bonded pairs."""
    bonds = geometry.perceive_bonds(atoms)
    bonded_orig: set[tuple[int, int]] = set()
    for b in bonds:
        i, j = (int(b["i"]), int(b["j"])) if isinstance(b, dict) else (int(b[0]), int(b[1]))
        bonded_orig.add((min(i, j), max(i, j)))

    sub_map = {orig: sub for sub, orig in enumerate(atom_indices)}
    adj: list[list[int]] = [[] for _ in atom_indices]
    for i, j in bonded_orig:
        if i in sub_map and j in sub_map:
            si, sj = sub_map[i], sub_map[j]
            adj[si].append(sj)
            adj[sj].append(si)
    for row in adj:
        row.sort()
    return adj, bonded_orig


def _project_molecule_2d(
    atoms: list[dict],
    chosen_atoms: list[int],
    bonded_orig: set[tuple[int, int]],
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Project 3D molecular coordinates onto the best-fit 2D plane for Lewis diagrams."""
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
) -> dict[str, Any]:
    """Run EzReson WFRT on a single orthogonal orbital channel."""
    n_at = len(chosen_atoms)
    n_p = c_sub_lmo.shape[1]
    e_tot_lmo = 2.0 * float(np.trace(c_sub_lmo.T @ f_nao @ c_sub_lmo))
    d0 = 2.0 * (c_sub_lmo @ c_sub_lmo.T)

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
        projections[i] = det_val * det_val

    order = np.argsort(-projections)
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

    sr, fr, rank = _overlap_fock_lewis(luo_ix_r, s_luo, f_luo)
    ridge_a = 1e-10
    cr = np.linalg.pinv(sr @ sr + ridge_a * np.eye(len(keep_idx))) @ sr @ pr
    norm_sq = float((cr.T @ sr @ cr).item())
    if norm_sq > 1e-15:
        cr = cr / math.sqrt(norm_sq)

    reproducibility = max(0.0, min(1.0, float((pr.T @ cr).item())))
    weights_by_scheme = _compute_weights(cr, sr, pr)

    er = np.diag(fr)
    er_min = float(np.min(er))
    resonance_energy_au = er_min - e_tot_lmo
    re_rel_kcal = (er - er_min) * AU_TO_KCAL

    active_items: list[dict[str, Any]] = []
    for local_i, global_i in enumerate(keep_idx):
        lps, bds = raw_structures[global_i]
        orig_lps = tuple(sorted(chosen_atoms[a] for a in lps))
        orig_bds = tuple(sorted((min(chosen_atoms[a], chosen_atoms[b]), max(chosen_atoms[a], chosen_atoms[b])) for a, b in bds))
        active_items.append(
            {
                "lps": orig_lps,
                "bds": orig_bds,
                "projection": float(projections[global_i]),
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
    """Run EzReson WFRT resonance analysis on a converged closed-shell mean-field object."""
    mol = mf.mol
    if getattr(mol, "spin", 0) != 0:
        raise ValueError(
            "EzReson WFRT currently requires a closed-shell (RHF/RKS, spin = 0) wavefunction."
        )

    scheme = weight_scheme.lower().strip()
    if scheme not in WEIGHT_SCHEMES:
        scheme = "p2wso"

    overlap, _density, sds = _density_matrices(mf)
    layout = _BasisLayout(mol)
    nao_basis = _build_naos(mol, overlap, sds, layout)
    nao_to_ao = nao_basis.nao_to_ao
    ao_ix = [np.where(layout.atom == a)[0].astype(int) for a in range(layout.n_atoms)]

    mo_coeff = np.asarray(mf.mo_coeff, dtype=float)
    mo_occ = np.asarray(mf.mo_occ, dtype=float)
    if mo_coeff.ndim == 3:
        raise ValueError("EzReson WFRT requires a restricted closed-shell wavefunction.")

    occ_idx = np.where(mo_occ > 1.5)[0]
    n_core = core_orbitals.n_core_orbitals(mol)
    val_occ_idx = occ_idx[n_core:] if len(occ_idx) > n_core else occ_idx
    if len(val_occ_idx) == 0:
        raise ValueError("No occupied valence orbitals available for resonance analysis.")

    f_ao = np.asarray(mf.get_fock(), dtype=float)
    f_nao = nao_to_ao @ f_ao @ nao_to_ao.T
    f_nao = 0.5 * (f_nao + f_nao.T)

    c_val_ao = mo_coeff[:, val_occ_idx]
    c_val_nao = nao_to_ao @ overlap @ c_val_ao
    c_lmo, e_lmo = _pipek_mezey_nao(c_val_nao, f_nao, ao_ix)

    if subsystem_atoms:
        chosen_atoms = sorted({int(a) for a in subsystem_atoms if 0 <= int(a) < len(atoms)})
        if len(chosen_atoms) < 2:
            raise ValueError("Resonance subsystem requires at least 2 atoms.")
        chosen_lmos = []
        for k in range(c_lmo.shape[1]):
            v2 = c_lmo[:, k] ** 2
            on_sub = sum(float(np.sum(v2[ao_ix[a]])) for a in chosen_atoms)
            if on_sub > 0.65:
                chosen_lmos.append(k)
        if not chosen_lmos:
            raise ValueError("No localized valence orbitals reside on the selected atoms.")
        lmo_channels = [c_lmo[:, chosen_lmos]]
        sub_label = f"Custom subsystem ({len(chosen_atoms)}c-{2 * len(chosen_lmos)}e)"
        is_pi_subsystem = False
    else:
        chosen_atoms, lmo_channels, sub_label, is_pi_subsystem = _detect_subsystems(
            atoms, c_lmo, layout, ao_ix, mol
        )

    n_at = len(chosen_atoms)
    total_pairs = sum(ch.shape[1] for ch in lmo_channels)
    n_e = 2 * total_pairs
    if n_at < 2 or total_pairs < 1:
        raise ValueError("Could not identify a multi-center resonance subsystem for this molecule.")

    adj, bonded_orig = _subsystem_adjacency(atoms, chosen_atoms)
    req_mode = mode.lower().strip()
    if req_mode not in ("auto", "full", "kekule"):
        req_mode = "auto"

    channel_results = [
        _run_channel_wfrt(
            ch, f_nao, ao_ix, chosen_atoms, adj, req_mode, scheme, max_lone_pairs
        )
        for ch in lmo_channels
    ]

    if len(channel_results) == 1:
        ch0 = channel_results[0]
        effective_mode = ch0["mode"]
        total_enumerated = ch0["totalEnumerated"]
        rumer_excluded = ch0["rumerExcluded"]
        active_count = ch0["activeCount"]
        overlap_rank = ch0["overlapRank"]
        reproducibility = ch0["reproducibility"]
        resonance_energy_au = ch0["resonanceEnergyAu"]
        combined_items = []
        for it in ch0["items"]:
            lp_counts: dict[int, int] = {}
            for a in it["lps"]:
                lp_counts[a] = lp_counts.get(a, 0) + 1
            bd_counts: dict[tuple[int, int], int] = {}
            for pair in it["bds"]:
                bd_counts[pair] = bd_counts.get(pair, 0) + 1
            combined_items.append(
                {
                    "lp_counts": lp_counts,
                    "bd_counts": bd_counts,
                    "lps": list(it["lps"]),
                    "bds": [list(p) for p in it["bds"]],
                    "projection": it["projection"],
                    "coefficient": it["coefficient"],
                    "weights": it["weights"],
                    "re_rel_kcal": it["re_rel_kcal"],
                }
            )
    else:
        # Exact direct product of two orthogonal pi channels (pi_x x pi_y), merging
        # chemically identical Lewis structures (e.g. O=C=O from pi_x-L/pi_y-R + pi_x-R/pi_y-L).
        ch_x, ch_y = channel_results[0], channel_results[1]
        effective_mode = ch_x["mode"]
        total_enumerated = ch_x["totalEnumerated"] * ch_y["totalEnumerated"]
        rumer_excluded = ch_x["rumerExcluded"] + ch_y["rumerExcluded"]
        overlap_rank = ch_x["overlapRank"] * ch_y["overlapRank"]
        reproducibility = ch_x["reproducibility"] * ch_y["reproducibility"]
        resonance_energy_au = ch_x["resonanceEnergyAu"] + ch_y["resonanceEnergyAu"]

        merged: dict[tuple[tuple[tuple[int, int], ...], tuple[tuple[tuple[int, int], int], ...]], dict[str, Any]] = {}
        for ix in ch_x["items"]:
            for iy in ch_y["items"]:
                lp_counts = {}
                for a in ix["lps"]:
                    lp_counts[a] = lp_counts.get(a, 0) + 1
                for a in iy["lps"]:
                    lp_counts[a] = lp_counts.get(a, 0) + 1
                bd_counts = {}
                for pair in ix["bds"]:
                    bd_counts[pair] = bd_counts.get(pair, 0) + 1
                for pair in iy["bds"]:
                    bd_counts[pair] = bd_counts.get(pair, 0) + 1
                key = (tuple(sorted(lp_counts.items())), tuple(sorted(bd_counts.items())))
                w_prod = {k: ix["weights"][k] * iy["weights"][k] for k in WEIGHT_SCHEMES}
                p_prod = ix["projection"] * iy["projection"]
                c_prod = ix["coefficient"] * iy["coefficient"]
                e_prod = ix["re_rel_kcal"] + iy["re_rel_kcal"]
                if key not in merged:
                    merged[key] = {
                        "lp_counts": lp_counts,
                        "bd_counts": bd_counts,
                        "lps": sorted(list(ix["lps"]) + list(iy["lps"])),
                        "bds": [list(p) for p in sorted(list(ix["bds"]) + list(iy["bds"]))],
                        "projection": p_prod,
                        "coefficient": c_prod,
                        "weights": w_prod,
                        "re_rel_kcal": e_prod,
                        "_w_ref": w_prod[scheme],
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
        combined_items = list(merged.values())
        active_count = len(combined_items)

    # Resonance-weighted bond orders & average lone-pair electrons across all combined structures.
    res_bond_orders: dict[tuple[int, int], float] = {}
    avg_lp_electrons = {a: 0.0 for a in chosen_atoms}
    for it in combined_items:
        w = float(it["weights"][scheme])
        for a, cnt in it["lp_counts"].items():
            avg_lp_electrons[a] = avg_lp_electrons.get(a, 0.0) + 2.0 * cnt * w
        for pair, cnt in it["bd_counts"].items():
            res_bond_orders[pair] = res_bond_orders.get(pair, 0.0) + cnt * w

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
        structure_rows.append(
            {
                "rank": rank_idx + 1,
                "label": _format_lewis_label(
                    it["lp_counts"], it["bd_counts"], atoms, bonded_orig, is_pi_subsystem
                ),
                "lonePairs": it["lps"],
                "bonds": it["bds"],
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
        }
        for a in chosen_atoms
    ]

    layout_atoms, skeleton_bonds = _project_molecule_2d(atoms, chosen_atoms, bonded_orig)
    resonance_energy_kcal = resonance_energy_au * AU_TO_KCAL

    return {
        "mode": effective_mode,
        "isPiSubsystem": is_pi_subsystem,
        "layoutAtoms": layout_atoms,
        "skeletonBonds": skeleton_bonds,
        "weightScheme": scheme,
        "subsystemLabel": sub_label,
        "atomIndices": chosen_atoms,
        "atomLabels": [f"{(atoms[a].get('element') or atoms[a].get('symbol') or '?')}{a + 1}" for a in chosen_atoms],
        "electronCount": n_e,
        "pairCount": total_pairs,
        "totalEnumerated": total_enumerated,
        "rumerExcluded": rumer_excluded,
        "activeCount": active_count,
        "overlapRank": overlap_rank,
        "reproducibility": round(reproducibility, 6),
        "reproducibilityPercent": round(reproducibility * 100.0, 2),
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
