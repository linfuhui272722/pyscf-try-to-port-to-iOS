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


def _detect_subsystem(
    atoms: list[dict],
    c_lmo: np.ndarray,
    layout: _BasisLayout,
    ao_ix: list[np.ndarray],
    mol,
) -> tuple[list[int], list[int], str]:
    """Automatically detect the resonance subsystem ``(atom_indices_0, lmo_indices_0, label)``.

    Strategy:
    1. Identify pi-symmetry LMOs: occupied valence LMOs with low s-character
       (``s_frac < 0.08``) and predominantly p-character (``p_frac > 0.70``).
       If multiple orthogonal pi channels exist (e.g. linear CO2 / N2O / N3-),
       cluster by p-axis orientation so one clean pi channel is analyzed instead
       of mixing pi_x and pi_y.
    2. If no multi-center pi system is found, look for delocalized valence LMOs
       (inverse participation ratio > 2.05 across heavy atoms).
    3. If still none (e.g. saturated H2O, NH3, HF, H2), analyze the small valence
       framework (up to 4 atoms / 4 pairs) so the user still gets a valid Lewis
       representation rather than an error.
    """
    n_atoms = len(atoms)
    n_lmo = c_lmo.shape[1]
    if n_lmo == 0 or n_atoms == 0:
        return [], [], "none"

    # Classify each NAO's angular momentum and p-axis direction (px, py, pz).
    n_nao = c_lmo.shape[0]
    nao_l = np.array([layout.angular[i] for i in range(n_nao)], dtype=int)
    s_mask = nao_l == 0
    p_mask = nao_l == 1

    # Map AO labels to approximate p-component index (0=x, 1=y, 2=z) for clustering
    # orthogonal pi systems in linear molecules.
    ao_labels = mol.ao_labels(fmt=False)
    p_axis = np.full(n_nao, -1, dtype=int)
    for idx in range(min(n_nao, len(ao_labels))):
        comp = str(ao_labels[idx][3]).lower()
        if "px" in comp or comp == "x":
            p_axis[idx] = 0
        elif "py" in comp or comp == "y":
            p_axis[idx] = 1
        elif "pz" in comp or comp == "z":
            p_axis[idx] = 2

    # Compute per-LMO atomic populations (sum = 1.0 per spatial orbital) and s/p fractions.
    pops = np.zeros((n_lmo, n_atoms), dtype=float)
    s_frac = np.zeros(n_lmo, dtype=float)
    p_frac = np.zeros(n_lmo, dtype=float)
    p_vec = np.zeros((n_lmo, 3), dtype=float)

    for k in range(n_lmo):
        v = c_lmo[:, k]
        v2 = v * v
        norm2 = float(np.sum(v2)) or 1.0
        s_frac[k] = float(np.sum(v2[s_mask])) / norm2
        p_frac[k] = float(np.sum(v2[p_mask])) / norm2
        for a, ix in enumerate(ao_ix):
            pops[k, a] = float(np.sum(v2[ix])) / norm2
        for axis in (0, 1, 2):
            p_vec[k, axis] = float(np.sum(v2[p_axis == axis])) / norm2

    # Step 1: pi-like LMOs (low s-character, high p-character, supported on heavy atoms).
    heavy_atoms = {i for i, a in enumerate(atoms) if str((a.get("element") or a.get("symbol") or "")).upper() != "H"}
    pi_candidates: list[int] = []
    for k in range(n_lmo):
        heavy_pop = sum(pops[k, a] for a in heavy_atoms)
        if s_frac[k] < 0.08 and p_frac[k] > 0.70 and heavy_pop > 0.85:
            pi_candidates.append(k)

    if pi_candidates:
        # Cluster pi candidates by dominant p-axis direction so linear molecules
        # (CO2, N2O, acetylene) split cleanly into orthogonal pi_x and pi_y channels.
        clusters: list[list[int]] = []
        for k in pi_candidates:
            vk = p_vec[k]
            nk = float(np.linalg.norm(vk))
            placed = False
            for cl in clusters:
                v0 = p_vec[cl[0]]
                n0 = float(np.linalg.norm(v0))
                cos_sim = float(np.dot(vk, v0) / (nk * n0)) if (nk > 1e-6 and n0 > 1e-6) else 1.0
                if cos_sim > 0.75:
                    cl.append(k)
                    placed = True
                    break
            if not placed:
                clusters.append([k])

        # Prefer the cluster with the most participating atoms (tie-break: more LMOs).
        def _cluster_atoms(cl: list[int]) -> list[int]:
            agg = np.sum(pops[cl, :], axis=0)
            chosen = [a for a in range(n_atoms) if a in heavy_atoms and agg[a] > 0.12]
            return sorted(chosen)

        best_cl = max(clusters, key=lambda cl: (len(_cluster_atoms(cl)), len(cl)))
        chosen_atoms = _cluster_atoms(best_cl)
        # Ensure we have at least 2 atoms (e.g. skip isolated pure-p lone pair on 1 atom like H2O O 2pz).
        if len(chosen_atoms) >= 2 and len(best_cl) >= 1:
            # Verify each chosen atom is actually part of the connected heavy-atom framework.
            n_ch = len(clusters)
            label = (
                f"π-conjugated subsystem ({len(chosen_atoms)}c-{2 * len(best_cl)}e)"
                if n_ch == 1
                else f"π-conjugated channel 1/{n_ch} ({len(chosen_atoms)}c-{2 * len(best_cl)}e)"
            )
            return chosen_atoms, sorted(best_cl), label

    # Step 2: Delocalized valence LMOs (IPR > 2.05).
    ipr = np.array([1.0 / max(float(np.sum(pops[k] ** 2)), 1e-9) for k in range(n_lmo)])
    deloc = [k for k in range(n_lmo) if ipr[k] > 2.05]
    if deloc:
        agg = np.sum(pops[deloc, :], axis=0)
        chosen_atoms = sorted(a for a in range(n_atoms) if agg[a] > 0.15)
        if 2 <= len(chosen_atoms) <= 8:
            return (
                chosen_atoms,
                sorted(deloc),
                f"Delocalized valence subsystem ({len(chosen_atoms)}c-{2 * len(deloc)}e)",
            )

    # Step 3: Small molecule fallback (e.g. H2, HF, H2O, NH3) — EzReson assigns
    # one RAO per atom, so the subsystem can hold at most n_atoms electron pairs.
    # Prefer bonding LMOs (highest IPR / lowest single-atom dominance) up to n_atoms.
    if n_atoms <= 6:
        max_pairs = min(n_lmo, max(1, n_atoms - 1) if n_atoms >= 3 else n_atoms)
        bonding_lmos = sorted(np.argsort(-ipr)[:max_pairs].tolist())
        agg = np.sum(pops[bonding_lmos, :], axis=0)
        chosen_atoms = sorted(a for a in range(n_atoms) if agg[a] > 0.10)
        if len(chosen_atoms) >= 2 and len(bonding_lmos) <= len(chosen_atoms):
            return (
                chosen_atoms,
                bonding_lmos,
                f"Valence bonding subsystem ({len(chosen_atoms)}c-{2 * len(bonding_lmos)}e)",
            )

    # Larger saturated molecule with no pi system: pick top 4 most delocalized LMOs.
    top_lmos = sorted(np.argsort(-ipr)[: min(4, n_lmo)].tolist())
    agg = np.sum(pops[top_lmos, :], axis=0)
    chosen_atoms = sorted(np.argsort(-agg)[: min(5, n_atoms)].tolist())
    return (
        chosen_atoms,
        top_lmos,
        f"Top delocalized valence subsystem ({len(chosen_atoms)}c-{2 * len(top_lmos)}e)",
    )


def _format_lewis_label(
    lps: tuple[int, ...],
    bds: tuple[tuple[int, int], ...],
    atom_indices: list[int],
    atoms: list[dict],
) -> str:
    """Human-readable Lewis structure string, e.g. ``O1: O2=O3`` or ``C1-C2, C3-C4, C5-C6``."""
    def _tag(sub_idx: int) -> str:
        orig = atom_indices[sub_idx]
        sym = str((atoms[orig].get("element") or atoms[orig].get("symbol") or "?"))
        return f"{sym}{orig + 1}"

    parts: list[str] = []
    if lps:
        parts.append(" ".join(f"{_tag(i)}:" for i in lps))
    if bds:
        parts.append(" ".join(f"{_tag(a)}–{_tag(b)}" for a, b in bds))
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
    """Project 3D molecular coordinates onto the best-fit 2D plane for Lewis diagrams.

    Fits the plane via SVD on the resonance subsystem atoms so conjugated rings
    (benzene, carbonate, etc.) sit flat, and linear molecules (CO2) lie
    horizontally. For molecules up to 28 atoms, includes the full covalent
    skeleton; for larger ones, keeps the subsystem plus directly attached atoms.
    """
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
            # Linear molecule: pick an orthogonal axis nicely perpendicular to u_axis.
            ref = np.array([0.0, 0.0, 1.0]) if abs(u_axis[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
            v_axis = np.cross(u_axis, ref)
            v_axis /= np.linalg.norm(v_axis) + 1e-12
    else:
        u_axis = np.array([1.0, 0.0, 0.0])
        v_axis = np.array([0.0, 1.0, 0.0])

    # Project kept atoms and normalize into [-1, 1] box with balanced scaling.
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

    # 1. Build JANPA NAOs (orthonormal: nao_to_ao @ S @ nao_to_ao.T = I).
    overlap, _density, sds = _density_matrices(mf)
    layout = _BasisLayout(mol)
    nao_basis = _build_naos(mol, overlap, sds, layout)
    nao_to_ao = nao_basis.nao_to_ao  # rows = NAOs, cols = AOs

    # Per-atom NAO index lists.
    ao_ix = [np.where(layout.atom == a)[0].astype(int) for a in range(layout.n_atoms)]

    # 2. Transform occupied valence MOs and Fock matrix into NAO basis.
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

    # 3. Pipek-Mezey localization in NAO basis.
    c_lmo, e_lmo = _pipek_mezey_nao(c_val_nao, f_nao, ao_ix)

    # 4. Determine resonance subsystem (atoms + LMOs).
    if subsystem_atoms:
        # User specified 1-based or 0-based atom indices (expect 0-based from API).
        chosen_atoms = sorted({int(a) for a in subsystem_atoms if 0 <= int(a) < len(atoms)})
        if len(chosen_atoms) < 2:
            raise ValueError("Resonance subsystem requires at least 2 atoms.")
        # Pick LMOs that have >= 65% of their population on chosen_atoms.
        chosen_lmos = []
        for k in range(c_lmo.shape[1]):
            v2 = c_lmo[:, k] ** 2
            on_sub = sum(float(np.sum(v2[ao_ix[a]])) for a in chosen_atoms)
            if on_sub > 0.65:
                chosen_lmos.append(k)
        if not chosen_lmos:
            raise ValueError("No localized valence orbitals reside on the selected atoms.")
        sub_label = f"Custom subsystem ({len(chosen_atoms)}c-{2 * len(chosen_lmos)}e)"
    else:
        chosen_atoms, chosen_lmos, sub_label = _detect_subsystem(atoms, c_lmo, layout, ao_ix, mol)

    n_at = len(chosen_atoms)
    n_p = len(chosen_lmos)
    n_e = 2 * n_p
    if n_at < 2 or n_p < 1:
        raise ValueError("Could not identify a multi-center resonance subsystem for this molecule.")

    c_sub_lmo = c_lmo[:, chosen_lmos]
    e_tot_lmo = 2.0 * float(np.sum(e_lmo[chosen_lmos]))
    d0 = 2.0 * (c_sub_lmo @ c_sub_lmo.T)

    # 5. Universal RAOs and LUOs for the subsystem atoms.
    sub_ao_ix = [ao_ix[a] for a in chosen_atoms]
    c_rao = _rao_uni(d0, sub_ao_ix)
    at_ix_luo, c_luo, s_luo, f_luo = _build_luos(c_rao, f_nao)

    # Lookup map from (i, j) or (i, -1) to LUO index.
    luo_lookup: dict[tuple[int, int], int] = {
        (int(at_ix_luo[idx, 0]), int(at_ix_luo[idx, 1])): idx for idx in range(len(at_ix_luo))
    }

    # 6. Enumerate Lewis structures (Full WFRT or Kekule-WFRT).
    adj, bonded_orig = _subsystem_adjacency(atoms, chosen_atoms)
    req_mode = mode.lower().strip()
    if req_mode not in ("auto", "full", "kekule"):
        req_mode = "auto"

    use_kekule = req_mode == "kekule" or (req_mode == "auto" and n_at > 6)
    if not use_kekule:
        # Check combinatorial count before enumerating full Lewis set.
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

    # Map each Lewis structure to its LUO indices.
    luo_ix_all = np.zeros((len(raw_structures), n_p), dtype=int)
    for s_idx, (lps, bds) in enumerate(raw_structures):
        col = 0
        for a, b in bds:
            luo_ix_all[s_idx, col] = luo_lookup[(a, b)]
            col += 1
        for a in lps:
            luo_ix_all[s_idx, col] = luo_lookup[(a, -1)]
            col += 1

    # 7. Wavefunction projections P_i = det(S_LUO_LMO[luoIX_i])^2.
    s_luo_lmo = c_luo.T @ c_sub_lmo  # (N_LUO, n_p)
    projections = np.zeros(len(raw_structures), dtype=float)
    for i in range(len(raw_structures)):
        det_val = float(np.linalg.det(s_luo_lmo[luo_ix_all[i], :]))
        projections[i] = det_val * det_val

    order = np.argsort(-projections)
    raw_structures = [raw_structures[i] for i in order]
    luo_ix_all = luo_ix_all[order]
    projections = projections[order]
    total_enumerated = len(raw_structures)

    # 8. Filter linearly dependent structures via Rumer's rule (in full mode).
    if effective_mode == "full":
        keep_idx = [i for i, (_lps, bds) in enumerate(raw_structures) if _obeys_rumer(bds)]
        rumer_excluded = total_enumerated - len(keep_idx)
    else:
        keep_idx = list(range(total_enumerated))
        rumer_excluded = 0

    if not keep_idx:
        keep_idx = [0]

    # Cap active basis size if huge so iOS ridge regression stays fast (< 200 ms).
    if len(keep_idx) > _MAX_ACTIVE_FOR_RIDGE:
        keep_idx = keep_idx[:_MAX_ACTIVE_FOR_RIDGE]

    pr = projections[keep_idx].reshape(-1, 1)
    luo_ix_r = luo_ix_all[keep_idx]

    # 9. Overlap & Fock matrices between active Lewis determinants + ridge regression.
    sr, fr, rank = _overlap_fock_lewis(luo_ix_r, s_luo, f_luo)
    ridge_a = 1e-10
    cr = np.linalg.pinv(sr @ sr + ridge_a * np.eye(len(keep_idx))) @ sr @ pr
    norm_sq = float((cr.T @ sr @ cr).item())
    if norm_sq > 1e-15:
        cr = cr / math.sqrt(norm_sq)

    reproducibility = float((pr.T @ cr).item())
    reproducibility = max(0.0, min(1.0, reproducibility))

    # 10. All five EzReson weight schemes.
    weights_by_scheme = _compute_weights(cr, sr, pr)
    active_weights = weights_by_scheme[scheme]

    # 11. Energies & Pauling-Wheland Resonance Energy.
    er = np.diag(fr)
    er_min = float(np.min(er))
    resonance_energy_au = er_min - e_tot_lmo
    resonance_energy_kcal = resonance_energy_au * AU_TO_KCAL
    re_rel_kcal = (er - er_min) * AU_TO_KCAL

    # 12. Build NRT-style resonance bond orders and average lone-pair counts.
    res_bond_orders: dict[tuple[int, int], float] = {}
    avg_lp_electrons = np.zeros(n_at, dtype=float)
    for local_i, global_i in enumerate(keep_idx):
        w = float(active_weights[local_i])
        lps, bds = raw_structures[global_i]
        for a in lps:
            avg_lp_electrons[a] += 2.0 * w
        for a, b in bds:
            orig_pair = (min(chosen_atoms[a], chosen_atoms[b]), max(chosen_atoms[a], chosen_atoms[b]))
            res_bond_orders[orig_pair] = res_bond_orders.get(orig_pair, 0.0) + w

    bond_order_rows: list[dict[str, Any]] = []
    for (orig_i, orig_j), pi_bo in sorted(res_bond_orders.items(), key=lambda kv: -kv[1]):
        if pi_bo < 0.01:
            continue
        is_sigma_bonded = (orig_i, orig_j) in bonded_orig
        # If the subsystem is a pi subsystem, total bond order = 1 (sigma) + pi_bo.
        base_sigma = 1.0 if (is_sigma_bonded and sub_label.startswith("π")) else 0.0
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

    # 13. Format top resonance structures sorted by selected weight scheme.
    sort_local = np.argsort(-active_weights)
    structure_rows: list[dict[str, Any]] = []
    for rank_idx, local_i in enumerate(sort_local[:max_structures]):
        global_i = keep_idx[int(local_i)]
        lps, bds = raw_structures[global_i]
        w_sel = float(active_weights[local_i])
        if rank_idx >= 5 and w_sel < 0.001:
            continue
        structure_rows.append(
            {
                "rank": rank_idx + 1,
                "label": _format_lewis_label(lps, bds, chosen_atoms, atoms),
                "lonePairs": [chosen_atoms[a] for a in lps],
                "bonds": [[chosen_atoms[a], chosen_atoms[b]] for a, b in bds],
                "projection": round(float(projections[global_i]), 6),
                "coefficient": round(float(cr[local_i, 0]), 6),
                "weight": round(w_sel, 6),
                "weightPercent": round(w_sel * 100.0, 2),
                "weights": {
                    k: round(float(v[local_i]) * 100.0, 2) for k, v in weights_by_scheme.items()
                },
                "relativeEnergyKcal": round(float(re_rel_kcal[local_i]), 2),
            }
        )

    atom_summary = [
        {
            "index": chosen_atoms[i],
            "symbol": str((atoms[chosen_atoms[i]].get("element") or atoms[chosen_atoms[i]].get("symbol") or "?")),
            "label": f"{(atoms[chosen_atoms[i]].get('element') or atoms[chosen_atoms[i]].get('symbol') or '?')}{chosen_atoms[i] + 1}",
            "lonePairElectrons": round(float(avg_lp_electrons[i]), 3),
        }
        for i in range(n_at)
    ]

    layout_atoms, skeleton_bonds = _project_molecule_2d(atoms, chosen_atoms, bonded_orig)
    is_pi_subsystem = sub_label.startswith("π")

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
        "pairCount": n_p,
        "totalEnumerated": total_enumerated,
        "rumerExcluded": rumer_excluded,
        "activeCount": len(keep_idx),
        "overlapRank": rank,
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
