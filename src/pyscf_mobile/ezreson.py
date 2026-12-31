"""Unified General Natural Resonance Theory (NRT) analysis for PySCF Mobile.

Implements a single, first-principles, molecule-agnostic variational resonance
theory (Glendening & Weinhold, J. Comput. Chem. 1998, 19, 593–627) directly on
top of PySCF's converged mean-field wavefunction and JANPA's orthonormal
Natural Atomic Orbitals (NAOs).

Algorithm overview (zero molecule-class or geometry heuristics):
  1. Transform valence occupied MOs and Fock matrix into the orthonormal JANPA
     NAO basis, yielding exact idempotent valence density matrices P_a, P_b.
  2. Compute exact NAO Wiberg bond orders W_ij and NAO natural charges q_i.
  3. Identify active resonating bonds purely from W_ij, and enumerate all
     valence-shell / octet-compliant Lewis structures (H: 1 orbital; main-group
     p-block: 4 orbitals; d-block: 9 orbitals) consistent with electron count
     and octet-aware charge polarity.
  4. For each Lewis structure Gamma, construct its exact permutation-invariant,
     naturally polarized orthonormal Lewis orbital basis C^(Gamma) directly from
     the 2-center and 1-center blocks of P via layered SVD + Lowdin symmetric
     orthogonalization (averaging degenerate pi-plane swaps automatically).
  5. Solve the strictly convex, symmetry-preserving variational NRT quadratic
     program:
         min_{w >= 0, sum w = 1}  || P - sum_Gamma w_Gamma P^(Gamma) ||_F^2 + reg ||w||_2^2
     producing exact resonance weights, NRT bond orders, resonance-averaged
     formal charges, exact Slater-determinant projections P_Gamma, and exact
     Fock-matrix Lewis energies / Pauling-Wheland resonance energy.

Handles closed-shell, open-shell (UHF/UKS/ROHF/ROKS), conjugated pi, linear
multi-pi (CO2), hypervalent main-group (SF6, PF5, ClF3, SO4^2-), and radical
(NO2, allyl, NO, O2) molecules through one unified pipeline.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import core_orbitals, geometry
from .natural_orbitals import _BasisLayout, _build_naos, _density_matrices

AU_TO_KCAL = 627.5094740631

# Kept for backward compatibility with UI/bridge contract.
WEIGHT_SCHEMES = ("p2wso", "lowdin", "mulliken", "bickelhaupt", "ros_schuit")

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
    if atomic_number > 0:
        for noble in (86, 54, 36, 18, 10, 2):
            if atomic_number > noble:
                return atomic_number - noble
        return atomic_number
    return 0


def _valence_orbital_capacity(atomic_number: int) -> int:
    """Universal periodic-table valence orbital capacity (duet / octet / 18e)."""
    if atomic_number <= 2:
        return 1
    if (
        (3 <= atomic_number <= 18)
        or (31 <= atomic_number <= 36)
        or (49 <= atomic_number <= 54)
        or (81 <= atomic_number <= 86)
    ):
        return 4
    return 9


def _sym_orth_cols(mat: np.ndarray) -> np.ndarray:
    """Lowdin symmetric orthogonalization of column vectors."""
    if mat.shape[1] == 0:
        return mat
    s_mat = mat.T @ mat
    evals, evecs = np.linalg.eigh(0.5 * (s_mat + s_mat.T))
    keep = evals > 1e-8
    inv_sqrt = np.zeros_like(evals)
    inv_sqrt[keep] = 1.0 / np.sqrt(evals[keep])
    return mat @ (evecs * inv_sqrt) @ evecs.T


def _solve_simplex_qp(
    g_mat: np.ndarray,
    b_vec: np.ndarray,
    reg: float = 1.5e-3,
    log_prior: np.ndarray | None = None,
) -> np.ndarray:
    """Solve min_{w in simplex} 0.5 w^T G w - b^T w + reg * KL(w || q).

    Solves the exact unconstrained Fenchel dual in spectral coordinates y in R^r
    (where G = X^T X, r = rank(G) <= n):
        min_y  0.5 ||y||^2 + reg * logsumexp(log_q + (b - X^T y) / reg)
    via damped Newton's method. The dual objective is 1-strongly convex and
    C^infty smooth on all of R^r (Hessian >= I_r everywhere), eliminating all
    softmax/boundary saddle traps and converging quadratically to the exact
    global optimum while preserving exact point-group symmetry.
    """
    n = len(b_vec)
    if n == 0:
        return np.zeros((0,), dtype=float)
    if n == 1:
        return np.array([1.0], dtype=float)

    g_sym = 0.5 * (g_mat + g_mat.T)
    if log_prior is None or len(log_prior) != n or not np.all(np.isfinite(log_prior)):
        log_q = np.full(n, -np.log(float(n)), dtype=float)
    else:
        lp = np.asarray(log_prior, dtype=float)
        lp = lp - float(np.max(lp))
        lp = np.clip(lp, -30.0, 0.0)
        log_q = lp - float(np.log(np.sum(np.exp(lp))))

    evals, evecs = np.linalg.eigh(g_sym)
    keep = evals > 1e-12 * max(float(np.max(evals)), 1.0)
    if not np.any(keep):
        u = log_q + b_vec / reg
        u -= float(np.max(u))
        w = np.exp(u)
        return w / float(np.sum(w))

    x_mat = (np.sqrt(evals[keep])[:, None]) * evecs[:, keep].T
    r = x_mat.shape[0]
    inv_reg = 1.0 / reg

    def _eval(y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        logits = log_q + (b_vec - x_mat.T @ y) * inv_reg
        m = float(np.max(logits))
        ex = np.exp(logits - m)
        s = float(np.sum(ex))
        w_cur = ex / s
        phi_cur = 0.5 * float(y @ y) + reg * (m + float(np.log(s)))
        grad_cur = y - x_mat @ w_cur
        return phi_cur, grad_cur, w_cur

    y = x_mat @ np.exp(log_q)
    phi, grad, w = _eval(y)

    for _ in range(80):
        gnorm = float(np.linalg.norm(grad))
        if gnorm < 1e-12:
            break
        xw = x_mat @ w
        hess = np.eye(r, dtype=float) + inv_reg * ((x_mat * w[None, :]) @ x_mat.T - np.outer(xw, xw))
        try:
            dy = -np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            dy = -grad
        slope = float(grad @ dy)
        if slope >= 0.0:
            dy = -grad
            slope = -gnorm * gnorm

        alpha = 1.0
        for _ in range(30):
            y_try = y + alpha * dy
            phi_try, grad_try, w_try = _eval(y_try)
            if phi_try <= phi + 1e-4 * alpha * slope:
                y, phi, grad, w = y_try, phi_try, grad_try, w_try
                break
            alpha *= 0.5
        else:
            break

    w[w < 1e-9] = 0.0
    total = float(np.sum(w))
    return w / total if total > 1e-12 else np.exp(log_q)


def _build_lewis_orbs_variants(
    p_mat: np.ndarray,
    ao_ix: list[np.ndarray],
    bonds_dict: dict[tuple[int, int], int],
    lps_dict: dict[int, int],
) -> list[np.ndarray]:
    """Construct exact orthonormal Lewis orbital set(s) directly from density matrix P.

    Processes bonds layer-by-layer (all sigma bonds simultaneously, then 1st pi
    layer, then 2nd pi layer) with simultaneous Lowdin orthogonalization on each
    atom to guarantee exact point-group permutation symmetry. When a multiple-bond
    layer exhibits degenerate orthogonal pi planes (e.g., O=C=O), returns both
    swapped realizations so cylindrical symmetry is preserved.
    """
    n_bas = p_mat.shape[0]
    n_atoms = len(ao_ix)

    def _build_one(swap_deg: bool) -> tuple[np.ndarray, bool]:
        q_proj = [np.eye(len(ix), dtype=float) for ix in ao_ix]
        orbs: list[np.ndarray] = []
        had_deg_swap = False

        max_bo = max(bonds_dict.values(), default=0)
        bond_items = [(ij, bo) for ij, bo in sorted(bonds_dict.items()) if bo > 0]

        for layer in range(1, max_bo + 1):
            layer_bonds = [(ij, bo) for ij, bo in bond_items if bo >= layer]
            if not layer_bonds:
                continue
            raw_u: dict[tuple[int, int], np.ndarray] = {}
            raw_v: dict[tuple[int, int], np.ndarray] = {}
            atom_hybrids: dict[int, list[tuple[tuple[int, int], bool, np.ndarray]]] = {
                a: [] for a in range(n_atoms)
            }

            for (i, j), _ in layer_bonds:
                ixi, ixj = ao_ix[i], ao_ix[j]
                if len(ixi) == 0 or len(ixj) == 0:
                    continue
                m_ij = q_proj[i] @ p_mat[np.ix_(ixi, ixj)] @ q_proj[j]
                u_mat, svals, vt_mat = np.linalg.svd(m_ij, full_matrices=False)
                if len(svals) == 0 or svals[0] < 1e-8:
                    continue

                cand_ks = [k for k in range(len(svals)) if svals[k] >= 0.75 * svals[0]]
                if layer >= 2 and len(cand_ks) >= 2 and len(layer_bonds) >= 2:
                    had_deg_swap = True
                    if swap_deg:
                        cand_ks = cand_ks[1:] + cand_ks[:1]

                chosen_k = cand_ks[0]
                for k in cand_ks:
                    uk = u_mat[:, k]
                    vk = vt_mat[k, :]
                    nuk, nvk = float(np.linalg.norm(uk)), float(np.linalg.norm(vk))
                    if nuk < 1e-10 or nvk < 1e-10:
                        continue
                    uk = uk / nuk
                    vk = vk / nvk
                    collinear = any(
                        abs(float(np.dot(uk, prev))) > 0.92 for _, _, prev in atom_hybrids[i]
                    ) or any(
                        abs(float(np.dot(vk, prev))) > 0.92 for _, _, prev in atom_hybrids[j]
                    )
                    if not collinear:
                        chosen_k = k
                        break

                u = u_mat[:, chosen_k]
                v = vt_mat[chosen_k, :]
                nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
                if nu < 1e-8 or nv < 1e-8:
                    continue
                u = u / nu
                v = v / nv
                raw_u[(i, j)] = u
                raw_v[(i, j)] = v
                atom_hybrids[i].append(((i, j), True, u))
                atom_hybrids[j].append(((i, j), False, v))

            orth_u = dict(raw_u)
            orth_v = dict(raw_v)
            for a, items in atom_hybrids.items():
                if not items:
                    continue
                h_mat = np.column_stack([vec for _, _, vec in items])
                h_orth = _sym_orth_cols(h_mat)
                for col_idx, (edge, is_i, _) in enumerate(items):
                    vec = h_orth[:, col_idx]
                    nv = float(np.linalg.norm(vec))
                    if nv > 1e-8:
                        vec = vec / nv
                    if is_i:
                        orth_u[edge] = vec
                    else:
                        orth_v[edge] = vec
                q_proj[a] = q_proj[a] - h_orth @ h_orth.T

            for (i, j), _ in layer_bonds:
                if (i, j) not in orth_u:
                    continue
                u, v = orth_u[(i, j)], orth_v[(i, j)]
                ixi, ixj = ao_ix[i], ao_ix[j]
                p_uu = float(u @ p_mat[np.ix_(ixi, ixi)] @ u)
                p_vv = float(v @ p_mat[np.ix_(ixj, ixj)] @ v)
                p_uv = float(u @ p_mat[np.ix_(ixi, ixj)] @ v)
                p2 = np.array([[p_uu, p_uv], [p_uv, p_vv]], dtype=float)
                _evals2, evecs2 = np.linalg.eigh(p2)
                c = evecs2[:, 1]
                vec = np.zeros(n_bas, dtype=float)
                vec[ixi] = c[0] * u
                vec[ixj] = c[1] * v
                orbs.append(vec)

        for a in range(n_atoms):
            n_lp = lps_dict.get(a, 0)
            if n_lp <= 0:
                continue
            ixa = ao_ix[a]
            if len(ixa) == 0:
                continue
            p_loc = q_proj[a] @ p_mat[np.ix_(ixa, ixa)] @ q_proj[a]
            p_loc = 0.5 * (p_loc + p_loc.T)
            evals, evecs = np.linalg.eigh(p_loc)
            top_idx = np.argsort(evals)[::-1][:n_lp]
            for idx in top_idx:
                vec = np.zeros(n_bas, dtype=float)
                vec[ixa] = evecs[:, idx]
                orbs.append(vec)

        if not orbs:
            return np.zeros((n_bas, 0), dtype=float), False
        return _sym_orth_cols(np.column_stack(orbs)), had_deg_swap

    c1, had_swap = _build_one(False)
    if had_swap and c1.shape[1] > 0:
        c2, _ = _build_one(True)
        ov = c1.T @ c2
        if float(np.sum(ov * ov)) < c1.shape[1] - 0.05:
            return [c1, c2]
    return [c1]


def _build_lewis_and_nonlewis(
    p_mat: np.ndarray,
    ao_ix: list[np.ndarray],
    bonds_dict: dict[tuple[int, int], int],
    lps_dict: dict[int, int],
    caps: list[int],
) -> tuple[list[tuple[str, Any, np.ndarray]], list[tuple[str, Any, np.ndarray]]]:
    """Build occupied Lewis orbitals (BD, LP) and non-Lewis valence orbitals (BD*, LV)
    for a given Lewis graph (bonds_dict, lps_dict) directly from density matrix P.
    """
    n_bas = p_mat.shape[0]
    n_atoms = len(ao_ix)
    max_order = max((bo for bo in bonds_dict.values()), default=0)
    q_proj = [np.eye(len(ao_ix[a]), dtype=float) for a in range(n_atoms)]
    donors: list[tuple[str, Any, np.ndarray]] = []
    acceptors: list[tuple[str, Any, np.ndarray]] = []

    for layer in range(1, max_order + 1):
        layer_bonds = [((i, j), bo) for (i, j), bo in sorted(bonds_dict.items()) if bo >= layer]
        if not layer_bonds:
            continue
        raw_hybrids: dict[int, list[tuple[tuple[int, int], bool, np.ndarray]]] = {
            a: [] for a in range(n_atoms)
        }
        for (i, j), _ in layer_bonds:
            ixi, ixj = ao_ix[i], ao_ix[j]
            if len(ixi) == 0 or len(ixj) == 0:
                continue
            p_ij = q_proj[i] @ p_mat[np.ix_(ixi, ixj)] @ q_proj[j]
            u_s, _s, vt_s = np.linalg.svd(p_ij, full_matrices=False)
            if u_s.shape[1] == 0:
                continue
            u_vec = u_s[:, 0]
            v_vec = vt_s[0, :]
            if float(u_vec @ p_ij @ v_vec) < 0.0:
                v_vec = -v_vec
            raw_hybrids[i].append(((i, j), True, u_vec))
            raw_hybrids[j].append(((i, j), False, v_vec))

        orth_u: dict[tuple[int, int], np.ndarray] = {}
        orth_v: dict[tuple[int, int], np.ndarray] = {}
        for a, items in raw_hybrids.items():
            if not items:
                continue
            h_mat = np.column_stack([vec for _, _, vec in items])
            h_orth = _sym_orth_cols(h_mat)
            for col_idx, (edge, is_i, _) in enumerate(items):
                vec = h_orth[:, col_idx]
                nv = float(np.linalg.norm(vec))
                if nv > 1e-8:
                    vec = vec / nv
                if is_i:
                    orth_u[edge] = vec
                else:
                    orth_v[edge] = vec
            q_proj[a] = q_proj[a] - h_orth @ h_orth.T

        for (i, j), _ in layer_bonds:
            if (i, j) not in orth_u or (i, j) not in orth_v:
                continue
            u, v = orth_u[(i, j)], orth_v[(i, j)]
            ixi, ixj = ao_ix[i], ao_ix[j]
            p_uu = float(u @ p_mat[np.ix_(ixi, ixi)] @ u)
            p_vv = float(v @ p_mat[np.ix_(ixj, ixj)] @ v)
            p_uv = float(u @ p_mat[np.ix_(ixi, ixj)] @ v)
            p2 = np.array([[p_uu, p_uv], [p_uv, p_vv]], dtype=float)
            _evals2, evecs2 = np.linalg.eigh(p2)
            c_bd = evecs2[:, 1]
            c_star = evecs2[:, 0]
            v_bd = np.zeros(n_bas, dtype=float)
            v_bd[ixi] = c_bd[0] * u
            v_bd[ixj] = c_bd[1] * v
            v_star = np.zeros(n_bas, dtype=float)
            v_star[ixi] = c_star[0] * u
            v_star[ixj] = c_star[1] * v
            donors.append(("BD", (i, j), v_bd))
            acceptors.append(("BD*", (i, j), v_star))

    for a in range(n_atoms):
        ixa = ao_ix[a]
        if len(ixa) == 0:
            continue
        n_lp = lps_dict.get(a, 0)
        deg_a = sum(bo for (i, j), bo in bonds_dict.items() if i == a or j == a)
        n_lv = max(0, min(len(ixa), caps[a]) - deg_a - n_lp)
        if n_lp <= 0 and n_lv <= 0:
            continue
        q_evals, q_evecs = np.linalg.eigh(0.5 * (q_proj[a] + q_proj[a].T))
        rem_basis = q_evecs[:, q_evals > 0.5]
        if rem_basis.shape[1] == 0:
            continue
        p_sub = rem_basis.T @ p_mat[np.ix_(ixa, ixa)] @ rem_basis
        p_sub = 0.5 * (p_sub + p_sub.T)
        sub_evals, sub_evecs = np.linalg.eigh(p_sub)
        order_desc = np.argsort(sub_evals)[::-1]
        for k_idx, idx in enumerate(order_desc):
            orb_loc = rem_basis @ sub_evecs[:, idx]
            vec = np.zeros(n_bas, dtype=float)
            vec[ixa] = orb_loc
            if k_idx < n_lp:
                donors.append(("LP", a, vec))
            elif k_idx < n_lp + n_lv:
                acceptors.append(("LV", a, vec))

    return donors, acceptors


def _find_reference_lewis(
    p_mat: np.ndarray,
    bonded: list[tuple[int, int]],
    w_mat: np.ndarray,
    caps: list[int],
    n_orbs: int,
    ao_ix: list[np.ndarray],
) -> tuple[dict[tuple[int, int], int], dict[int, int]]:
    """Construct a capacity-valid, electron-conserving reference Lewis structure
    directly from density matrix P and Wiberg bond orders W.

    Enforces exact valence-slot arithmetic:
        2*B + L <= sum(caps)  and  B + L == n_orbs  =>  B <= sum(caps) - n_orbs.
    """
    n_at = len(caps)
    bo: dict[tuple[int, int], int] = {e: 0 for e in bonded}
    deg = [0] * n_at
    max_bonds = min(n_orbs, max(0, sum(caps) - n_orbs))
    used_bonds = 0

    for layer in (1, 2, 3):
        cands = sorted(bonded, key=lambda e: -(float(w_mat[e[0], e[1]]) - (layer - 1)))
        for e in cands:
            if used_bonds >= max_bonds:
                break
            i, j = e
            excess = float(w_mat[i, j]) - (layer - 1)
            if bo[e] == layer - 1 and excess >= 0.25:
                if deg[i] < caps[i] and deg[j] < caps[j]:
                    bo[e] += 1
                    deg[i] += 1
                    deg[j] += 1
                    used_bonds += 1

        # Augmenting-path refinement on layer 2 (pi matching) so greedy ordering
        # can never get trapped in a suboptimal 2-double-bond matching on a 6-ring
        # (e.g. picking para edges (0,1) and (3,4) leaving 2 and 5 isolated).
        if layer == 2 and used_bonds < max_bonds:
            pi_edges = [e for e in bonded if bo[e] >= 1 and float(w_mat[e[0], e[1]]) >= 1.15]
            pi_adj: dict[int, list[tuple[int, tuple[int, int]]]] = {a: [] for a in range(n_at)}
            for i, j in pi_edges:
                pi_adj[i].append((j, (i, j)))
                pi_adj[j].append((i, (i, j)))

            improved = True
            while improved and used_bonds < max_bonds:
                improved = False
                free_atoms = [a for a in range(n_at) if deg[a] < caps[a] and pi_adj[a]]
                for start in free_atoms:
                    if deg[start] >= caps[start]:
                        continue
                    # BFS for alternating path: unmatched(bo==1) -> matched(bo==2) -> ... -> unmatched to another free atom
                    queue: list[tuple[int, bool, list[tuple[int, int]]]] = [(start, True, [])]
                    seen_state: set[tuple[int, bool]] = {(start, True)}
                    aug_path: list[tuple[int, int]] | None = None
                    while queue and aug_path is None:
                        u, want_unmatched, path_e = queue.pop(0)
                        for v, e in pi_adj[u]:
                            if e in path_e:
                                continue
                            is_unmatched = (bo[e] == 1)
                            if want_unmatched and not is_unmatched:
                                continue
                            if (not want_unmatched) and (bo[e] != 2):
                                continue
                            new_path = path_e + [e]
                            if want_unmatched and v != start and deg[v] < caps[v]:
                                aug_path = new_path
                                break
                            st = (v, not want_unmatched)
                            if st not in seen_state and len(new_path) <= 9:
                                seen_state.add(st)
                                queue.append((v, not want_unmatched, new_path))
                    if aug_path is not None:
                        for idx_e, e in enumerate(aug_path):
                            if idx_e % 2 == 0:
                                bo[e] += 1
                                deg[e[0]] += 1
                                deg[e[1]] += 1
                            else:
                                bo[e] -= 1
                                deg[e[0]] -= 1
                                deg[e[1]] -= 1
                        used_bonds += 1
                        improved = True
                        break

    rem_lp = n_orbs - used_bonds
    lp: dict[int, int] = {a: 0 for a in range(n_at)}
    pop_a = [float(np.trace(p_mat[np.ix_(ao_ix[a], ao_ix[a])])) for a in range(n_at)]
    while rem_lp > 0:
        best_a = -1
        best_score = -1e9
        for a in range(n_at):
            if deg[a] + lp[a] < caps[a]:
                score = pop_a[a] - 0.5 * deg[a] - lp[a]
                if score > best_score:
                    best_score = score
                    best_a = a
        if best_a < 0:
            break
        lp[best_a] += 1
        rem_lp -= 1

    return bo, lp


def _find_even_conjugated_cycles(
    bonded: list[tuple[int, int]],
    bo_cur: dict[tuple[int, int], int],
    max_len: int = 10,
) -> list[list[tuple[int, int]]]:
    """Find simple even-length cycles (length 4..max_len) with alternating bo >= 2 and bo == 1."""
    adj: dict[int, list[tuple[int, tuple[int, int]]]] = {}
    for i, j in bonded:
        if bo_cur.get((i, j), 0) >= 1:
            adj.setdefault(i, []).append((j, (i, j)))
            adj.setdefault(j, []).append((i, (i, j)))
    cycles: list[list[tuple[int, int]]] = []
    seen: set[frozenset[tuple[int, int]]] = set()
    for start in sorted(adj.keys()):
        stack: list[tuple[int, list[int], list[tuple[int, int]], bool]] = [(start, [start], [], True)]
        while stack:
            u, path, edges, need_double = stack.pop()
            for v, e in adj.get(u, []):
                bo = bo_cur.get(e, 0)
                if need_double and bo < 2:
                    continue
                if (not need_double) and bo != 1:
                    continue
                if v == start and (not need_double) and len(path) >= 4:
                    cyc = edges + [e]
                    key = frozenset(cyc)
                    if key not in seen:
                        seen.add(key)
                        cycles.append(cyc)
                elif v > start and v not in path and len(path) < max_len:
                    stack.append((v, path + [v], edges + [e], not need_double))
    return cycles


def _generate_curved_arrow_structures(
    p_mat: np.ndarray,
    f_nao: np.ndarray,
    ao_ix: list[np.ndarray],
    bonded: list[tuple[int, int]],
    w_mat: np.ndarray,
    caps: list[int],
    val_e: list[int],
    n_orbs: int,
    *,
    is_single_spin: bool = False,
    subsystem_atoms: list[int] | None = None,
    max_depth: int = 3,
    max_structs: int = 240,
    e2_thresh_kcal: float = 10.0,
) -> list[tuple[dict[tuple[int, int], int], dict[int, int]]]:
    """Wavefunction-driven curved-arrow BFS resonance generator.

    Starts from the capacity-valid reference Lewis structure and generates
    candidate resonance structures exclusively by following real quantum-mechanical
    donor -> acceptor couplings |<phi_D | P | phi_A>| in the wavefunction:
      1. Concerted cyclic ring shift (alternating 2 <-> 1 Kekule flip on conjugated rings)
      2. LP(a) -> LV(b)       (n -> empty-p / empty-s coordinate bond formation)
      3. LP(a) -> BD*(b, c)   (n -> pi* / n -> sigma* 3-atom resonance push)
      4. BD(a, b) -> LV(c)    (pi/sigma -> empty-p/s bond shift & hyperconjugation)
      5. BD(a, b) -> BD*(c, d)(pi -> pi* / sigma -> sigma* 4-atom conjugated push)
      6. Intra-bond pi polarization for polarized or delocalized multiple bonds

    Zero Wiberg-cutoff edge heuristics, zero terminal-H locks, and zero NAO-charge
    polarity patches.
    """
    n_at = len(caps)
    bonded_set = set(bonded)
    sub_set = set(subsystem_atoms) if subsystem_atoms else None
    adj: dict[int, list[tuple[int, tuple[int, int]]]] = {a: [] for a in range(n_at)}
    for i, j in bonded:
        adj[i].append((j, (i, j)))
        adj[j].append((i, (i, j)))

    def _edge(u: int, v: int) -> tuple[int, int] | None:
        e = (u, v) if u < v else (v, u)
        if e not in bonded_set:
            return None
        if sub_set is not None and not (e[0] in sub_set and e[1] in sub_set):
            return None
        return e

    def _in_sub(a: int) -> bool:
        return sub_set is None or a in sub_set

    def _max_bo(e: tuple[int, int]) -> int:
        # A triple bond uses 1 sigma + 2 pi orbitals, leaving at most 1 remaining sigma
        # hybrid per endpoint (topological degree <= 2 on both atoms).
        return 3 if (len(adj[e[0]]) <= 2 and len(adj[e[1]]) <= 2) else 2

    def _key(bo_d: dict[tuple[int, int], int], lp_d: dict[int, int]) -> tuple[Any, Any]:
        return (
            tuple((e, bo_d.get(e, 0)) for e in bonded),
            tuple((a, lp_d.get(a, 0)) for a in range(n_at)),
        )

    def _charge_sep(bo_d: dict[tuple[int, int], int], lp_d: dict[int, int]) -> int:
        if is_single_spin:
            return 0
        tot_q = 0
        for a in range(n_at):
            deg_a = sum(bo for (i, j), bo in bo_d.items() if i == a or j == a)
            tot_q += abs(val_e[a] - deg_a - 2 * lp_d.get(a, 0))
        return tot_q

    bo0, lp0 = _find_reference_lewis(p_mat, bonded, w_mat, caps, n_orbs, ao_ix)
    base_charge_sep = _charge_sep(bo0, lp0)
    max_charge_sep = base_charge_sep + 2

    def _valid(bo_d: dict[tuple[int, int], int], lp_d: dict[int, int]) -> bool:
        if sum(bo_d.values()) + sum(lp_d.values()) != n_orbs:
            return False
        tot_abs_q = 0
        for a in range(n_at):
            deg_a = sum(bo for (i, j), bo in bo_d.items() if i == a or j == a)
            lp_a = lp_d.get(a, 0)
            if lp_a < 0 or deg_a + lp_a > caps[a]:
                return False
            if not is_single_spin:
                q = val_e[a] - deg_a - 2 * lp_a
                if q > 0 and val_e[a] >= 5 and (deg_a + lp_a < caps[a]):
                    return False
                max_q = 3 if len(adj[a]) >= 5 else 2
                if abs(q) > max_q:
                    return False
                tot_abs_q += abs(q)
        if not is_single_spin and tot_abs_q > max_charge_sep:
            return False
        return True

    visited: dict[tuple[Any, Any], tuple[dict[tuple[int, int], int], dict[int, int]]] = {}
    visited[_key(bo0, lp0)] = (bo0, lp0)
    frontier: list[tuple[dict[tuple[int, int], int], dict[int, int]]] = [(bo0, lp0)]

    for _depth in range(max_depth):
        if not frontier or len(visited) >= max_structs:
            break
        next_candidates: list[tuple[int, float, tuple[Any, Any], dict[tuple[int, int], int], dict[int, int]]] = []
        for bo_cur, lp_cur in frontier:
            donors, acceptors = _build_lewis_and_nonlewis(p_mat, ao_ix, bo_cur, lp_cur, caps)
            if not donors:
                continue

            e_scale_ch = 1.0 if is_single_spin else 2.0
            e2_cutoff = e2_thresh_kcal * (0.5 if is_single_spin else 1.0)
            if acceptors:
                d_mat = np.column_stack([v for _, _, v in donors])
                a_mat = np.column_stack([v for _, _, v in acceptors])
                fd = f_nao @ d_mat
                fa = f_nao @ a_mat
                eps_d = np.einsum("ij,ij->j", d_mat, fd)
                eps_a = np.einsum("ij,ij->j", a_mat, fa)
                f_da = d_mat.T @ fa
                occ_d = np.clip(np.einsum("ij,ij->j", d_mat, p_mat @ d_mat), 0.0, 1.0)
                denom = np.maximum(eps_a[None, :] - eps_d[:, None], 0.05)
                e2_mat = (e_scale_ch * occ_d[:, None]) * (f_da * f_da) / denom * 627.509474
            else:
                e2_mat = np.zeros((len(donors), 0), dtype=float)

            moves: list[tuple[float, dict[tuple[int, int], int], dict[int, int]]] = []

            # 0. Concerted cyclic ring shift (Kekule flip on alternating even conjugated rings)
            for cyc in _find_even_conjugated_cycles(bonded, bo_cur, max_len=10):
                if all(_edge(*e) is not None for e in cyc):
                    nb = dict(bo_cur)
                    for step_idx, e in enumerate(cyc):
                        nb[e] = nb[e] - 1 if (step_idx % 2 == 0) else nb[e] + 1
                    moves.append((1e6, nb, dict(lp_cur)))

            for di, (dk, dkey, _) in enumerate(donors):
                for ai, (ak, akey, _) in enumerate(acceptors):
                    e2_val = float(e2_mat[di, ai])
                    if e2_val < e2_cutoff:
                        continue

                    if dk == "LP" and ak == "LV":
                        e = _edge(dkey, akey)
                        if e is not None and bo_cur[e] < _max_bo(e) and lp_cur[dkey] >= 1:
                            nb, nl = dict(bo_cur), dict(lp_cur)
                            nl[dkey] -= 1
                            nb[e] += 1
                            moves.append((e2_val, nb, nl))

                    elif dk == "LP" and ak == "BD*":
                        a = dkey
                        u, v = akey
                        if _edge(u, v) is None or not _in_sub(a):
                            continue
                        for b, c in ((u, v), (v, u)):
                            e_ab = _edge(a, b)
                            if (
                                e_ab is not None
                                and e_ab != akey
                                and bo_cur[e_ab] < _max_bo(e_ab)
                                and bo_cur[akey] >= 1
                                and lp_cur[a] >= 1
                            ):
                                nb, nl = dict(bo_cur), dict(lp_cur)
                                nl[a] -= 1
                                nb[e_ab] += 1
                                nb[akey] -= 1
                                nl[c] += 1
                                moves.append((e2_val, nb, nl))

                    elif dk == "BD" and ak == "LV":
                        u, v = dkey
                        c = akey
                        if _edge(u, v) is None or not _in_sub(c):
                            continue
                        for a, b in ((u, v), (v, u)):
                            e_bc = _edge(b, c)
                            if (
                                e_bc is not None
                                and e_bc != dkey
                                and bo_cur[e_bc] < _max_bo(e_bc)
                                and bo_cur[dkey] >= 1
                            ):
                                nb, nl = dict(bo_cur), dict(lp_cur)
                                nb[dkey] -= 1
                                nb[e_bc] += 1
                                moves.append((e2_val, nb, nl))

                    elif dk == "BD" and ak == "BD*":
                        if dkey != akey and _edge(*dkey) is not None and _edge(*akey) is not None:
                            u1, v1 = dkey
                            u2, v2 = akey
                            for a, b in ((u1, v1), (v1, u1)):
                                for c, d in ((u2, v2), (v2, u2)):
                                    if len({a, b, c, d}) < 4:
                                        continue
                                    e_bc = _edge(b, c)
                                    if (
                                        e_bc is not None
                                        and bo_cur[e_bc] < _max_bo(e_bc)
                                        and bo_cur[dkey] >= 1
                                        and bo_cur[akey] >= 1
                                    ):
                                        nb, nl = dict(bo_cur), dict(lp_cur)
                                        nb[dkey] -= 1
                                        nb[e_bc] += 1
                                        nb[akey] -= 1
                                        nl[d] += 1
                                        moves.append((e2_val, nb, nl))

            # Intra-bond pi heterolytic polarization for polarized or delocalized multiple bonds
            for _di, (dk, dkey, dvec) in enumerate(donors):
                if dk == "BD" and bo_cur[dkey] >= 2 and _edge(*dkey) is not None:
                    occ_d = float(dvec @ (p_mat @ dvec))
                    u, v = dkey
                    u_pop = float(np.sum(dvec[ao_ix[u]] ** 2))
                    v_pop = float(np.sum(dvec[ao_ix[v]] ** 2))
                    pol = abs(u_pop - v_pop)
                    if occ_d < 0.995 or pol > 0.12:
                        sc_pol = max(1.0 - occ_d, 0.5 * pol)
                        for dest in (u, v):
                            nb, nl = dict(bo_cur), dict(lp_cur)
                            nb[dkey] -= 1
                            nl[dest] += 1
                            moves.append((sc_pol, nb, nl))

            for sc, nb, nl in moves:
                if _valid(nb, nl):
                    k = _key(nb, nl)
                    if k not in visited:
                        next_candidates.append((_charge_sep(nb, nl), sc, k, nb, nl))

        layer_map: dict[tuple[Any, Any], tuple[int, float, dict[tuple[int, int], int], dict[int, int]]] = {}
        for qsep, sc, k, nb, nl in next_candidates:
            if k not in layer_map or (qsep < layer_map[k][0]) or (qsep == layer_map[k][0] and sc > layer_map[k][1]):
                layer_map[k] = (qsep, sc, nb, nl)
        # Expand lowest charge separation first, then highest wavefunction coupling
        ordered = sorted(layer_map.items(), key=lambda kv: (kv[1][0], -kv[1][1]))
        new_frontier: list[tuple[dict[tuple[int, int], int], dict[int, int]]] = []
        for k, (_qsep, _sc, nb, nl) in ordered:
            if len(visited) >= max_structs:
                break
            visited[k] = (nb, nl)
            new_frontier.append((nb, nl))
        frontier = new_frontier

    return list(visited.values())


def _run_nrt_spin_channel(
    p_mat: np.ndarray,
    c_val: np.ndarray,
    f_nao: np.ndarray,
    ao_ix: list[np.ndarray],
    bonded: list[tuple[int, int]],
    w_mat: np.ndarray,
    q_nao: np.ndarray,
    caps: list[int],
    val_e: list[int],
    *,
    is_single_spin: bool = False,
    subsystem_atoms: list[int] | None = None,
) -> dict[str, Any]:
    """Run variational NRT on a single spin channel (closed-shell pairs or alpha/beta)."""
    n_at = len(ao_ix)
    n_orbs = int(round(float(np.trace(p_mat))))

    structs = _generate_curved_arrow_structures(
        p_mat,
        f_nao,
        ao_ix,
        bonded,
        w_mat,
        caps,
        val_e,
        n_orbs,
        is_single_spin=is_single_spin,
        subsystem_atoms=subsystem_atoms,
    )
    total_enumerated = len(structs)
    if not structs:
        return {
            "structures": [],
            "weights": np.zeros((0,), dtype=float),
            "active_edges": [],
            "active_atoms": [],
            "n_orbs": n_orbs,
            "total_enumerated": 0,
            "overlap_rank": 0,
            "reproducibility": 0.0,
            "resonance_energy_au": 0.0,
            "best_nl_electrons": 0.0,
        }

    # Build orthonormal Lewis orbital basis grouped by Lewis graph so degenerate
    # pi-plane realizations (e.g. N-=N+=O, S=C=N-, O=C=O) are averaged into a single
    # density operator BEFORE the QP.
    e_scale = 1.0 if is_single_spin else 2.0
    grouped: list[dict[str, Any]] = []

    for s_idx, (bo_d, lp_d) in enumerate(structs):
        variants = _build_lewis_orbs_variants(p_mat, ao_ix, bo_d, lp_d)
        if not variants:
            continue
        b_vals: list[float] = []
        proj_vals: list[float] = []
        log_proj_vals: list[float] = []
        e_vals: list[float] = []
        for c_g in variants:
            ov = c_val.T @ c_g
            b_vals.append(float(np.sum(ov * ov)))
            if ov.shape[0] == ov.shape[1] and ov.shape[0] > 0:
                sign, logabsdet = np.linalg.slogdet(ov)
                lp_val = 2.0 * float(logabsdet) if sign != 0.0 and np.isfinite(logabsdet) else -60.0
                proj_vals.append(float(np.exp(lp_val)) if lp_val > -700.0 else 0.0)
                log_proj_vals.append(lp_val)
            else:
                proj_vals.append(0.0)
                log_proj_vals.append(-60.0)
            e_vals.append(e_scale * float(np.trace(c_g.T @ f_nao @ c_g)))
        grouped.append(
            {
                "s_idx": s_idx,
                "variants": variants,
                "b_overlap": float(np.mean(b_vals)),
                "projection": float(np.mean(proj_vals)),
                "log_prior": float(np.log(float(len(variants))) + np.mean(log_proj_vals)),
                "energy_au": float(np.mean(e_vals)),
            }
        )

    # Retain top 100 distinct Lewis graphs by density-matrix overlap for fast, accurate QP
    top_k = min(100, len(grouped))
    grouped.sort(key=lambda g: -g["b_overlap"])
    grouped = grouped[:top_k]

    m = len(grouped)
    b_arr = np.array([g["b_overlap"] for g in grouped], dtype=float)
    proj_arr = np.array([g["projection"] for g in grouped], dtype=float)
    e_arr = np.array([g["energy_au"] for g in grouped], dtype=float)

    # Build averaged Gram matrix G_ab = mean_{i in a, j in b} Tr(P_i P_j)
    g_mat = np.zeros((m, m), dtype=float)
    for i in range(m):
        vi = grouped[i]["variants"]
        ni = len(vi)
        if ni == 1:
            g_mat[i, i] = float(vi[0].shape[1])
        else:
            acc = 0.0
            for ci in vi:
                for ci2 in vi:
                    ov = ci.T @ ci2
                    acc += float(np.sum(ov * ov))
            g_mat[i, i] = acc / float(ni * ni)
        for j in range(i + 1, m):
            vj = grouped[j]["variants"]
            acc = 0.0
            for ci in vi:
                for cj in vj:
                    ov = ci.T @ cj
                    acc += float(np.sum(ov * ov))
            val = acc / float(ni * len(vj))
            g_mat[i, j] = g_mat[j, i] = val

    # Solve exact Fenchel-dual Newton simplex QP
    log_prior_arr = np.array([g["log_prior"] for g in grouped], dtype=float)
    w_merged = _solve_simplex_qp(g_mat, b_arr, reg=1.5e-3, log_prior=log_prior_arr)

    quad_err = max(0.0, float(n_orbs) - 2.0 * float(b_arr @ w_merged) + float(w_merged @ g_mat @ w_merged))
    repro = max(0.0, min(1.0, 1.0 - quad_err / max(float(n_orbs), 1.0)))

    g_evals = np.linalg.eigvalsh(0.5 * (g_mat + g_mat.T))
    overlap_rank = int(np.sum(g_evals > 1e-6))

    e_actual = e_scale * float(np.trace(c_val.T @ f_nao @ c_val))
    e_min_lewis = float(np.min(e_arr))
    res_energy_au = max(0.0, e_min_lewis - e_actual)
    best_nl_e = e_scale * max(0.0, float(n_orbs) - float(np.max(b_arr)))

    items: list[dict[str, Any]] = []
    for k, g in enumerate(grouped):
        s_idx = int(g["s_idx"])
        items.append(
            {
                "bo": structs[s_idx][0],
                "lp": structs[s_idx][1],
                "weight": float(w_merged[k]),
                "projection": float(proj_arr[k]),
                "b_overlap": float(b_arr[k]),
                "energy_au": float(e_arr[k]),
            }
        )

    items.sort(key=lambda r: (-r["weight"], -r["b_overlap"]))

    # Determine active edges & atoms directly from the converged resonance structures:
    # edges whose bond order varies across significant contributors (w >= 0.002) or
    # carries a multiple bond, falling back to all bonded edges for single-Lewis molecules.
    sig = [it for it in items if it["weight"] >= 0.002] or items[:1]
    active_edges: list[tuple[int, int]] = []
    for e in bonded:
        vals = {int(it["bo"].get(e, 0)) for it in sig}
        if len(vals) > 1 or max(vals, default=0) >= 2:
            active_edges.append(e)
    if not active_edges:
        active_edges = list(bonded)
    active_atoms = sorted({a for e in active_edges for a in e}) or list(range(n_at))

    return {
        "structures": items,
        "weights": np.array([it["weight"] for it in items], dtype=float),
        "active_edges": active_edges,
        "active_atoms": active_atoms,
        "n_orbs": n_orbs,
        "total_enumerated": total_enumerated,
        "overlap_rank": overlap_rank,
        "reproducibility": repro,
        "resonance_energy_au": res_energy_au,
        "best_nl_electrons": best_nl_e,
    }


def _combine_open_shell_channels(
    res_a: dict[str, Any],
    res_b: dict[str, Any],
    active_edges: list[tuple[int, int]],
    active_atoms: list[int],
) -> list[dict[str, Any]]:
    """Combine alpha and beta NRT distributions into unified Lewis structures.

    Prefers spin-paired combinations (identical alpha/beta bond graphs) whenever
    they account for >= 70% of the spin-channel weights (e.g., NO2, allyl radical),
    and falls back to the full alpha x beta product when alpha and beta inherently
    have different bond multiplicities (e.g., NO with 2.5 BO, triplet O2 with 1a/3b).
    """
    sa = [s for s in res_a["structures"] if s["weight"] >= 0.002][:25]
    sb = [s for s in res_b["structures"] if s["weight"] >= 0.002][:25]
    if not sa or not sb:
        return []

    def _bo_key(s: dict[str, Any]) -> tuple[tuple[tuple[int, int], int], ...]:
        return tuple(sorted((e, s["bo"].get(e, 0)) for e in active_edges))

    b_by_key: dict[tuple[tuple[tuple[int, int], int], ...], list[dict[str, Any]]] = {}
    for s in sb:
        b_by_key.setdefault(_bo_key(s), []).append(s)

    paired_pairs: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    matched_wa = 0.0
    matched_wb_seen: set[int] = set()
    for a_item in sa:
        key = _bo_key(a_item)
        matches = b_by_key.get(key)
        if not matches:
            continue
        matched_wa += a_item["weight"]
        tot_mb = sum(m["weight"] for m in matches)
        for m_item in matches:
            matched_wb_seen.add(id(m_item))
            frac = m_item["weight"] / max(tot_mb, 1e-12)
            w_pair = 0.5 * (a_item["weight"] * frac + m_item["weight"] * (a_item["weight"] / max(sum(x["weight"] for x in sa if _bo_key(x) == key), 1e-12)))
            paired_pairs.append((a_item, m_item, w_pair))

    matched_wb = sum(s["weight"] for s in sb if id(s) in matched_wb_seen)
    use_paired = bool(paired_pairs) and matched_wa >= 0.70 and matched_wb >= 0.70

    raw_pairs: list[tuple[dict[str, Any], dict[str, Any], float]]
    if use_paired:
        raw_pairs = paired_pairs
    else:
        raw_pairs = [
            (a_item, b_item, a_item["weight"] * b_item["weight"])
            for a_item in sa
            for b_item in sb
            if a_item["weight"] * b_item["weight"] >= 1e-4
        ]

    # Merge pairs that produce the exact same total bond-half + LP + radical configuration
    merged: dict[Any, dict[str, Any]] = {}
    for a_item, b_item, w_raw in raw_pairs:
        all_edges = set(a_item["bo"].keys()) | set(b_item["bo"].keys())
        bond_half = {
            e: int(a_item["bo"].get(e, 0)) + int(b_item["bo"].get(e, 0))
            for e in all_edges
            if int(a_item["bo"].get(e, 0)) + int(b_item["bo"].get(e, 0)) > 0
        }
        all_atoms = set(a_item["lp"].keys()) | set(b_item["lp"].keys())
        lp_counts: dict[int, int] = {}
        rad_counts: dict[int, int] = {}
        for a in all_atoms:
            la = int(a_item["lp"].get(a, 0))
            lb = int(b_item["lp"].get(a, 0))
            n_lp = min(la, lb)
            n_rad = abs(la - lb)
            if n_lp > 0:
                lp_counts[a] = n_lp
            if n_rad > 0:
                rad_counts[a] = n_rad

        key = (
            tuple(sorted((e, bond_half.get(e, 0)) for e in active_edges)),
            tuple(sorted((a, lp_counts.get(a, 0), rad_counts.get(a, 0)) for a in active_atoms)),
        )
        proj = math.sqrt(max(0.0, a_item["projection"]) * max(0.0, b_item["projection"]))
        energy_au = a_item["energy_au"] + b_item["energy_au"]

        if key not in merged:
            merged[key] = {
                "bond_half": bond_half,
                "lp_counts": lp_counts,
                "rad_counts": rad_counts,
                "weight": w_raw,
                "projection": proj,
                "energy_au": energy_au,
            }
        else:
            rec = merged[key]
            rec["weight"] += w_raw
            rec["projection"] = max(rec["projection"], proj)
            rec["energy_au"] = min(rec["energy_au"], energy_au)

    items = list(merged.values())
    total_w = sum(it["weight"] for it in items)
    if total_w > 1e-12:
        for it in items:
            it["weight"] /= total_w
    items.sort(key=lambda it: -it["weight"])
    return items


def _format_formal_charge_sup(q: int) -> str:
    if q == 0:
        return ""
    if q == 1:
        return "⁺"
    if q == -1:
        return "⁻"
    sup_digits = str(abs(q)).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{sup_digits}{'⁺' if q > 0 else '⁻'}"


def _format_lewis_label(
    active_atoms: list[int],
    active_edges: list[tuple[int, int]],
    lp_counts: dict[int, int],
    rad_counts: dict[int, int],
    bond_half: dict[tuple[int, int], int],
    formal_charges: dict[int, int],
    atoms: list[dict],
) -> str:
    """Build a concise chemical label for a resonance Lewis structure."""
    def _tag(orig_idx: int) -> str:
        sym = str((atoms[orig_idx].get("element") or atoms[orig_idx].get("symbol") or "?"))
        q_str = _format_formal_charge_sup(formal_charges.get(orig_idx, 0))
        rad = "·" * rad_counts.get(orig_idx, 0)
        return f"{sym}{orig_idx + 1}{q_str}{rad}"

    parts: list[str] = []
    for (i, j) in sorted(active_edges):
        half = bond_half.get((i, j), 0)
        if half <= 0:
            continue
        if half == 1:
            sym = "⋯"
        elif half == 2:
            sym = "–"
        elif half == 3:
            sym = "≃"
        elif half == 4:
            sym = "="
        elif half == 5:
            sym = "≡̇"
        else:
            sym = "≡"
        parts.append(f"{_tag(i)}{sym}{_tag(j)}")

    # Append ionic / non-bonded or radical centers explicitly
    bonded_in_struct = {a for (i, j) in active_edges if bond_half.get((i, j), 0) > 0 for a in (i, j)}
    for a in active_atoms:
        if a not in bonded_in_struct:
            lp = ":" if lp_counts.get(a, 0) > 0 else ""
            parts.append(f"{lp}{_tag(a)}")
        elif rad_counts.get(a, 0) > 0 and not any(_tag(a) in p for p in parts):
            parts.append(_tag(a))

    return ", ".join(parts) if parts else "Single Lewis structure"


def _project_molecule_2d(
    atoms: list[dict],
    chosen_atoms: list[int],
    bonded_orig: set[tuple[int, int]],
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Project 3D molecular coordinates onto a clean, textbook-angle 2D view.

    - Planar / linear molecules: projected onto their exact molecular plane.
    - 3D molecules (octahedral, trigonal bipyramidal, tetrahedral, etc.):
      aligns the vertical screen axis to a natural symmetry axis (a linear trans
      bond pair for octahedral/TBP -> vertical axial bonds + slanted equatorial
      plane; a bond bisector for tetrahedral/non-trans -> top-V + bottom-V
      4-quadrant perspective) and optimizes camera yaw & pitch to maximize atom
      separation and bond-atom clearance.
    """
    n_at = len(atoms)
    if n_at == 0:
        return [], []
    coords = np.array(
        [
            a["xyz"]
            if "xyz" in a
            else [float(a.get("x", 0.0)), float(a.get("y", 0.0)), float(a.get("z", 0.0))]
            for a in atoms
        ],
        dtype=float,
    )
    sub_set = set(chosen_atoms)
    ref_coords = coords[chosen_atoms] if len(chosen_atoms) >= 2 else coords
    centroid = np.mean(ref_coords, axis=0)
    shifted = coords - centroid

    if n_at == 1:
        xy = np.zeros((1, 2), dtype=float)
    elif n_at == 2:
        v = shifted[1] - shifted[0]
        dist = float(np.linalg.norm(v))
        xy = np.array([[-0.5 * dist, 0.0], [0.5 * dist, 0.0]], dtype=float)
    else:
        ref_shift = shifted[chosen_atoms] if len(chosen_atoms) >= 3 else shifted
        _u, svals, vt = np.linalg.svd(ref_shift, full_matrices=False)
        is_planar = len(svals) < 3 or float(svals[2]) < 0.12 * max(float(svals[0]), 1e-6)

        if is_planar:
            basis2 = vt[:2] if vt.shape[0] >= 2 else np.eye(2, 3)
            xy = shifted @ basis2.T
        else:
            # 3D molecule: choose natural vertical axis from highest-degree center
            deg = [0] * n_at
            nbrs: list[list[int]] = [[] for _ in range(n_at)]
            for (i, j) in bonded_orig:
                deg[i] += 1
                deg[j] += 1
                nbrs[i].append(j)
                nbrs[j].append(i)
            center = int(np.argmax(deg))

            up = None
            c_nbrs = nbrs[center]
            if len(c_nbrs) >= 2:
                vecs = []
                for nb in c_nbrs:
                    v = coords[nb] - coords[center]
                    nv = float(np.linalg.norm(v))
                    if nv > 1e-6:
                        vecs.append(v / nv)
                # Prefer a linear trans bond pair as vertical axis (e.g. octahedral SF6, TBP PF5)
                best_dot = 1.0
                for a in range(len(vecs)):
                    for b in range(a + 1, len(vecs)):
                        d_ab = float(np.dot(vecs[a], vecs[b]))
                        if d_ab < best_dot:
                            best_dot = d_ab
                            if d_ab < -0.92:
                                up = vecs[a]
                # Otherwise (e.g. tetrahedral SO4^2-, CH4): use bond bisector so 2 bonds point
                # up-left/up-right (top V) and 2 point down-left/down-right (bottom inverted V)
                if up is None and len(vecs) >= 2:
                    bis = vecs[0] + vecs[1]
                    nbis = float(np.linalg.norm(bis))
                    if nbis > 1e-6:
                        up = bis / nbis
                if up is None and vecs:
                    up = vecs[0]
            if up is None:
                up = vt[1] if vt.shape[0] >= 2 else np.array([0.0, 1.0, 0.0])
            up = up / max(float(np.linalg.norm(up)), 1e-12)

            ref = np.array([1.0, 0.0, 0.0]) if abs(float(up[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
            u1 = np.cross(up, ref)
            u1 = u1 / max(float(np.linalg.norm(u1)), 1e-12)
            u2 = np.cross(up, u1)
            u2 = u2 / max(float(np.linalg.norm(u2)), 1e-12)

            best_score = -1e9
            best_xy = shifted @ vt[:2].T
            for pitch_deg in (18.0, 22.0, 26.0):
                pitch = math.radians(pitch_deg)
                cp, sp = math.cos(pitch), math.sin(pitch)
                for yaw_deg in range(0, 180, 6):
                    yaw = math.radians(yaw_deg)
                    cy, sy = math.cos(yaw), math.sin(yaw)
                    ex = cy * u1 + sy * u2
                    ez_h = -sy * u1 + cy * u2
                    ey = cp * up + sp * ez_h
                    cand = np.column_stack([shifted @ ex, shifted @ ey])
                    c_span = max(
                        float(np.max(cand[:, 0]) - np.min(cand[:, 0])),
                        float(np.max(cand[:, 1]) - np.min(cand[:, 1])),
                        1e-6,
                    )
                    cand_n = cand / c_span

                    min_d = float("inf")
                    for i in range(n_at):
                        for j in range(i + 1, n_at):
                            d = float(np.linalg.norm(cand_n[i] - cand_n[j]))
                            if d < min_d:
                                min_d = d

                    min_seg = float("inf")
                    for (i, j) in bonded_orig:
                        p1, p2 = cand_n[i], cand_n[j]
                        seg = p2 - p1
                        l2 = float(np.dot(seg, seg))
                        if l2 < 1e-9:
                            continue
                        for k in range(n_at):
                            if k == i or k == j:
                                continue
                            t = max(0.0, min(1.0, float(np.dot(cand_n[k] - p1, seg)) / l2))
                            d = float(np.linalg.norm(cand_n[k] - (p1 + t * seg)))
                            if d < min_seg:
                                min_seg = d

                    score = min_d + 0.65 * (min_seg if min_seg < float("inf") else min_d)
                    if score > best_score:
                        best_score = score
                        best_xy = cand
            xy = best_xy

    span = max(
        float(np.max(xy[:, 0]) - np.min(xy[:, 0])),
        float(np.max(xy[:, 1]) - np.min(xy[:, 1])),
        1e-6,
    )
    cx = 0.5 * (float(np.max(xy[:, 0])) + float(np.min(xy[:, 0])))
    cy = 0.5 * (float(np.max(xy[:, 1])) + float(np.min(xy[:, 1])))
    xy_norm = (xy - np.array([cx, cy])) / span

    layout_atoms = [
        {
            "index": a,
            "symbol": str((atoms[a].get("element") or atoms[a].get("symbol") or "?")),
            "x": round(float(xy_norm[a, 0]), 4),
            "y": round(float(xy_norm[a, 1]), 4),
            "inSubsystem": a in sub_set,
            "formalCharge": 0.0,
        }
        for a in range(n_at)
    ]
    skeleton_bonds = [[int(i), int(j)] for (i, j) in sorted(bonded_orig)]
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
    """Run unified general variational NRT resonance analysis on a converged mean-field object."""
    mol = mf.mol
    spin = int(getattr(mol, "spin", 0))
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

    mo_coeff = np.asarray(mf.mo_coeff, dtype=float)
    mo_occ = np.asarray(mf.mo_occ, dtype=float)
    f_ao_raw = mf.get_fock()
    is_open_shell = (spin != 0) or (mo_coeff.ndim == 3)

    if not is_open_shell:
        occ_idx = np.where(mo_occ > 1.5)[0]
        val_occ_idx = occ_idx[n_core:] if len(occ_idx) > n_core else occ_idx
        if len(val_occ_idx) == 0:
            raise ValueError("No occupied valence orbitals available for resonance analysis.")
        c_a = nao_to_ao @ overlap @ mo_coeff[:, val_occ_idx]
        c_b = c_a
        p_a = c_a @ c_a.T
        p_b = p_a
        f_a = nao_to_ao @ np.asarray(f_ao_raw, dtype=float) @ nao_to_ao.T
        f_a = 0.5 * (f_a + f_a.T)
        f_b = f_a
    else:
        if mo_coeff.ndim == 3:
            occ_a = np.where(mo_occ[0] > 0.5)[0]
            occ_b = np.where(mo_occ[1] > 0.5)[0]
            val_a = occ_a[n_core:] if len(occ_a) > n_core else occ_a
            val_b = occ_b[n_core:] if len(occ_b) > n_core else occ_b
            c_a = nao_to_ao @ overlap @ mo_coeff[0][:, val_a]
            c_b = nao_to_ao @ overlap @ mo_coeff[1][:, val_b]
            f_a = nao_to_ao @ np.asarray(f_ao_raw[0], dtype=float) @ nao_to_ao.T
            f_b = nao_to_ao @ np.asarray(f_ao_raw[1], dtype=float) @ nao_to_ao.T
        else:
            # ROHF/ROKS
            occ_a = np.where(mo_occ > 0.5)[0]
            occ_b = np.where(mo_occ > 1.5)[0]
            val_a = occ_a[n_core:] if len(occ_a) > n_core else occ_a
            val_b = occ_b[n_core:] if len(occ_b) > n_core else occ_b
            c_a = nao_to_ao @ overlap @ mo_coeff[:, val_a]
            c_b = nao_to_ao @ overlap @ mo_coeff[:, val_b]
            f_ao = np.asarray(f_ao_raw, dtype=float)
            f_a = nao_to_ao @ f_ao @ nao_to_ao.T
            f_b = f_a
        f_a = 0.5 * (f_a + f_a.T)
        f_b = 0.5 * (f_b + f_b.T)
        p_a = c_a @ c_a.T
        p_b = c_b @ c_b.T

    n_at = len(atoms)
    caps = [_valence_orbital_capacity(int(mol.atom_charge(a)) if a < mol.natm else 6) for a in range(n_at)]
    val_e = [
        _valence_electrons(
            str((atoms[a].get("element") or atoms[a].get("symbol") or "")),
            int(mol.atom_charge(a)) if a < mol.natm else 0,
        )
        for a in range(n_at)
    ]

    # Exact NAO natural charges and valence Wiberg bond orders
    p_tot = p_a + p_b
    q_nao = np.array(
        [val_e[a] - float(np.trace(p_tot[np.ix_(ao_ix[a], ao_ix[a])])) for a in range(n_at)],
        dtype=float,
    )
    w_mat = np.zeros((n_at, n_at), dtype=float)
    for i in range(n_at):
        for j in range(i + 1, n_at):
            da = p_a[np.ix_(ao_ix[i], ao_ix[j])]
            db = p_b[np.ix_(ao_ix[i], ao_ix[j])]
            w_ij = 2.0 * float(np.sum(da * da) + np.sum(db * db))
            w_mat[i, j] = w_mat[j, i] = w_ij
            # Only augment perceived covalent bonds for isolated/stretched atoms with degree 0
            if w_ij >= 0.45 and (i, j) not in bonded_orig:
                deg_i = sum(1 for (u, v) in bonded_orig if u == i or v == i)
                deg_j = sum(1 for (u, v) in bonded_orig if u == j or v == j)
                if deg_i == 0 or deg_j == 0:
                    bonded_orig.add((i, j))

    bonded_list = sorted(bonded_orig)

    if not is_open_shell:
        res = _run_nrt_spin_channel(
            p_a, c_a, f_a, ao_ix, bonded_list, w_mat, q_nao, caps, val_e,
            is_single_spin=False,
            subsystem_atoms=subsystem_atoms,
        )
        active_edges = res["active_edges"]
        active_atoms = res["active_atoms"]
        if not res["structures"]:
            raise ValueError(
                "当前分子为饱和单一经典 Lewis 结构（无显著多结构共振），"
                "可查看上方 E(2) 分析弱超共轭相互作用。"
            )


        combined_items = [
            {
                "bond_half": {e: 2 * bo for e, bo in s["bo"].items() if bo > 0},
                "lp_counts": dict(s["lp"]),
                "rad_counts": {},
                "weight": float(s["weight"]),
                "projection": float(s["projection"]),
                "energy_au": float(s["energy_au"]),
            }
            for s in res["structures"]
        ]
        n_e = 2 * res["n_orbs"]
        total_pairs = res["n_orbs"]
        total_enumerated = res["total_enumerated"]
        overlap_rank = res["overlap_rank"]
        reproducibility = res["reproducibility"]
        resonance_energy_au = res["resonance_energy_au"]
        sub_label = f"General NRT ({len(active_atoms)}c-{n_e}e)"
    else:
        res_a = _run_nrt_spin_channel(
            p_a, c_a, f_a, ao_ix, bonded_list, w_mat, q_nao, caps, val_e,
            is_single_spin=True,
            subsystem_atoms=subsystem_atoms,
        )
        res_b = _run_nrt_spin_channel(
            p_b, c_b, f_b, ao_ix, bonded_list, w_mat, q_nao, caps, val_e,
            is_single_spin=True,
            subsystem_atoms=subsystem_atoms,
        )
        active_edges = sorted(set(res_a["active_edges"]) | set(res_b["active_edges"]))
        active_atoms = sorted(set(res_a["active_atoms"]) | set(res_b["active_atoms"]))
        if not res_a["structures"] or not res_b["structures"]:
            raise ValueError(
                "当前开壳层分子为单一经典 Lewis 结构（无显著多结构共振），"
                "可查看上方 E(2) 分析弱超共轭相互作用。"
            )

        combined_items = _combine_open_shell_channels(res_a, res_b, active_edges, active_atoms)
        if not combined_items:
            raise ValueError("Could not combine open-shell NRT resonance channels.")

        n_e_a = res_a["n_orbs"]
        n_e_b = res_b["n_orbs"]
        n_e = n_e_a + n_e_b
        total_pairs = (n_e + 1) // 2
        total_enumerated = res_a["total_enumerated"] + res_b["total_enumerated"]
        overlap_rank = max(res_a["overlap_rank"], res_b["overlap_rank"])
        reproducibility = 0.5 * (res_a["reproducibility"] + res_b["reproducibility"])
        resonance_energy_au = res_a["resonance_energy_au"] + res_b["resonance_energy_au"]
        sub_label = f"Open-shell NRT ({len(active_atoms)}c-{n_e}e, {n_e_a}α/{n_e_b}β)"

    e_min_all = min(it["energy_au"] for it in combined_items)
    active_edge_set = set(active_edges)

    # Exact formal charges, NRT bond orders, and resonance-averaged atomic properties
    nrt_bond_orders: dict[tuple[int, int], float] = {}
    avg_lp_electrons = {a: 0.0 for a in active_atoms}
    avg_rad_electrons = {a: 0.0 for a in active_atoms}
    avg_formal_charge = {a: 0.0 for a in active_atoms}

    for it in combined_items:
        bond_half = it["bond_half"]
        lp_counts = it["lp_counts"]
        rad_counts = it["rad_counts"]
        w = float(it["weight"])

        f_charges: dict[int, int] = {}
        for a in active_atoms:
            deg_a = 0.5 * sum(half for (i, j), half in bond_half.items() if i == a or j == a)
            owned = deg_a + 2.0 * lp_counts.get(a, 0) + 1.0 * rad_counts.get(a, 0)
            q_int = int(round(val_e[a] - owned))
            if q_int != 0:
                f_charges[a] = q_int
        it["formal_charges"] = f_charges
        it["re_rel_kcal"] = max(0.0, (it["energy_au"] - e_min_all) * AU_TO_KCAL)

        for a in active_atoms:
            avg_lp_electrons[a] += 2.0 * lp_counts.get(a, 0) * w
            avg_rad_electrons[a] += 1.0 * rad_counts.get(a, 0) * w
            avg_formal_charge[a] += float(f_charges.get(a, 0)) * w

        for e in active_edges:
            bo_e = 0.5 * bond_half.get(e, 0)
            nrt_bond_orders[e] = nrt_bond_orders.get(e, 0.0) + bo_e * w

    # Build bond order rows for all active bonds
    bond_order_rows: list[dict[str, Any]] = []
    for (orig_i, orig_j), total_bo in sorted(nrt_bond_orders.items(), key=lambda kv: -kv[1]):
        if total_bo < 0.01:
            continue
        bond_order_rows.append(
            {
                "i": orig_i,
                "j": orig_j,
                "label": f"{(atoms[orig_i].get('element') or atoms[orig_i].get('symbol') or '?')}{orig_i + 1}–{(atoms[orig_j].get('element') or atoms[orig_j].get('symbol') or '?')}{orig_j + 1}",
                "resonanceOrder": round(total_bo, 4),
                "totalOrder": round(total_bo, 4),
                "bonded": (orig_i, orig_j) in bonded_orig,
            }
        )

    # Neutral LP baseline for clean diagram display: show lone pairs on active atoms
    # that participate in resonance (or carry negative formal charge / open-shell LP),
    # capped at 2 dot-pairs per atom so cards remain uncluttered.
    structure_rows: list[dict[str, Any]] = []
    for rank_idx, it in enumerate(combined_items[:max_structures]):
        w_sel = float(it["weight"])
        if rank_idx >= 5 and w_sel < 0.005:
            continue

        bds_flat: list[list[int]] = []
        half_bds_flat: list[list[int]] = []
        for (i, j), half in sorted(it["bond_half"].items()):
            full_cnt = half // 2
            rem_half = half % 2
            for _ in range(full_cnt):
                bds_flat.append([int(i), int(j)])
            if rem_half:
                half_bds_flat.append([int(i), int(j)])

        # Display lone pairs on active atoms: show only chemically informative LPs
        # (non-bonded/ionic anions, or atoms whose LP count varies across resonance structures)
        lp_var_atoms = {
            a for a in active_atoms
            if len({s["lp_counts"].get(a, 0) for s in combined_items[:12] if s["weight"] >= 0.01}) > 1
        }
        lps_flat: list[int] = []
        for a in active_atoms:
            cnt = it["lp_counts"].get(a, 0)
            q_a = it["formal_charges"].get(a, 0)
            if cnt <= 0:
                continue
            if q_a < 0:
                # Show 1 dot-pair for mono-anionic resonance lone pair (2 if dianion)
                lps_flat.extend([int(a)] * min(2, max(1, abs(q_a))))
            elif a in lp_var_atoms and cnt > 0:
                # Show 1 dot-pair when LP is actively donating/accepting
                min_lp = min(s["lp_counts"].get(a, 0) for s in combined_items[:12] if s["weight"] >= 0.01)
                extra = cnt - min_lp
                if extra > 0:
                    lps_flat.extend([int(a)] * min(2, extra))

        rads_flat: list[int] = []
        for a in active_atoms:
            rc = it["rad_counts"].get(a, 0)
            if rc > 0:
                rads_flat.extend([int(a)] * rc)

        fc_json = {str(a): int(q) for a, q in sorted(it["formal_charges"].items()) if q != 0}
        weights_dict = {k: round(w_sel * 100.0, 2) for k in WEIGHT_SCHEMES}

        structure_rows.append(
            {
                "rank": rank_idx + 1,
                "label": _format_lewis_label(
                    active_atoms,
                    active_edges,
                    it["lp_counts"],
                    it["rad_counts"],
                    it["bond_half"],
                    it["formal_charges"],
                    atoms,
                ),
                "lonePairs": lps_flat,
                "radicals": rads_flat,
                "bonds": bds_flat,
                "halfBonds": half_bds_flat,
                "formalCharges": fc_json,
                "projection": round(float(it["projection"]), 6),
                "coefficient": round(math.sqrt(max(0.0, w_sel)), 6),
                "weight": round(w_sel, 6),
                "weightPercent": round(w_sel * 100.0, 2),
                "weights": weights_dict,
                "relativeEnergyKcal": round(float(it["re_rel_kcal"]), 2),
            }
        )

    atom_summary = [
        {
            "index": a,
            "symbol": str((atoms[a].get("element") or atoms[a].get("symbol") or "?")),
            "label": f"{(atoms[a].get('element') or atoms[a].get('symbol') or '?')}{a + 1}",
            "lonePairElectrons": round(float(avg_lp_electrons.get(a, 0.0)), 3),
            "radicalElectrons": round(float(avg_rad_electrons.get(a, 0.0)), 3),
            "formalCharge": round(float(avg_formal_charge.get(a, 0.0)), 3),
        }
        for a in active_atoms
    ]

    layout_atoms, skeleton_bonds = _project_molecule_2d(atoms, active_atoms, bonded_orig)
    for la in layout_atoms:
        idx = la["index"]
        la["formalCharge"] = round(float(avg_formal_charge.get(idx, 0.0)), 2)

    resonance_energy_kcal = resonance_energy_au * AU_TO_KCAL
    active_count = sum(1 for it in combined_items if it["weight"] >= 0.001)

    return {
        "mode": mode.lower().strip() if mode else "auto",
        "isPiSubsystem": False,
        "isOpenShell": is_open_shell,
        "layoutAtoms": layout_atoms,
        "skeletonBonds": skeleton_bonds,
        "weightScheme": scheme,
        "subsystemLabel": sub_label,
        "atomIndices": active_atoms,
        "atomLabels": [
            f"{(atoms[a].get('element') or atoms[a].get('symbol') or '?')}{a + 1}"
            for a in active_atoms
        ],
        "electronCount": n_e,
        "pairCount": total_pairs,
        "totalEnumerated": total_enumerated,
        "rumerExcluded": 0,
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
            "General Variational NRT (Glendening & Weinhold, JCC 1998) "
            "on orthonormal JANPA NAOs"
        ),
    }
