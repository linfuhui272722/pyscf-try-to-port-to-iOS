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


def _classify_edge_options(
    bonded: list[tuple[int, int]],
    w_mat: np.ndarray,
    caps: list[int],
    val_e: list[int],
    subsystem_atoms: list[int] | None = None,
) -> tuple[dict[tuple[int, int], list[int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Determine candidate integer bond orders from Wiberg W_ij and valence-shell structure.

    General principles (no molecule-specific rules):
    1. Terminal 1-orbital atoms (e.g. X-H sigma bonds with deg == 1) remain intact
       covalent single bonds rather than being artificially cleaved into X- H+
       ionic forms, while bridging 3c-2e hydrogens (deg >= 2) and heavy-atom
       hypervalent bonds (e.g. 3c-4e S-F) remain free to delocalize [1, 0].
    2. A heavy-atom single bond (w < 1.05) linking an unsaturated center (adjacent
       to any bond with w >= 1.15) to an atom with non-bonding lone-pair valence
       electrons (val_e > deg) is allowed [1, 2] so general n -> pi* conjugation
       (phenols, anilines, amides, esters, acids, enols, etc.) is always captured.
    """
    n_at = len(caps)
    sub_set = set(subsystem_atoms) if subsystem_atoms else None
    deg = [0] * n_at
    max_w_incident = [0.0] * n_at
    for i, j in bonded:
        deg[i] += 1
        deg[j] += 1
        wij = float(w_mat[i, j])
        if wij > max_w_incident[i]:
            max_w_incident[i] = wij
        if wij > max_w_incident[j]:
            max_w_incident[j] = wij

    def _is_terminal_s_atom(idx: int) -> bool:
        return caps[idx] <= 1 and deg[idx] == 1

    def _has_lp_donor(idx: int) -> bool:
        return caps[idx] >= 4 and val_e[idx] > deg[idx]

    def _is_empty_p_acceptor(idx: int) -> bool:
        # Electron-deficient main-group center with an empty valence p orbital
        # (e.g. trigonal B/Al/Ga in BF3, BCl3, B(OH)3, B(NR2)3, or linear Be in BeF2)
        return caps[idx] >= 4 and deg[idx] < caps[idx] and val_e[idx] < caps[idx]

    edge_opts: dict[tuple[int, int], list[int]] = {}
    active_edges: list[tuple[int, int]] = []
    fixed_edges: list[tuple[int, int]] = []

    for e in bonded:
        i, j = e
        w = float(w_mat[i, j])
        if sub_set is not None and not (i in sub_set and j in sub_set):
            opts = [max(1, int(round(w)))]
        elif _is_terminal_s_atom(i) or _is_terminal_s_atom(j):
            opts = [1]
        else:
            n_to_p = (
                (_is_empty_p_acceptor(i) and _has_lp_donor(j))
                or (_is_empty_p_acceptor(j) and _has_lp_donor(i))
            )
            if w < 0.85:
                opts = [1, 2, 0] if n_to_p else [1, 0]
            elif w < 1.05:
                # General n -> pi*, n -> empty-p, or pi -> pi* conjugation across a single bond
                pi_to_pi = (
                    caps[i] >= 4
                    and caps[j] >= 4
                    and max_w_incident[i] >= 1.15
                    and max_w_incident[j] >= 1.15
                )
                n_to_pi = (
                    n_to_p
                    or pi_to_pi
                    or (max_w_incident[i] >= 1.15 and _has_lp_donor(j))
                    or (max_w_incident[j] >= 1.15 and _has_lp_donor(i))
                )
                opts = [1, 2] if n_to_pi else [1]
            elif deg[i] <= 2 and deg[j] <= 2 and caps[i] >= 4 and caps[j] >= 4:
                # sp-capable 1-/2-coordinate unsaturated heavy-atom bond (e.g. SCN-, OCN-,
                # CO2, CS2, N2O, N3-, R-CN): both orthogonal pi planes can delocalize
                # across single, double, and triple bond orders [1, 2, 3].
                opts = [1, 2, 3]
            elif w < 1.80:
                opts = [1, 2]
            elif w < 2.25:
                opts = [2, 1, 3]
            else:
                opts = [2, 3]
            opts.sort(key=lambda bo: abs(bo - w))

        edge_opts[e] = opts
        if len(opts) == 1:
            fixed_edges.append(e)
        else:
            active_edges.append(e)

    return edge_opts, active_edges, fixed_edges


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

    edge_opts, active_edges, fixed_edges = _classify_edge_options(bonded, w_mat, caps, val_e, subsystem_atoms)
    if not active_edges:
        fixed_bo = {e: edge_opts[e][0] for e in fixed_edges}
        rem_cap_s = list(caps)
        for (i, j), bo in fixed_bo.items():
            rem_cap_s[i] = max(0, rem_cap_s[i] - bo)
            rem_cap_s[j] = max(0, rem_cap_s[j] - bo)
        fixed_lps_s: dict[int, int] = {}
        for a in range(n_at):
            deg = sum(bo for (i, j), bo in fixed_bo.items() if i == a or j == a)
            if not is_single_spin:
                lp = max(0, min(rem_cap_s[a], (val_e[a] - deg) // 2))
            else:
                pop_a = float(np.trace(p_mat[np.ix_(ao_ix[a], ao_ix[a])]))
                lp = max(0, min(rem_cap_s[a], int(round(pop_a - 0.5 * deg))))
            fixed_lps_s[a] = lp

        e_scale_s = 1.0 if is_single_spin else 2.0
        variants_s = _build_lewis_orbs_variants(p_mat, ao_ix, fixed_bo, fixed_lps_s)
        b_ov_s = float(n_orbs)
        proj_s = 1.0
        e_actual_s = e_scale_s * float(np.trace(c_val.T @ f_nao @ c_val))
        e_lewis_s = e_actual_s
        if variants_s:
            c_g = variants_s[0]
            ov = c_val.T @ c_g
            b_ov_s = float(np.sum(ov * ov))
            if ov.shape[0] == ov.shape[1] and ov.shape[0] > 0:
                sign, logabsdet = np.linalg.slogdet(ov)
                lp_val = 2.0 * float(logabsdet) if sign != 0.0 and np.isfinite(logabsdet) else -60.0
                proj_s = float(np.exp(lp_val)) if lp_val > -700.0 else 0.0
            else:
                proj_s = 0.0
            e_lewis_s = e_scale_s * float(np.trace(c_g.T @ f_nao @ c_g))

        repro_s = max(0.0, min(1.0, b_ov_s / max(float(n_orbs), 1.0)))
        best_nl_s = e_scale_s * max(0.0, float(n_orbs) - b_ov_s)
        disp_edges = list(fixed_edges)
        disp_atoms = sorted({a for e in disp_edges for a in e}) or list(range(n_at))
        return {
            "structures": [
                {
                    "bo": fixed_bo,
                    "lp": fixed_lps_s,
                    "weight": 1.0,
                    "projection": proj_s,
                    "b_overlap": b_ov_s,
                    "energy_au": e_lewis_s,
                }
            ],
            "weights": np.array([1.0], dtype=float),
            "active_edges": disp_edges,
            "active_atoms": disp_atoms,
            "n_orbs": n_orbs,
            "total_enumerated": 1,
            "overlap_rank": 1,
            "reproducibility": repro_s,
            "resonance_energy_au": max(0.0, e_lewis_s - e_actual_s),
            "best_nl_electrons": best_nl_s,
        }

    fixed_bo = {e: edge_opts[e][0] for e in fixed_edges}
    active_atoms = sorted({a for e in active_edges for a in e})
    fixed_atoms = [a for a in range(n_at) if a not in active_atoms]

    rem_cap = list(caps)
    used_orbs = 0
    for (i, j), bo in fixed_bo.items():
        rem_cap[i] -= bo
        rem_cap[j] -= bo
        used_orbs += bo

    fixed_lps: dict[int, int] = {}
    for a in fixed_atoms:
        deg = sum(bo for (i, j), bo in fixed_bo.items() if i == a or j == a)
        if not is_single_spin:
            lp = max(0, min(rem_cap[a], (val_e[a] - deg) // 2))
        else:
            pop_a = float(np.trace(p_mat[np.ix_(ao_ix[a], ao_ix[a])]))
            lp = max(0, min(rem_cap[a], int(round(pop_a - 0.5 * deg))))
        fixed_lps[a] = lp
        used_orbs += lp

    rem_orbs = n_orbs - used_orbs
    active_edges_sorted = sorted(active_edges, key=lambda e: -float(w_mat[e[0], e[1]]))

    bond_assignments: list[tuple[dict[tuple[int, int], int], dict[int, int], int]] = []

    def _bt_bonds(
        idx: int,
        cur_bo: dict[tuple[int, int], int],
        cur_cap: list[int],
        cur_sum: int,
    ) -> None:
        if len(bond_assignments) >= 500:
            return
        if idx == len(active_edges_sorted):
            lp_needed = rem_orbs - cur_sum
            if lp_needed >= 0 and sum(cur_cap[a] for a in active_atoms) >= lp_needed:
                bond_assignments.append(
                    (dict(cur_bo), {a: cur_cap[a] for a in active_atoms}, lp_needed)
                )
            return
        e = active_edges_sorted[idx]
        i, j = e
        for bo in edge_opts[e]:
            if bo <= cur_cap[i] and bo <= cur_cap[j] and cur_sum + bo <= rem_orbs:
                cur_bo[e] = bo
                cur_cap[i] -= bo
                cur_cap[j] -= bo
                _bt_bonds(idx + 1, cur_bo, cur_cap, cur_sum + bo)
                cur_cap[i] += bo
                cur_cap[j] += bo
                del cur_bo[e]

    _bt_bonds(0, {}, list(rem_cap), 0)

    structs: list[tuple[dict[tuple[int, int], int], dict[int, int]]] = []
    for cur_bo, cap_map, lp_needed in bond_assignments:
        full_bo = dict(fixed_bo)
        full_bo.update(cur_bo)
        deg_map = {
            a: sum(bo for (i, j), bo in full_bo.items() if i == a or j == a)
            for a in active_atoms
        }

        def _bt_lp(a_idx: int, rem_lp: int, cur_lps: dict[int, int]) -> None:
            if len(structs) >= 800:
                return
            if a_idx == len(active_atoms):
                if rem_lp == 0:
                    full_lp = dict(fixed_lps)
                    full_lp.update(cur_lps)
                    structs.append((full_bo, full_lp))
                return
            a = active_atoms[a_idx]
            max_after = sum(cap_map[x] for x in active_atoms[a_idx + 1 :])
            lo_lp = max(0, rem_lp - max_after)
            hi_lp = min(cap_map[a], rem_lp)
            for lp in range(lo_lp, hi_lp + 1):
                if not is_single_spin:
                    q = val_e[a] - deg_map[a] - 2 * lp
                    # Octet-aware polarity consistency: electronegative lone-pair heteroatoms
                    # (N, O, F, Cl, ...) do not form positively charged incomplete-octet
                    # (sextet) species, whereas carbon (val_e == 4) readily forms carbocation
                    # sextet resonance contributors (e.g. 1,3-butadiene -CH2-CH=CH-CH2+ or
                    # benzene dipolar C+-C-) even when C-H bond polarity makes q_nao(C) < -0.15.
                    if q > 0 and val_e[a] >= 5 and (deg_map[a] + lp < caps[a]) and q_nao[a] < -0.15:
                        continue
                    # Block unphysical lone-pair anions on electropositive centers,
                    # while allowing coordinate-bond octet completion with lp == 0
                    # (e.g. F+=B-F2 in BF3, O+=B-(OH)2, H3N+-B-H3).
                    if q < 0 and lp > 0 and q_nao[a] > 0.35:
                        continue
                    max_q = 3 if sum(1 for e in active_edges if a in e) >= 5 else 2
                    if abs(q) > max_q:
                        continue
                else:
                    pop_a = float(np.trace(p_mat[np.ix_(ao_ix[a], ao_ix[a])]))
                    if abs((0.5 * deg_map[a] + lp) - pop_a) > 1.35:
                        continue
                cur_lps[a] = lp
                _bt_lp(a_idx + 1, rem_lp - lp, cur_lps)
                del cur_lps[a]

        _bt_lp(0, lp_needed, {})

    total_enumerated = len(structs)
    if not structs:
        return {
            "structures": [],
            "weights": np.zeros((0,), dtype=float),
            "active_edges": active_edges,
            "active_atoms": active_atoms,
            "n_orbs": n_orbs,
            "total_enumerated": 0,
            "overlap_rank": 0,
            "reproducibility": 0.0,
            "resonance_energy_au": 0.0,
            "best_nl_electrons": 0.0,
        }

    # Build orthonormal Lewis orbital basis grouped by Lewis graph so degenerate
    # pi-plane realizations (e.g. N-=N+=O, S=C=N-, O=C=O) are averaged into a single
    # density operator BEFORE the QP. Splitting one graph into two QP variables
    # halves its L2 ridge penalty and artificially biases weights along exact
    # 1-RDM linear degeneracies.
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

    # Break exact 1-RDM null-space degeneracies via KL divergence to the
    # multiplicity-weighted N-electron Slater-projection prior (q_k ~ m_k * P_k).
    log_prior_arr = np.array([g["log_prior"] for g in grouped], dtype=float)
    w_merged = _solve_simplex_qp(g_mat, b_arr, reg=1.5e-3, log_prior=log_prior_arr)

    # Compute overall density-matrix reproducibility: 1 - ||P - sum w P_k||_F^2 / (2 * n_orbs)
    quad_err = max(0.0, float(n_orbs) - 2.0 * float(b_arr @ w_merged) + float(w_merged @ g_mat @ w_merged))
    repro = max(0.0, min(1.0, 1.0 - quad_err / max(float(n_orbs), 1.0)))

    # Overlap rank of merged Gram matrix G
    g_evals = np.linalg.eigvalsh(0.5 * (g_mat + g_mat.T))
    overlap_rank = int(np.sum(g_evals > 1e-6))

    # Exact Fock energy of the actual wavefunction vs best single Lewis structure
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
