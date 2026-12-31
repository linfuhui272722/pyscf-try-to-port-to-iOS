"""Interactive 3D molecule builder cleanup engine (WebMO-style).

Takes a user-sketched molecular graph (atoms, rough 2D/3D positions, bond
orders 1/2/3, and per-atom formal charges), automatically completes missing
hydrogens from standard valence + formal charge rules, assigns bond-order-aware
equilibrium bond lengths and VSEPR target angles, and relaxes the 3D geometry
with Fast Inertial Relaxation Engine (FIRE) in pure NumPy.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .elements import BY_SYMBOL, resolve

# Standard equilibrium bond lengths (Angstrom) for common (element1, element2, order) pairs.
_STANDARD_BONDS: dict[tuple[str, str, int], float] = {
    ("H", "H", 1): 0.74,
    ("C", "H", 1): 1.09,
    ("N", "H", 1): 1.01,
    ("O", "H", 1): 0.96,
    ("S", "H", 1): 1.34,
    ("P", "H", 1): 1.42,
    ("B", "H", 1): 1.19,
    ("Si", "H", 1): 1.48,
    ("F", "H", 1): 0.92,
    ("Cl", "H", 1): 1.27,
    ("Br", "H", 1): 1.41,
    ("I", "H", 1): 1.61,
    ("C", "C", 1): 1.54,
    ("C", "C", 2): 1.34,
    ("C", "C", 3): 1.20,
    ("C", "N", 1): 1.47,
    ("C", "N", 2): 1.28,
    ("C", "N", 3): 1.16,
    ("C", "O", 1): 1.43,
    ("C", "O", 2): 1.22,
    ("C", "O", 3): 1.13,
    ("C", "F", 1): 1.35,
    ("C", "Cl", 1): 1.77,
    ("C", "Br", 1): 1.94,
    ("C", "I", 1): 2.14,
    ("C", "S", 1): 1.82,
    ("C", "S", 2): 1.61,
    ("C", "P", 1): 1.84,
    ("N", "N", 1): 1.45,
    ("N", "N", 2): 1.25,
    ("N", "N", 3): 1.10,
    ("N", "O", 1): 1.36,
    ("N", "O", 2): 1.22,
    ("N", "O", 3): 1.15,
    ("O", "O", 1): 1.48,
    ("O", "O", 2): 1.21,
    ("S", "O", 1): 1.58,
    ("S", "O", 2): 1.44,
    ("P", "O", 1): 1.63,
    ("P", "O", 2): 1.48,
    ("S", "F", 1): 1.56,
    ("Cl", "F", 1): 1.65,
}

# Main-group valence electron counts for VSEPR lone-pair estimation.
_VALENCE_ELECTRONS: dict[str, int] = {
    "H": 1,
    "Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1,
    "Be": 2, "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2,
    "B": 3, "Al": 3, "Ga": 3, "In": 3, "Tl": 3,
    "C": 4, "Si": 4, "Ge": 4, "Sn": 4, "Pb": 4,
    "N": 5, "P": 5, "As": 5, "Sb": 5, "Bi": 5,
    "O": 6, "S": 6, "Se": 6, "Te": 6, "Po": 6,
    "F": 7, "Cl": 7, "Br": 7, "I": 7, "At": 7,
    "He": 2, "Ne": 8, "Ar": 8, "Kr": 8, "Xe": 8, "Rn": 8,
}


def target_bond_length(sym_a: str, sym_b: str, order: int) -> float:
    """Return equilibrium bond length in Angstrom for (sym_a, sym_b, order)."""
    order_i = max(1, min(3, int(order)))
    key1 = (sym_a, sym_b, order_i)
    if key1 in _STANDARD_BONDS:
        return _STANDARD_BONDS[key1]
    key2 = (sym_b, sym_a, order_i)
    if key2 in _STANDARD_BONDS:
        return _STANDARD_BONDS[key2]
    r_a = BY_SYMBOL[sym_a].covalent_radius if sym_a in BY_SYMBOL else 0.77
    r_b = BY_SYMBOL[sym_b].covalent_radius if sym_b in BY_SYMBOL else 0.77
    base = r_a + r_b
    if order_i == 2:
        return round(base * 0.885, 3)
    if order_i == 3:
        return round(base * 0.805, 3)
    return round(base, 3)


def target_hydrogen_count(symbol: str, formal_charge: int, bond_order_sum: int) -> int:
    """Number of implicit hydrogens to add to an atom given its formal charge and bond sum."""
    q = int(formal_charge)
    b = int(bond_order_sum)

    if symbol == "H":
        target = max(0, 1 - abs(q))
    elif symbol in ("B", "Al"):
        target = max(0, min(4, 3 - q))
    elif symbol in ("C", "Si", "Ge"):
        target = max(0, 4 - abs(q))
    elif symbol == "N":
        target = max(0, min(4, 3 + q))
    elif symbol in ("P", "As"):
        if q == 0 and b > 3:
            target = 5
        else:
            target = max(0, min(5, 3 + q))
    elif symbol == "O":
        target = max(0, min(3, 2 + q))
    elif symbol in ("S", "Se", "Te"):
        if q == 0 and b > 4:
            target = 6
        elif q == 0 and b > 2:
            target = 4
        else:
            target = max(0, min(6, 2 + q))
    elif symbol == "F":
        target = max(0, min(2, 1 + q))
    elif symbol in ("Cl", "Br", "I"):
        if q == 0 and b > 1:
            return 0
        target = max(0, min(2, 1 + q))
    else:
        # Metals and noble gases: do not auto-add hydrogens.
        return 0

    return max(0, target - b)


def _steric_and_angle(symbol: str, formal_charge: int, degree: int, bond_order_sum: int) -> tuple[int, float]:
    """Return (steric_number, ideal_angle_radians) from VSEPR rules."""
    if degree <= 1:
        return (degree, math.pi)

    ve = _VALENCE_ELECTRONS.get(symbol)
    if ve is None:
        # Transition metals / fallback: spread neighbors evenly
        if degree == 2:
            return (2, math.pi)
        if degree == 3:
            return (3, math.radians(120.0))
        if degree == 4:
            return (4, math.radians(109.4712))
        return (degree, math.radians(90.0))

    nonbonding = max(0, ve - int(formal_charge) - int(bond_order_sum))
    lone_pairs = nonbonding // 2
    sn = degree + lone_pairs

    if sn <= 2:
        return (2, math.pi)
    if sn == 3:
        if degree == 2:
            return (3, math.radians(118.0))
        return (3, math.radians(120.0))
    if sn == 4:
        if degree == 2:
            return (4, math.radians(104.5))
        if degree == 3:
            return (4, math.radians(107.0))
        return (4, math.radians(109.47122))
    if sn == 5:
        return (5, math.radians(90.0))
    return (sn, math.radians(90.0))


def _orthonormal_basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return two unit vectors (v1, v2) orthogonal to unit vector u."""
    u = u / (np.linalg.norm(u) + 1e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    v1 = np.cross(u, ref)
    v1 = v1 / (np.linalg.norm(v1) + 1e-12)
    v2 = np.cross(u, v1)
    v2 = v2 / (np.linalg.norm(v2) + 1e-12)
    return v1, v2


def _unit_directions_for_new_h(
    existing_dirs: list[np.ndarray],
    n_new: int,
    sn: int,
    ideal_angle: float,
    stagger_ref: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Compute clean 3D unit vectors for ``n_new`` hydrogens around a center."""
    if n_new <= 0:
        return []

    k = len(existing_dirs)

    if k == 0:
        if n_new == 1:
            return [np.array([1.0, 0.0, 0.0])]
        if n_new == 2:
            half = ideal_angle / 2.0
            return [
                np.array([math.sin(half), math.cos(half), 0.0]),
                np.array([-math.sin(half), math.cos(half), 0.0]),
            ]
        if n_new == 3:
            if sn <= 3:
                return [
                    np.array([math.cos(2 * math.pi * m / 3), math.sin(2 * math.pi * m / 3), 0.0])
                    for m in range(3)
                ]
            # Trigonal pyramid (e.g. NH3)
            z = -0.35
            r = math.sqrt(1.0 - z * z)
            return [
                np.array([r * math.cos(2 * math.pi * m / 3), r * math.sin(2 * math.pi * m / 3), z])
                for m in range(3)
            ]
        # Tetrahedral (4)
        tet = [
            np.array([1.0, 1.0, 1.0]),
            np.array([1.0, -1.0, -1.0]),
            np.array([-1.0, 1.0, -1.0]),
            np.array([-1.0, -1.0, 1.0]),
        ]
        return [v / np.linalg.norm(v) for v in tet[:n_new]]

    if k == 1:
        u1 = existing_dirs[0] / (np.linalg.norm(existing_dirs[0]) + 1e-12)
        v1, v2 = _orthonormal_basis(u1)
        if stagger_ref is not None:
            proj = stagger_ref - np.dot(stagger_ref, u1) * u1
            pnorm = np.linalg.norm(proj)
            if pnorm > 1e-4:
                v1 = proj / pnorm
                v2 = np.cross(u1, v1)
                v2 = v2 / (np.linalg.norm(v2) + 1e-12)
        cos_t = math.cos(ideal_angle)
        sin_t = math.sin(ideal_angle)
        # Offset azimuth by pi/n_new for staggered conformation when stagger_ref exists
        phase = math.pi / max(1, n_new) if stagger_ref is not None else 0.0
        out = []
        for m in range(n_new):
            phi = phase + 2.0 * math.pi * m / n_new
            d = cos_t * u1 + sin_t * (math.cos(phi) * v1 + math.sin(phi) * v2)
            out.append(d / (np.linalg.norm(d) + 1e-12))
        return out

    if k == 2:
        u1 = existing_dirs[0] / (np.linalg.norm(existing_dirs[0]) + 1e-12)
        u2 = existing_dirs[1] / (np.linalg.norm(existing_dirs[1]) + 1e-12)
        bis = -(u1 + u2)
        bnorm = np.linalg.norm(bis)
        if bnorm < 1e-4:
            bis, normal = _orthonormal_basis(u1)
        else:
            bis = bis / bnorm
            normal = np.cross(u1, u2)
            nnorm = np.linalg.norm(normal)
            if nnorm < 1e-4:
                normal, _ = _orthonormal_basis(bis)
            else:
                normal = normal / nnorm
        if n_new == 1:
            if sn <= 3:
                return [bis]
            # Pyramidal sp3 (e.g. R2N-H): tilt out of plane by ~35 deg
            d = math.cos(math.radians(35.0)) * bis + math.sin(math.radians(35.0)) * normal
            return [d / np.linalg.norm(d)]
        # n_new >= 2 (e.g. -CH2-)
        half = ideal_angle / 2.0
        d1 = math.cos(half) * bis + math.sin(half) * normal
        d2 = math.cos(half) * bis - math.sin(half) * normal
        return [d1 / np.linalg.norm(d1), d2 / np.linalg.norm(d2)]

    # k >= 3: point opposite the sum of existing directions, or along plane normal if coplanar
    s = sum(d / (np.linalg.norm(d) + 1e-12) for d in existing_dirs)
    snorm = np.linalg.norm(s)
    if snorm > 0.15:
        d = -s / snorm
    else:
        n = np.cross(existing_dirs[0], existing_dirs[1])
        nnorm = np.linalg.norm(n)
        d = n / nnorm if nnorm > 1e-4 else np.array([0.0, 0.0, 1.0])
    return [d]


def _graph_distances(n_atoms: int, adj: list[list[tuple[int, int]]]) -> np.ndarray:
    """Compute shortest-path topological distances (capped at 4) via BFS."""
    dist = np.full((n_atoms, n_atoms), 4, dtype=np.int32)
    for src in range(n_atoms):
        dist[src, src] = 0
        queue = [src]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            du = dist[src, u]
            if du >= 3:
                continue
            for v, _ in adj[u]:
                if dist[src, v] > du + 1:
                    dist[src, v] = du + 1
                    queue.append(v)
    return dist


def _relax_fire(
    pos: np.ndarray,
    symbols: list[str],
    formal_charges: list[int],
    bonds: list[tuple[int, int, int]],
    max_steps: int = 320,
) -> np.ndarray:
    """Relax 3D molecular coordinates using FIRE (Fast Inertial Relaxation Engine)."""
    n = len(symbols)
    if n <= 1:
        return pos.copy()

    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    bond_order_sum = [0] * n
    for i, j, order in bonds:
        adj[i].append((j, order))
        adj[j].append((i, order))
        bond_order_sum[i] += order
        bond_order_sum[j] += order

    # Precompute bond targets
    bond_i = np.array([b[0] for b in bonds], dtype=np.int32) if bonds else np.empty(0, dtype=np.int32)
    bond_j = np.array([b[1] for b in bonds], dtype=np.int32) if bonds else np.empty(0, dtype=np.int32)
    bond_r0 = (
        np.array([target_bond_length(symbols[i], symbols[j], o) for i, j, o in bonds], dtype=np.float64)
        if bonds
        else np.empty(0, dtype=np.float64)
    )

    # Precompute angle terms, trigonal planar OOP terms, and steric numbers
    steric = [0] * n
    angles_i: list[int] = []
    angles_j: list[int] = []  # center
    angles_k: list[int] = []
    angles_cos0: list[float] = []
    planar_centers: list[tuple[int, int, int, int]] = []
    hypervalent_centers: list[int] = []

    for center in range(n):
        nbrs = [nbr for nbr, _ in adj[center]]
        deg = len(nbrs)
        sn, theta0 = _steric_and_angle(symbols[center], formal_charges[center], deg, bond_order_sum[center])
        steric[center] = sn
        if deg >= 2:
            if sn >= 5:
                # For sp3d / sp3d2, pairwise neighbor repulsion cleanly produces
                # trigonal bipyramidal / octahedral geometry without wrong 90-vs-180 bias.
                hypervalent_centers.append(center)
            else:
                cos0 = math.cos(theta0)
                for a_idx in range(deg):
                    for b_idx in range(a_idx + 1, deg):
                        angles_i.append(nbrs[a_idx])
                        angles_j.append(center)
                        angles_k.append(nbrs[b_idx])
                        angles_cos0.append(cos0)
                if sn == 3 and deg == 3:
                    planar_centers.append((center, nbrs[0], nbrs[1], nbrs[2]))

    ang_i = np.array(angles_i, dtype=np.int32)
    ang_j = np.array(angles_j, dtype=np.int32)
    ang_k = np.array(angles_k, dtype=np.int32)
    ang_cos0 = np.array(angles_cos0, dtype=np.float64)

    # Precompute double-bond coplanarity pairs (X-A=B-Y where A, B are sp2/sn==3)
    db_planes: list[tuple[int, int, int, int]] = []
    for i, j, order in bonds:
        if order == 2 and steric[i] == 3 and steric[j] == 3:
            ni = [u for u, _ in adj[i] if u != j]
            nj = [u for u, _ in adj[j] if u != i]
            if ni and nj:
                for u in ni:
                    for v in nj:
                        db_planes.append((u, i, j, v))

    # Non-bonded pairs (topological distance >= 3) + 1-3 pairs on hypervalent centers
    gdist = _graph_distances(n, adj)
    nb_i_list: list[int] = []
    nb_j_list: list[int] = []
    nb_dmin_list: list[float] = []
    for i in range(n):
        ri = BY_SYMBOL[symbols[i]].covalent_radius if symbols[i] in BY_SYMBOL else 0.77
        for j in range(i + 1, n):
            if gdist[i, j] >= 3:
                rj = BY_SYMBOL[symbols[j]].covalent_radius if symbols[j] in BY_SYMBOL else 0.77
                nb_i_list.append(i)
                nb_j_list.append(j)
                # Soft steric floor: ~2.1 A for H..H, ~2.8 A for heavy..heavy
                nb_dmin_list.append(max(2.05, (ri + rj) * 1.85))
    nb_i = np.array(nb_i_list, dtype=np.int32)
    nb_j = np.array(nb_j_list, dtype=np.int32)
    nb_dmin = np.array(nb_dmin_list, dtype=np.float64)

    # 1-3 repulsion pairs on hypervalent centers (sn >= 5)
    hv_pairs: list[tuple[int, int]] = []
    for center in hypervalent_centers:
        nbrs = [nbr for nbr, _ in adj[center]]
        for a_idx in range(len(nbrs)):
            for b_idx in range(a_idx + 1, len(nbrs)):
                hv_pairs.append((nbrs[a_idx], nbrs[b_idx]))

    r = pos.astype(np.float64).copy()

    # Break exact coplanarity for sp3 centers with >=3 neighbors so 3D relaxation escapes 2D flatland.
    rng = np.random.default_rng(42)
    if n >= 4:
        z_span = float(np.ptp(r[:, 2]))
        if z_span < 1e-3:
            for idx in range(n):
                if steric[idx] >= 4 and len(adj[idx]) >= 3:
                    r[idx, 2] += 0.18
                    for m, (nbr, _) in enumerate(adj[idx]):
                        r[nbr, 2] += (-0.12 if m % 2 == 0 else 0.12)
        # Tiny deterministic jitter to break exact collinear/coincident degeneracies
        r += rng.normal(0.0, 1e-3, size=r.shape)

    k_bond = 60.0
    k_angle = 18.0
    k_oop = 16.0
    k_db = 4.0
    k_nb = 6.0
    k_hv = 12.0

    def compute_forces(coords: np.ndarray) -> np.ndarray:
        f = np.zeros_like(coords)

        # 1. Bond stretch: E = 0.5 * k_bond * (r - r0)^2
        if len(bond_i) > 0:
            diff = coords[bond_j] - coords[bond_i]
            dist = np.linalg.norm(diff, axis=1) + 1e-12
            mag = k_bond * (dist - bond_r0) / dist
            fvec = diff * mag[:, None]
            np.add.at(f, bond_i, fvec)
            np.add.at(f, bond_j, -fvec)

        # 2. Cosine angle bending: E = 0.5 * k_angle * (cos_theta - cos0)^2
        if len(ang_i) > 0:
            v1 = coords[ang_i] - coords[ang_j]
            v2 = coords[ang_k] - coords[ang_j]
            d1 = np.linalg.norm(v1, axis=1) + 1e-12
            d2 = np.linalg.norm(v2, axis=1) + 1e-12
            u1 = v1 / d1[:, None]
            u2 = v2 / d2[:, None]
            cos_t = np.clip(np.sum(u1 * u2, axis=1), -1.0, 1.0)
            dE_dcos = k_angle * (cos_t - ang_cos0)
            # d(cos_t)/dr_i = (u2 - cos_t * u1) / d1
            gi = (u2 - cos_t[:, None] * u1) * (dE_dcos / d1)[:, None]
            gk = (u1 - cos_t[:, None] * u2) * (dE_dcos / d2)[:, None]
            np.add.at(f, ang_i, -gi)
            np.add.at(f, ang_k, -gk)
            np.add.at(f, ang_j, gi + gk)

        # 3. Trigonal planar out-of-plane planarity
        for c, n1, n2, n3 in planar_centers:
            p1, p2, p3 = coords[n1], coords[n2], coords[n3]
            normal = np.cross(p2 - p1, p3 - p1)
            nn = np.linalg.norm(normal)
            if nn > 1e-6:
                nhat = normal / nn
                centroid = (p1 + p2 + p3) / 3.0
                h = float(np.dot(coords[c] - centroid, nhat))
                fc = -k_oop * h * nhat
                f[c] += fc
                f[n1] -= fc / 3.0
                f[n2] -= fc / 3.0
                f[n3] -= fc / 3.0

        # 4. Double-bond substituent coplanarity (sin^2 torsion)
        for u, a, b, v in db_planes:
            b1 = coords[a] - coords[u]
            b2 = coords[b] - coords[a]
            b3 = coords[v] - coords[b]
            n1 = np.cross(b1, b2)
            n2 = np.cross(b2, b3)
            ln1 = np.linalg.norm(n1)
            ln2 = np.linalg.norm(n2)
            if ln1 > 1e-5 and ln2 > 1e-5:
                u_n1 = n1 / ln1
                u_n2 = n2 / ln2
                cos_phi = float(np.clip(np.dot(u_n1, u_n2), -1.0, 1.0))
                # Pull u toward plane of (a, b, v) and v toward plane of (u, a, b)
                # E = 0.5 * k_db * (1 - cos_phi^2)
                h_u = float(np.dot(coords[u] - coords[a], u_n2))
                h_v = float(np.dot(coords[v] - coords[b], u_n1))
                scale = k_db * (1.0 - abs(cos_phi) + 0.35)
                f[u] -= scale * h_u * u_n2
                f[v] -= scale * h_v * u_n1

        # 5. Non-bonded soft steric repulsion
        if len(nb_i) > 0:
            diff = coords[nb_j] - coords[nb_i]
            dist = np.linalg.norm(diff, axis=1) + 1e-12
            overlap = nb_dmin - dist
            mask = overlap > 0.0
            if np.any(mask):
                mag = k_nb * overlap[mask] / dist[mask]
                fvec = diff[mask] * mag[:, None]
                np.add.at(f, nb_i[mask], -fvec)
                np.add.at(f, nb_j[mask], fvec)

        # 6. Hypervalent 1-3 repulsion (Coulomb-like 1/r^2 between ligands)
        for p, q in hv_pairs:
            diff = coords[q] - coords[p]
            d2 = float(np.dot(diff, diff)) + 0.05
            d = math.sqrt(d2)
            fvec = (k_hv / (d2 * d)) * diff
            f[p] -= fvec
            f[q] += fvec

        return f

    # FIRE parameters
    v = np.zeros_like(r)
    dt = 0.04
    dt_max = 0.14
    alpha = 0.15
    n_pos = 0

    f = compute_forces(r)
    for _ in range(max_steps):
        max_f = float(np.max(np.linalg.norm(f, axis=1)))
        if max_f < 1e-3:
            break

        # Clamp extreme forces from overlapping user-placed atoms
        fnorms = np.linalg.norm(f, axis=1, keepdims=True)
        scale = np.minimum(1.0, 25.0 / (fnorms + 1e-12))
        f_clamped = f * scale

        # Velocity Verlet step
        v += 0.5 * dt * f_clamped
        r += dt * v
        f = compute_forces(r)
        fnorms = np.linalg.norm(f, axis=1, keepdims=True)
        f_clamped = f * np.minimum(1.0, 25.0 / (fnorms + 1e-12))
        v += 0.5 * dt * f_clamped

        p = float(np.sum(f_clamped * v))
        if p > 0.0:
            vnorm = float(np.linalg.norm(v))
            fnorm = float(np.linalg.norm(f_clamped))
            if fnorm > 1e-12:
                v = (1.0 - alpha) * v + alpha * (vnorm / fnorm) * f_clamped
            n_pos += 1
            if n_pos > 5:
                dt = min(dt * 1.1, dt_max)
                alpha *= 0.99
        else:
            v[:] = 0.0
            dt = max(dt * 0.5, 0.005)
            alpha = 0.15
            n_pos = 0

    # Center at geometric centroid and orient principal axes cleanly for viewing
    r -= np.mean(r, axis=0, keepdims=True)
    if n >= 2:
        cov = r.T @ r
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        axes = eigvecs[:, order]
        if np.linalg.det(axes) < 0:
            axes[:, 2] *= -1.0
        r = r @ axes

    return r


def cleanup_molecule(params: dict[str, Any]) -> dict[str, Any]:
    """Clean up a sketched molecule: add missing hydrogens and relax 3D geometry.

    Expected ``params``:
    - ``atoms``: list of ``{"symbol": str, "xyz": [x, y, z], "formalCharge": int}``
    - ``bonds``: list of ``{"i": int, "j": int, "order": int}``
    - ``addHydrogens``: bool (default True)
    """
    raw_atoms = params.get("atoms") or []
    raw_bonds = params.get("bonds") or []
    add_hydrogens = bool(params.get("addHydrogens", True))

    if not raw_atoms:
        raise ValueError("cleanup_molecule requires at least one atom")

    symbols: list[str] = []
    coords: list[np.ndarray] = []
    charges: list[int] = []

    for item in raw_atoms:
        el = resolve(item.get("symbol", "C"))
        xyz = item.get("xyz") or [0.0, 0.0, 0.0]
        if len(xyz) != 3:
            raise ValueError(f"atom coordinates must have length 3, got {xyz!r}")
        symbols.append(el.symbol)
        coords.append(np.array([float(xyz[0]), float(xyz[1]), float(xyz[2])], dtype=np.float64))
        charges.append(int(item.get("formalCharge", 0)))

    n_init = len(symbols)
    bond_map: dict[tuple[int, int], int] = {}
    for b in raw_bonds:
        i = int(b["i"])
        j = int(b["j"])
        order = max(1, min(3, int(b.get("order", 1))))
        if i == j or i < 0 or j < 0 or i >= n_init or j >= n_init:
            continue
        key = (min(i, j), max(i, j))
        bond_map[key] = order

    bonds: list[tuple[int, int, int]] = [(i, j, o) for (i, j), o in sorted(bond_map.items())]

    # Build adjacency for initial heavy/sketched atoms
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_init)]
    bond_order_sum = [0] * n_init
    for i, j, o in bonds:
        adj[i].append((j, o))
        adj[j].append((i, o))
        bond_order_sum[i] += o
        bond_order_sum[j] += o

    added_h = 0
    if add_hydrogens:
        for i in range(n_init):
            n_h = target_hydrogen_count(symbols[i], charges[i], bond_order_sum[i])
            if n_h <= 0:
                continue

            existing_dirs: list[np.ndarray] = []
            stagger_ref: np.ndarray | None = None
            for nbr, _ in adj[i]:
                vec = coords[nbr] - coords[i]
                norm = float(np.linalg.norm(vec))
                if norm > 1e-4:
                    existing_dirs.append(vec / norm)
                if len(adj[i]) == 1 and stagger_ref is None:
                    # Look at neighbor's other neighbor to stagger hydrogens nicely
                    for nn, _ in adj[nbr]:
                        if nn != i:
                            svec = coords[nn] - coords[nbr]
                            if np.linalg.norm(svec) > 1e-4:
                                stagger_ref = svec
                                break

            total_deg = len(adj[i]) + n_h
            total_bo = bond_order_sum[i] + n_h
            sn, ideal_angle = _steric_and_angle(symbols[i], charges[i], total_deg, total_bo)
            dirs = _unit_directions_for_new_h(existing_dirs, n_h, sn, ideal_angle, stagger_ref)
            blen = target_bond_length(symbols[i], "H", 1)

            for d in dirs:
                h_idx = len(symbols)
                symbols.append("H")
                coords.append(coords[i] + blen * d)
                charges.append(0)
                bonds.append((i, h_idx, 1))
                added_h += 1

    pos = np.vstack(coords)
    relaxed = _relax_fire(pos, symbols, charges, bonds)

    out_atoms = [
        {
            "symbol": symbols[idx],
            "xyz": [round(float(relaxed[idx, 0]), 4), round(float(relaxed[idx, 1]), 4), round(float(relaxed[idx, 2]), 4)],
            "formalCharge": charges[idx],
        }
        for idx in range(len(symbols))
    ]
    out_bonds = [{"i": i, "j": j, "order": o} for i, j, o in bonds]
    atom_spec_lines = [
        f"{a['symbol']} {a['xyz'][0]:.4f} {a['xyz'][1]:.4f} {a['xyz'][2]:.4f}"
        for a in out_atoms
    ]
    total_charge = int(sum(charges))

    return {
        "ok": True,
        "atoms": out_atoms,
        "bonds": out_bonds,
        "atomSpec": "\n".join(atom_spec_lines),
        "totalCharge": total_charge,
        "addedHydrogens": added_h,
    }
