"""Second-order perturbation energies, E(2), on top of the Lewis orbitals.

E(2) is the stabilisation a filled orbital gains by mixing with a nearby empty
one.  It is the quantity an NBO analysis is usually quoted for, and it answers
"where does this molecule's extra stability come from" — the lone pair on an
oxygen pushing into an O-H antibond, and so on.

The expression is the standard second-order perturbation of the Fock matrix:

    E(2)_{i->j} = -n_i * |F_{ij}|^2 / (eps_j - eps_i)

with ``n_i`` the donor's occupancy (up to 2 for closed-shell, up to 1 per spin
channel for open-shell UHF/UKS/ROHF/ROKS).

For open-shell references, the alpha and beta spin manifolds are analysed
separately with their respective Fock matrices (F_alpha, F_beta) and spin
densities (DM_alpha, DM_beta), matching standard NBO open-shell E(2), and
merged into a unified table tagged with ``(α)`` / ``(β)``.
"""

from __future__ import annotations

import numpy as np

from . import localized_orbitals

__all__ = ["compute", "HARTREE_TO_KCAL"]

#: CODATA hartree, in kcal/mol.  NBO reports E(2) in kcal/mol, so that is the
#: unit the numbers are quoted in.
HARTREE_TO_KCAL = 627.5094740631

#: kcal/mol per electronvolt, for the electronvolt conversion below.
_KCAL_PER_EV = 23.060548867

#: Hartree per electronvolt, for the gap conversion below.
_EV_PER_HARTREE = 27.211386245988

#: Orbital kinds that can donate.  A bond and a lone pair both hold electrons.
_DONOR_TYPES = ("bonding", "lonePair")

#: Orbital kinds that can accept.  An antibond and a Rydberg orbital are both
#: empty or nearly so.
_ACCEPTOR_TYPES = ("antiBonding", "rydberg")

#: Same-atom single-centre orbital types whose basis inside one atom is only
#: defined up to an intra-manifold rotation.
_ADAPT_TYPES = ("lonePair", "rydberg")

#: Interactions weaker than this are left out of the returned table; they are
#: still counted in the total.
_DEFAULT_THRESHOLD_KCAL = 0.05

#: Cap on the number of interactions returned, largest first.
_DEFAULT_MAX_INTERACTIONS = 200


def _extract_fock_and_density(mf):
    """Return ``(is_open_shell, fock_list, dm_list)`` for closed or open shell."""
    spin = int(getattr(getattr(mf, "mol", None), "spin", 0) or 0)
    raw_fock = mf.get_fock()
    fock_arr = np.asarray(raw_fock, dtype=float)
    dm_arr = np.asarray(mf.make_rdm1(), dtype=float)

    is_open = (spin != 0) or (fock_arr.ndim == 3) or (dm_arr.ndim == 3)
    if not is_open:
        f = 0.5 * (fock_arr + fock_arr.T)
        return False, [f], [dm_arr]

    # Open-shell: extract (F_alpha, F_beta) and (dm_alpha, dm_beta)
    if fock_arr.ndim == 3:
        fa = 0.5 * (fock_arr[0] + fock_arr[0].T)
        fb = 0.5 * (fock_arr[1] + fock_arr[1].T)
    elif hasattr(raw_fock, "focka") and hasattr(raw_fock, "fockb"):
        fa_raw = np.asarray(raw_fock.focka, dtype=float)
        fb_raw = np.asarray(raw_fock.fockb, dtype=float)
        fa = 0.5 * (fa_raw + fa_raw.T)
        fb = 0.5 * (fb_raw + fb_raw.T)
    else:
        f = 0.5 * (fock_arr + fock_arr.T)
        fa, fb = f, f

    if dm_arr.ndim == 3:
        dma, dmb = dm_arr[0], dm_arr[1]
    else:
        dma, dmb = 0.5 * dm_arr, 0.5 * dm_arr

    return True, [fa, fb], [dma, dmb]


def _fock_adapt_same_atom_blocks(
    mf,
    fock: np.ndarray,
    dm: np.ndarray,
    coefficients: np.ndarray,
    occupancies: np.ndarray,
    types: list[str],
    labels: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Fix arbitrary intra-atom rotations within same-atom lone-pair/Rydberg sets."""
    adapted = coefficients.copy()
    adapted_occ = occupancies.copy()

    groups: dict[tuple[str, str], list[int]] = {}
    for index, (orb_type, label) in enumerate(zip(types, labels)):
        if orb_type in _ADAPT_TYPES:
            groups.setdefault((orb_type, label), []).append(index)

    multi_groups = [idxs for idxs in groups.values() if len(idxs) > 1]
    if not multi_groups:
        return adapted, adapted_occ

    overlap = np.asarray(mf.get_ovlp(), dtype=float)
    sds = overlap @ dm @ overlap

    for idxs in multi_groups:
        block = adapted[:, idxs]
        submatrix = block.T @ fock @ block
        submatrix = 0.5 * (submatrix + submatrix.T)
        _values, vectors = np.linalg.eigh(submatrix)
        rotated = block @ vectors
        adapted[:, idxs] = rotated
        adapted_occ[idxs] = np.einsum("ij,ij->j", rotated, sds @ rotated)

    return adapted, adapted_occ


def _compute_channel(
    mf,
    atoms: list[dict],
    fock: np.ndarray,
    dm: np.ndarray,
    *,
    kind: str,
    spin_tag: str | None,
    max_occ: float,
    index_offset: int,
    threshold_kcal: float,
) -> tuple[str, int, int, float, list[dict], list[dict]]:
    """Compute E(2) for a single spin channel (closed-shell, α, or β)."""
    orbitals = localized_orbitals.lewis_orbitals(
        mf,
        atoms,
        kind=kind,
        spin_density=(dm if spin_tag is not None else None),
    )
    if orbitals is None:
        raise ValueError(
            "the Lewis orbital analysis could not run for this wavefunction, "
            "so E(2) is unavailable"
        )

    raw_coefficients = np.asarray(orbitals["coefficients"], dtype=float)
    raw_occupancies = np.asarray(orbitals["occupancies"], dtype=float)
    if spin_tag is not None:
        # lewis_orbitals scaled spin_density by 2.0 so thresholds work; rescale back to [0, 1].
        raw_occupancies = raw_occupancies * 0.5

    types = list(orbitals["types"])
    base_labels = list(orbitals["labels"])
    labels = [f"{lbl} ({spin_tag})" for lbl in base_labels] if spin_tag else base_labels

    coefficients, occupancies = _fock_adapt_same_atom_blocks(
        mf, fock, dm, raw_coefficients, raw_occupancies, types, base_labels
    )

    donor_indices = [i for i, t in enumerate(types) if t in _DONOR_TYPES]
    acceptor_indices = [i for i, t in enumerate(types) if t in _ACCEPTOR_TYPES]
    if not donor_indices or not acceptor_indices:
        return orbitals["kind"], len(donor_indices), len(acceptor_indices), 0.0, [], []

    diagonal = np.einsum("ij,ij->j", coefficients, fock @ coefficients)
    donors = coefficients[:, donor_indices]
    acceptors = coefficients[:, acceptor_indices]
    donor_energy = diagonal[donor_indices]
    acceptor_energy = diagonal[acceptor_indices]

    coupling = donors.T @ fock @ acceptors
    gap = acceptor_energy[None, :] - donor_energy[:, None]

    uphill = gap <= 0.0
    safe_gap = np.where(uphill, np.inf, gap)
    donor_occupancy = np.clip(occupancies[donor_indices], 0.0, max_occ)
    energy = -donor_occupancy[:, None] * coupling ** 2 / safe_gap
    energy = np.where(uphill, 0.0, energy)

    total = float(energy.sum())
    energy_kcal = energy * HARTREE_TO_KCAL
    flat_order = np.argsort(np.abs(energy_kcal).ravel())[::-1]

    interactions: list[dict] = []
    for flat in flat_order:
        donor_local, acceptor_local = divmod(int(flat), energy.shape[1])
        value = float(energy[donor_local, acceptor_local])
        if abs(float(energy_kcal[donor_local, acceptor_local])) < threshold_kcal:
            break
        donor_global = donor_indices[donor_local]
        acceptor_global = acceptor_indices[acceptor_local]
        interactions.append(
            {
                "donor": index_offset + donor_global,
                "acceptor": index_offset + acceptor_global,
                "donorLabel": labels[donor_global],
                "acceptorLabel": labels[acceptor_global],
                "donorType": types[donor_global],
                "acceptorType": types[acceptor_global],
                "energyKcal": round(value * HARTREE_TO_KCAL, 6),
                "energyEv": round(value * HARTREE_TO_KCAL / _KCAL_PER_EV, 6),
                "donorEnergy": round(float(donor_energy[donor_local]), 8),
                "acceptorEnergy": round(float(acceptor_energy[acceptor_local]), 8),
                "coupling": round(float(coupling[donor_local, acceptor_local]), 8),
                "gap": round(float(gap[donor_local, acceptor_local]), 8),
                "gapEv": round(float(gap[donor_local, acceptor_local]) * _EV_PER_HARTREE, 6),
            }
        )

    orb_list = [
        {
            "index": index_offset + i,
            "label": labels[i],
            "type": types[i],
            "occupancy": round(float(occupancies[i]), 6),
            "energy": round(float(diagonal[i]), 8),
        }
        for i in range(len(types))
    ]
    return orbitals["kind"], len(donor_indices), len(acceptor_indices), total, interactions, orb_list


def compute(
    mf,
    atoms: list[dict],
    *,
    kind: str = "clpo",
    threshold_kcal: float = _DEFAULT_THRESHOLD_KCAL,
    max_interactions: int = _DEFAULT_MAX_INTERACTIONS,
) -> dict:
    """E(2) for every donor-acceptor pair of a converged mean field.

    Supports both closed-shell (RHF/RKS) and open-shell (UHF/UKS/ROHF/ROKS)
    wavefunctions.
    """
    is_open, focks, dms = _extract_fock_and_density(mf)

    if not is_open:
        orb_kind, n_don, n_acc, total, interactions, orb_list = _compute_channel(
            mf,
            atoms,
            focks[0],
            dms[0],
            kind=kind,
            spin_tag=None,
            max_occ=2.0,
            index_offset=0,
            threshold_kcal=threshold_kcal,
        )
        if n_don == 0:
            raise ValueError("no filled orbitals were found to donate electron density")
        if n_acc == 0:
            raise ValueError(
                "no empty orbitals were found to accept electron density; a larger "
                "basis set is needed for an E(2) analysis"
            )
        interactions = interactions[:max_interactions]
        method_note = (
            f"second-order perturbation energies (E(2)) from {orb_kind} "
            f"Lewis orbitals (JANPA 2.02 port)"
        )
    else:
        orb_kind_a, n_don_a, n_acc_a, tot_a, inter_a, orbs_a = _compute_channel(
            mf,
            atoms,
            focks[0],
            dms[0],
            kind=kind,
            spin_tag="α",
            max_occ=1.0,
            index_offset=0,
            threshold_kcal=threshold_kcal,
        )
        orb_kind_b, n_don_b, n_acc_b, tot_b, inter_b, orbs_b = _compute_channel(
            mf,
            atoms,
            focks[1],
            dms[1],
            kind=kind,
            spin_tag="β",
            max_occ=1.0,
            index_offset=len(orbs_a),
            threshold_kcal=threshold_kcal,
        )
        orb_kind = orb_kind_a
        n_don = n_don_a + n_don_b
        n_acc = n_acc_a + n_acc_b
        if n_don == 0:
            raise ValueError("no filled orbitals were found to donate electron density")
        if n_acc == 0:
            raise ValueError(
                "no empty orbitals were found to accept electron density; a larger "
                "basis set is needed for an E(2) analysis"
            )
        total = tot_a + tot_b
        interactions = sorted(
            inter_a + inter_b, key=lambda x: abs(x["energyKcal"]), reverse=True
        )[:max_interactions]
        orb_list = orbs_a + orbs_b
        method_note = (
            f"open-shell α/β second-order perturbation energies (E(2)) from {orb_kind} "
            f"Lewis orbitals (JANPA 2.02 port)"
        )

    return {
        "ok": True,
        "kind": orb_kind,
        "donorCount": n_don,
        "acceptorCount": n_acc,
        "totalStabilization": round(total, 10),
        "totalStabilizationKcal": round(total * HARTREE_TO_KCAL, 6),
        "interactionCount": len(interactions),
        "thresholdKcal": threshold_kcal,
        "interactions": interactions,
        "orbitals": orb_list,
        "analysisMethod": method_note,
    }
