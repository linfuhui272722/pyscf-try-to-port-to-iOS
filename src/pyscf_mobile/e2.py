"""Second-order perturbation energies, E(2), on top of the Lewis orbitals.

E(2) is the stabilisation a filled orbital gains by mixing with a nearby empty
one.  It is the quantity an NBO analysis is usually quoted for, and it answers
"where does this molecule's extra stability come from" — the lone pair on an
oxygen pushing into an O-H antibond, and so on.

The expression is the standard second-order perturbation of the Fock matrix:

    E(2)_{i->j} = -n_i * |F_{ij}|^2 / (eps_j - eps_i)

with ``n_i`` the donor's occupancy.  What makes the numbers come out right is
which orbitals are used, and getting that wrong is easy in a way that is not
obvious from the result — see the note on ``localized_orbitals.lewis_orbitals``.
In short:

* The donors and acceptors are the **Lewis orbitals** — bonds, lone pairs and
  their antibond and Rydberg partners — not canonical molecular orbitals.  For
  a converged reference, Brillouin's theorem makes the canonical occupied-virtual
  Fock block zero, so a canonical E(2) would report essentially nothing while
  the stabilisation it is meant to measure is real.
* The Lewis orbitals are orthonormal across the whole molecule, so the matrix
  element is the interaction and nothing else.

The energy denominators are the diagonal Fock elements in the same orbital set.
Only same-atom degenerate manifolds (an atom's Rydberg set, or multiple lone
pairs on the same atom) are rotated to diagonalise the Fock matrix within
themselves; bonds and antibonds are never mixed across centres or types, so
every orbital keeps its true localised character, label, type, occupancy and
molecular symmetry.

Only closed-shell references are analysed.  An open-shell reference (UHF, UKS,
or ROHF with unpaired electrons) has separate alpha and beta spin structures
and is declined.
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
#: defined up to an intra-manifold rotation.  Diagonalising the Fock matrix
#: strictly within each ``(type, label)`` group fixes that gauge without mixing
#: distinct atoms, bonds, or orbital types.
_ADAPT_TYPES = ("lonePair", "rydberg")

#: Interactions weaker than this are left out of the returned table; they are
#: still counted in the total.
_DEFAULT_THRESHOLD_KCAL = 0.05

#: Cap on the number of interactions returned, largest first.
_DEFAULT_MAX_INTERACTIONS = 200


def _symmetrised_fock(mf) -> np.ndarray:
    """The Fock matrix, symmetrised, for a closed-shell reference."""
    spin = int(getattr(getattr(mf, "mol", None), "spin", 0) or 0)
    if spin != 0:
        raise ValueError(
            "E(2) needs a closed-shell reference: an open-shell wavefunction "
            "has separate alpha and beta spin manifolds and cannot be paired "
            "with total-density Lewis orbitals"
        )
    fock = np.asarray(mf.get_fock(), dtype=float)
    if fock.ndim == 3:
        raise ValueError(
            "E(2) needs a closed-shell reference: an unrestricted wavefunction "
            "has one Fock matrix per spin, and pairing either with the "
            "total-density orbitals would not be meaningful"
        )
    return 0.5 * (fock + fock.T)


def _fock_adapt_same_atom_blocks(
    mf,
    fock: np.ndarray,
    coefficients: np.ndarray,
    occupancies: np.ndarray,
    types: list[str],
    labels: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Fix arbitrary intra-atom rotations within same-atom lone-pair/Rydberg sets.

    Two SCF runs that agree to 1e-14 in energy and density can produce an atom's
    Rydberg orbitals (and multiple lone pairs on one atom) rotated arbitrarily
    within their own span.  Diagonalising the Fock matrix *globally* across all
    donors or all acceptors would destroy localisation, mix bonds with lone
    pairs and antibonds with Rydbergs, and scramble orbital labels and molecular
    symmetry.

    Instead, we diagonalise the Fock matrix strictly within each same-atom,
    same-type block (e.g. all Rydbergs on O1, or all lone pairs on O1).  Every
    rotated orbital keeps its exact atom label and type, bonds and antibonds
    remain untouched, and the resulting E(2) is both physically localised and
    reproducible across runs.
    """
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
    dm = np.asarray(mf.make_rdm1(), dtype=float)
    if dm.ndim == 3:
        dm = dm[0] + dm[1]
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


def compute(
    mf,
    atoms: list[dict],
    *,
    kind: str = "clpo",
    threshold_kcal: float = _DEFAULT_THRESHOLD_KCAL,
    max_interactions: int = _DEFAULT_MAX_INTERACTIONS,
) -> dict:
    """E(2) for every donor-acceptor pair of a converged mean field.

    ``kind`` selects the Lewis orbital set from ``localized_orbitals``:
    ``"clpo"`` for the chemist's orbitals, which keep lone pairs on their own
    atom, or ``"lpo"`` for the plain ones.  ``threshold_kcal`` is the smallest
    interaction, in kcal/mol, that is listed.
    """
    fock = _symmetrised_fock(mf)

    orbitals = localized_orbitals.lewis_orbitals(mf, atoms, kind=kind)
    if orbitals is None:
        raise ValueError(
            "the Lewis orbital analysis could not run for this wavefunction, "
            "so E(2) is unavailable"
        )

    raw_coefficients = np.asarray(orbitals["coefficients"], dtype=float)
    raw_occupancies = np.asarray(orbitals["occupancies"], dtype=float)
    types = list(orbitals["types"])
    labels = list(orbitals["labels"])

    coefficients, occupancies = _fock_adapt_same_atom_blocks(
        mf, fock, raw_coefficients, raw_occupancies, types, labels
    )

    donor_indices = [i for i, t in enumerate(types) if t in _DONOR_TYPES]
    acceptor_indices = [i for i, t in enumerate(types) if t in _ACCEPTOR_TYPES]
    if not donor_indices:
        raise ValueError("no filled orbitals were found to donate electron density")
    if not acceptor_indices:
        raise ValueError(
            "no empty orbitals were found to accept electron density; a larger "
            "basis set is needed for an E(2) analysis"
        )

    diagonal = np.einsum("ij,ij->j", coefficients, fock @ coefficients)
    donors = coefficients[:, donor_indices]
    acceptors = coefficients[:, acceptor_indices]
    donor_energy = diagonal[donor_indices]
    acceptor_energy = diagonal[acceptor_indices]

    # The block between the two sets is the coupling.  Both sets are orthonormal
    # and they are orthogonal to each other, so this element is the interaction
    # and not partly an overlap of the two spaces.
    coupling = donors.T @ fock @ acceptors
    gap = acceptor_energy[None, :] - donor_energy[:, None]

    # E(2) = -n_i |F_ij|^2 / (eps_j - eps_i).  Only pairs with the acceptor
    # above the donor are included: the opposite ordering would describe
    # density flowing uphill, which the second-order series does not contain.
    uphill = gap <= 0.0
    safe_gap = np.where(uphill, np.inf, gap)
    donor_occupancy = np.clip(occupancies[donor_indices], 0.0, 2.0)
    energy = -donor_occupancy[:, None] * coupling ** 2 / safe_gap
    energy = np.where(uphill, 0.0, energy)

    # Every pair contributes to the total, including those too weak to list.
    total = float(energy.sum())

    energy_kcal = energy * HARTREE_TO_KCAL
    flat_order = np.argsort(np.abs(energy_kcal).ravel())[::-1]
    interactions = []
    for flat in flat_order:
        donor_local, acceptor_local = divmod(int(flat), energy.shape[1])
        value = float(energy[donor_local, acceptor_local])
        if abs(float(energy_kcal[donor_local, acceptor_local])) < threshold_kcal:
            break
        if len(interactions) >= max_interactions:
            break
        donor_global = donor_indices[donor_local]
        acceptor_global = acceptor_indices[acceptor_local]
        interactions.append(
            {
                "donor": donor_global,
                "acceptor": acceptor_global,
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

    return {
        "ok": True,
        "kind": orbitals["kind"],
        "donorCount": len(donor_indices),
        "acceptorCount": len(acceptor_indices),
        "totalStabilization": round(total, 10),
        "totalStabilizationKcal": round(total * HARTREE_TO_KCAL, 6),
        "interactionCount": len(interactions),
        "thresholdKcal": threshold_kcal,
        "interactions": interactions,
        "orbitals": [
            {
                "index": i,
                "label": labels[i],
                "type": types[i],
                "occupancy": round(float(occupancies[i]), 6),
                "energy": round(float(diagonal[i]), 8),
            }
            for i in range(len(types))
        ],
        "analysisMethod": (
            f"second-order perturbation energies (E(2)) from {orbitals['kind']} "
            f"Lewis orbitals (JANPA 2.02 port)"
        ),
    }
