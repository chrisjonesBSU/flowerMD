"""Per-chain conformational quantities of linear chains.

`unwrap_positions` applies image flags. Each other function takes particle
positions (n, 3), a list of chains (particle indices in contour order, at
least two beads each) and the lengths of an orthorhombic periodic box (3,),
and returns one value per chain. Bonds are taken at their minimum image, so
positions may be wrapped.
"""

import numpy as np


def unwrap_positions(positions, images, box_lengths):
    """Positions moved out of the box by their periodic image flags.

    Parameters
    ----------
    positions : numpy.ndarray (n, 3)
    images : numpy.ndarray (n, 3) of int
    box_lengths : array-like (3,)

    Returns
    -------
    numpy.ndarray (n, 3)
    """
    return np.asarray(positions, dtype=float) + np.asarray(images) * np.asarray(
        box_lengths, dtype=float
    )


def bond_vectors(positions, chains, box_lengths):
    """Minimum-image bond vectors of all chains, concatenated in order.

    Returns
    -------
    vectors : numpy.ndarray (n_bonds, 3)
    chain_index : numpy.ndarray (n_bonds,)
        Chain of each bond.
    """
    positions = np.asarray(positions, dtype=float)
    L = np.asarray(box_lengths, dtype=float)
    first = np.concatenate([c[:-1] for c in chains])
    second = np.concatenate([c[1:] for c in chains])
    d = positions[second] - positions[first]
    d -= L * np.round(d / L)
    index = np.repeat(np.arange(len(chains)), [len(c) - 1 for c in chains])
    return d, index


def _per_chain_sum(values, index, n_chains):
    return np.bincount(index, values, n_chains)


def contour_lengths(positions, chains, box_lengths):
    """Sum of bond lengths of each chain (the primitive path length in PPA)."""
    d, index = bond_vectors(positions, chains, box_lengths)
    return _per_chain_sum(np.linalg.norm(d, axis=1), index, len(chains))


def end_to_end_sq(positions, chains, box_lengths):
    """Squared end-to-end distance of each chain."""
    d, index = bond_vectors(positions, chains, box_lengths)
    re = np.stack(
        [_per_chain_sum(d[:, k], index, len(chains)) for k in range(3)],
        axis=1,
    )
    return (re**2).sum(1)


def radius_of_gyration_sq(positions, chains, box_lengths):
    """Squared radius of gyration of each chain, unwrapped along its bonds."""
    d, _ = bond_vectors(positions, chains, box_lengths)
    out = np.empty(len(chains))
    start = 0
    for i, c in enumerate(chains):
        steps = d[start : start + len(c) - 1]
        start += len(c) - 1
        xyz = np.concatenate([np.zeros((1, 3)), np.cumsum(steps, axis=0)])
        out[i] = ((xyz - xyz.mean(0)) ** 2).sum(1).mean()
    return out


def bond_length_stats(positions, chains, box_lengths):
    """Mean, standard deviation and maximum of each chain's bond lengths.

    Returns
    -------
    mean, std, max : numpy.ndarray (n_chains,)
    """
    d, index = bond_vectors(positions, chains, box_lengths)
    length = np.linalg.norm(d, axis=1)
    n = np.array([len(c) - 1 for c in chains])
    mean = _per_chain_sum(length, index, len(chains)) / n
    square = _per_chain_sum(length**2, index, len(chains)) / n
    std = np.sqrt(np.clip(square - mean**2, 0, None))
    offsets = np.concatenate([[0], np.cumsum(n)[:-1]])
    return mean, std, np.maximum.reduceat(length, offsets)


def entanglement_length(contour_lengths, end_to_end_sq, n_bonds, estimator):
    """Entanglement length in bonds from primitive path lengths.

    Parameters
    ----------
    contour_lengths, end_to_end_sq : numpy.ndarray (n_chains,)
        Primitive path length and squared end-to-end distance per chain.
    n_bonds : float
        Mean number of bonds per chain.
    estimator : str
        "classical": (N - 1) <Re^2> / <Lpp>^2 (Everaers et al. 2004).
        "modified": (N - 1) / (<Lpp^2> / <Re^2> - 1), the M-coil
        estimator of Hoy, Foteinopoulou & Kroeger, PRE 80, 031803 (2009).

    Returns
    -------
    float

    Raises
    ------
    ValueError
        For an unknown estimator.
    """
    lpp = np.asarray(contour_lengths)
    re2 = np.mean(end_to_end_sq)
    if estimator == "classical":
        return float(n_bonds * re2 / lpp.mean() ** 2)
    if estimator == "modified":
        return float(n_bonds / ((lpp**2).mean() / re2 - 1))
    raise ValueError(f"Unknown estimator {estimator!r}.")
