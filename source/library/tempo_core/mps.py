"""Complex MPS utilities in plain numpy.

A matrix-product state is a list of rank-3 arrays ``A[j]`` with shape
``(chi_left, d_phys, chi_right)``; the boundary dimensions are 1.
Compression uses SVD sweeps with a relative singular-value threshold and an
optional bond-dimension cap.
"""
import numpy as np
from scipy.linalg import svd as _scipy_svd


def _svd(matrix):
    """SVD with a gesvd fallback when LAPACK gesdd fails to converge."""
    try:
        return np.linalg.svd(matrix, full_matrices = False)
    except np.linalg.LinAlgError:
        return _scipy_svd(matrix, full_matrices = False,
                          lapack_driver = "gesvd", check_finite = False)


def svd_truncate(matrix, eps = 0.0, chi_max = None):
    """SVD with relative threshold and cap; returns U, S, Vh, discarded."""
    U, S, Vh = _svd(matrix)
    if S.size == 0:
        return U, S, Vh, 0.0
    keep = S > eps * S[0]
    if chi_max is not None:
        keep = keep & (np.arange(S.size) < int(chi_max))
    k = max(1, int(np.sum(keep)))
    # singular values are sorted descending, so the first k survive
    discarded = float(np.sum(S[k:] ** 2))
    return U[:, :k], S[:k], Vh[:k, :], discarded


def compress(tensors, eps = 1e-8, chi_max = None, sweeps = 2):
    """Compress an MPS with alternating SVD sweeps.

    The two sweeps (left-to-right then right-to-left) are repeated ``sweeps``
    times; each pass moves the orthogonality centre across the chain and
    discards below-threshold singular values at every bond.  Returns the new
    list and the total discarded squared weight.
    """
    A = [np.asarray(t, dtype = np.complex128) for t in tensors]
    L = len(A)
    discarded = 0.0
    if L == 0:
        return A, discarded
    for _ in range(max(1, int(sweeps))):
        # left to right
        for j in range(L - 1):
            l, d, r = A[j].shape
            mat = A[j].reshape(l * d, r)
            U, S, Vh, disc = svd_truncate(mat, eps = eps, chi_max = chi_max)
            discarded += disc
            k = U.shape[1]
            A[j] = U.reshape(l, d, k)
            rest = (S[:, None] * Vh)
            A[j + 1] = np.tensordot(rest, A[j + 1], axes = (1, 0))
        # right to left
        for j in range(L - 1, 0, -1):
            l, d, r = A[j].shape
            # SVD on (l, d*r) splits the left bond of site j
            mat = A[j].reshape(l, d * r)
            U, S, Vh, disc = svd_truncate(mat, eps = eps, chi_max = chi_max)
            discarded += disc
            k = U.shape[1]
            A[j] = Vh.reshape(k, d, r)
            left = (U * S[None, :])             # (l, k)
            A[j - 1] = np.tensordot(A[j - 1], left, axes = (2, 0))
    return A, discarded


def reduced_at_last(tensors):
    """Contract every site except the last with the all-ones vector.

    Returns the physical vector of the last site, shape ``(d_phys,)``.
    """
    v = np.ones(1, dtype = np.complex128)
    for A in tensors[:-1]:
        v = np.einsum("l,lsr->r", v, A)
    last = tensors[-1]                       # (chi, d_phys, 1)
    return np.einsum("l,ls->s", v, last[:, :, 0])


def drop_first(tensors):
    """Sum out the first physical index and absorb the vector into site 1."""
    if len(tensors) <= 1:
        raise ValueError("cannot drop the first site of a length-1 MPS")
    first = tensors[0]                       # (1, d, chi)
    v = np.sum(first[0], axis = 0)             # sum over physical index
    second = tensors[1]
    new_second = np.einsum("l,lsr->sr", v, second)
    return [new_second[None, :, :]] + tensors[2:]


def max_bond(tensors):
    return max((A.shape[0] for A in tensors), default = 1)
