from __future__ import annotations

import numpy as np
from scipy import sparse


def regular_axis_projection(nr, nz, m):
    """Orthonormal Galerkin basis enforcing Er+i*m*Ephi=0 in the first cell.

    For |m|=1 the omitted helicity is O(r**2) in a smooth Cartesian vector
    field. This is a leading-order axis closure, not a full staggered scheme.
    Both components have the same r quadrature weight, so the projection
    preserves the weighted-adjoint energy identity.
    """
    if abs(int(m)) != 1:
        return None
    n = int(nr)*int(nz)
    full = np.arange(3*n)
    keep = ~((full >= n) & (full < n+nz))
    retained = full[keep]
    columns = np.arange(len(retained))
    values = np.ones(len(retained), complex)
    values[:nz] = 1/np.sqrt(2)
    return sparse.csr_matrix((np.concatenate((values, np.full(nz, 1j*m/np.sqrt(2)))),
                              (np.concatenate((retained, n+np.arange(nz))),
                               np.concatenate((columns, np.arange(nz))))),
                             shape=(3*n, 3*n-nz))


def forward_difference(n: int, h: float, order: int = 1) -> sparse.csr_matrix:
    if n < 3 or h <= 0:
        raise ValueError("Invalid difference grid")
    if order not in (1, 2):
        raise ValueError("Derivative order must be 1 or 2")
    if order == 2:
        # Second-order interior stencil; the final active row closes with a
        # first-order difference. The dual remains the negative transpose.
        rows = np.repeat(np.arange(n-2), 3)
        cols = np.column_stack((np.arange(n-2), np.arange(1,n-1), np.arange(2,n))).ravel()
        values = np.tile(np.array([-1.5, 2., -.5])/h, n-2)
        return sparse.csr_matrix((np.r_[values, -1/h, 1/h],
                                  (np.r_[rows,n-2,n-2],np.r_[cols,n-2,n-1])),shape=(n,n))
    rows = np.repeat(np.arange(n - 1), 2)
    cols = np.column_stack((np.arange(n - 1), np.arange(1, n))).ravel()
    vals = np.tile(np.array([-1.0 / h, 1.0 / h]), n - 1)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))


def derivative_pair(n: int, h: float, stretch: np.ndarray, order: int = 1):
    stretch = np.asarray(stretch, dtype=np.complex128)
    if stretch.shape != (n,) or not np.all(np.isfinite(stretch)) or np.any(stretch == 0):
        raise ValueError("Invalid complex coordinate stretch")
    base = forward_difference(n, h, order=order)
    scale = sparse.diags(1.0 / stretch, format="csr")
    return (scale @ base).tocsr(), (-base.T @ scale).tocsr()


def cylindrical_curl(dr, dz, r: np.ndarray, m: int) -> sparse.csr_matrix:
    nr = len(r)
    n = dr.shape[0]
    if n % nr or dz.shape != (n, n):
        raise ValueError("Inconsistent cylindrical grid operators")
    nz = n // nr
    radius = np.repeat(np.asarray(r, dtype=float), nz)
    R = sparse.diags(radius, format="csr")
    Rinv = sparse.diags(1.0 / radius, format="csr")
    M = (1j * int(m)) * Rinv
    zero = sparse.csr_matrix((n, n), dtype=complex)
    return sparse.bmat(
        [[zero, -dz, M], [dz, zero, -dr], [-M, Rinv @ dr @ R, zero]],
        format="csr",
    )


def cylindrical_curl_pair(r, dr, dz, sr, sz, m, radial_order=1, axial_order=1):
    nr = len(r)
    nz = len(sz)
    drp0, drm0 = derivative_pair(nr, dr, sr, order=radial_order)
    dzp0, dzm0 = derivative_pair(nz, dz, sz, order=axial_order)
    ir = sparse.eye(nr, format="csr")
    iz = sparse.eye(nz, format="csr")
    cp = cylindrical_curl(
        sparse.kron(drp0, iz, format="csr"),
        sparse.kron(ir, dzp0, format="csr"), r, m,
    )
    cm = cylindrical_curl(
        sparse.kron(drm0, iz, format="csr"),
        sparse.kron(ir, dzm0, format="csr"), r, m,
    )
    return cp, cm


def radial_curl_polynomial(r, dr, stretch, m, radial_order=1):
    nr = len(r)
    drp, drm = derivative_pair(nr, dr, stretch, order=radial_order)
    zero = sparse.csr_matrix((nr, nr), dtype=complex)
    eye = sparse.eye(nr, format="csr", dtype=complex)
    rdiag = sparse.diags(r, format="csr")
    rinv = sparse.diags(1.0 / r, format="csr")
    az = (1j * int(m)) * rinv
    cp0 = sparse.bmat(
        [[zero, zero, az], [zero, zero, -drp], [-az, rinv @ drp @ rdiag, zero]], format="csr"
    )
    cm0 = sparse.bmat(
        [[zero, zero, az], [zero, zero, -drm], [-az, rinv @ drm @ rdiag, zero]], format="csr"
    )
    c1 = sparse.bmat(
        [[zero, 1j * eye, zero], [-1j * eye, zero, zero], [zero, zero, zero]], format="csr"
    )
    return cp0, cm0, c1


def radial_grid_oscillation(fields, pml_cells=0):
    arrays = [np.asarray(a, dtype=np.complex128) for a in fields]
    scale = max(float(np.max(abs(a))) for a in arrays)
    if not np.isfinite(scale) or scale == 0:
        return float('inf')
    arrays = [a/scale for a in arrays]
    end = len(arrays[0]) - int(pml_cells)
    if end < 6:
        raise ValueError("Insufficient physical radial cells")
    numerator = 0.0
    denominator = 0.0
    for arr in arrays:
        y = arr[:end]
        delta2 = y[2:] - 2.0 * y[1:-1] + y[:-2]
        numerator += float(np.vdot(delta2, delta2).real)
        denominator += float(np.vdot(y[1:-1], y[1:-1]).real)
    if denominator <= 1e-280:
        return float('inf')
    return float(np.sqrt(numerator / denominator) / 4.0)
