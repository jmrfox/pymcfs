"""SPD normal-equation solvers for MCFS geometry contraction."""
from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    from sksparse.cholmod import cho_factor as _cholmod_cho_factor
except ImportError:  # optional SuiteSparse CHOLMOD via scikit-sparse
    _cholmod_cho_factor = None

SpdBackend = Literal["cholmod", "superlu", "spsolve"]

_cholmod_failure_warned = False


def _warn_cholmod_failed(exc: BaseException) -> None:
    """Warn once per process that CHOLMOD failed and SuperLU is used instead."""
    global _cholmod_failure_warned
    if _cholmod_failure_warned:
        return
    _cholmod_failure_warned = True
    warnings.warn(
        f"CHOLMOD solve failed ({type(exc).__name__}: {exc}); falling back to "
        "SciPy SuperLU, which is slower on large meshes. Pass use_cholmod=False "
        "to silence this.",
        RuntimeWarning,
        stacklevel=3,
    )


def cholmod_available() -> bool:
    """Return True if scikit-sparse CHOLMOD is importable."""
    return _cholmod_cho_factor is not None


def resolve_use_cholmod(use_cholmod: bool | None) -> bool:
    """Resolve driver ``use_cholmod``: None means use CHOLMOD when available.

    Parameters
    ----------
    use_cholmod :
        True → require CHOLMOD; False → force SuperLU path; None → auto.

    Returns
    -------
    bool
        Whether the CHOLMOD path should be used.

    Raises
    ------
    ImportError
        If ``use_cholmod`` is True but scikit-sparse CHOLMOD is not importable.
    """
    if use_cholmod is False:
        return False
    if use_cholmod is True:
        if not cholmod_available():
            raise ImportError(
                "use_cholmod=True requires scikit-sparse (pip/conda install "
                "pymcfs[cholmod] or scikit-sparse with SuiteSparse)"
            )
        return True
    return cholmod_available()


def solve_spd_ata(
    AtA: sp.spmatrix,
    At_rhs: np.ndarray,
    *,
    use_cholmod: bool = False,
) -> tuple[np.ndarray, SpdBackend]:
    """Solve ``AtA X = At_rhs`` for a 3-column RHS.

    Prefers CHOLMOD when ``use_cholmod`` is True, then SciPy SuperLU
    (``factorized``), then ``spsolve`` as a last resort.

    Parameters
    ----------
    AtA :
        SPD normal-equation matrix.
    At_rhs : (n, 3) float
        Right-hand side columns.
    use_cholmod :
        Attempt CHOLMOD first when True and the library is available.

    Returns
    -------
    X : (n, 3) float ndarray
    backend : {\"cholmod\", \"superlu\", \"spsolve\"}
        Solver that produced ``X``.

    Raises
    ------
    ValueError
        If ``At_rhs`` is not shape ``(n, 3)``.
    """
    AtA = AtA.tocsc()
    At_rhs = np.asarray(At_rhs, dtype=float)
    if At_rhs.ndim != 2 or At_rhs.shape[1] != 3:
        raise ValueError(f"At_rhs must have shape (n, 3); got {At_rhs.shape}")
    n = AtA.shape[0]
    X = np.empty((n, 3), dtype=float)

    if use_cholmod and _cholmod_cho_factor is not None:
        try:
            factor = _cholmod_cho_factor(AtA)
            for c in range(3):
                X[:, c] = np.asarray(
                    factor.solve(np.asarray(At_rhs[:, c : c + 1], dtype=float))
                ).ravel()
            return X, "cholmod"
        except Exception as exc:
            _warn_cholmod_failed(exc)

    try:
        solver = spla.factorized(AtA)
        for c in range(3):
            X[:, c] = solver(np.asarray(At_rhs[:, c]).ravel())
        return X, "superlu"
    except Exception:
        for c in range(3):
            X[:, c] = spla.spsolve(AtA, np.asarray(At_rhs[:, c]).ravel())
        return X, "spsolve"
