"""Evidence core: one model for bulk samples, cell states and 0/1 detections, for any design and any number of tested coefficients.

A node is a cell state (or an average over states) seen in several donors. For every gene of a node

* counts are Poisson around a rate that varies from donor to donor by a log-normal factor of unknown variance;
* the size of the effect, measured in the gene's own donor standard deviations, and the donor variance, given the gene's
  abundance, follow two distributions that are learned from all genes by maximum likelihood;
* the evidence of the gene is what a repeat of the experiment is expected to show: the posterior mean of effect^2 / variance.

Evidence adds up over cell states. Its null law is known gene by gene (no effect, the gene's own variance); averaged over genes
it turns evidence into a p-value: the share of unaffected genes that would show as much. States of the same donors share noise; how much
is measured on the donors' residuals, gene by gene through the donor part of the variance.
"""
from __future__ import annotations

import ctypes
from functools import partial
import math

import numpy as np
from scipy import sparse, special
from scipy.sparse import csgraph

# Quadrature grids. They resolve integrals over a gene's unknown donor variance and effect size; denser grids give the same results.
LOG_VAR = np.linspace(math.log(1e-5), math.log(6.0), 20)  # centres of the bells of which the distribution of the log donor variance is made
WIDTH = 0.75 * (LOG_VAR[1] - LOG_VAR[0])  # their width
RANGE = LOG_VAR[0] - 3.0 * WIDTH, LOG_VAR[-1] + 3.0 * WIDTH  # holds all of them: variances up to 30
POINTS = 25  # donor variances at which the likelihood of every gene is known
EFFECT_SD = np.r_[0.0, 0.05 * 2.0 ** np.arange(14)]
EVEN = 29
EFFECTS = np.r_[1e-3, np.arange(1, EVEN + 1) * 0.2, 6.0 * 2.0 ** (np.arange(14) / 4.0)]  # evenly spaced, then each 2^(1/4) times the last
BINS = 120
ZMAX = 37.0  # beyond it, probabilities leave the range of numbers
NOISE = np.r_[np.arange(0.0, 6.0, 0.15), np.geomspace(6.0, ZMAX, 26)]
RADII = np.r_[0.01, np.arange(0.15, 10.0, 0.15), np.geomspace(10.0, ZMAX, 24)]
ZFINE = np.linspace(0.0, ZMAX, 1541)
WINDOWS = 2.0 ** -np.arange(1, 6)  # how much of all genes informs a gene's donor variance: all alike, or a triangle as wide at half height; the data choose
LN2 = math.log(2.0)

_TYPES = {"float64": ctypes.c_double, "float32": ctypes.c_float, "int64": ctypes.c_int64, "int8": ctypes.c_int8, "uint8": ctypes.c_uint8, "int32": ctypes.c_int32}
_D, _F, _I, _B, _U, _L = (ctypes.POINTER(t) for t in _TYPES.values())


def _ptr(a):
    """Address of an array for the compiled core, which reads arrays row by row."""
    if a is None:
        return None
    if not a.flags.c_contiguous:
        raise ValueError("The compiled core reads arrays row by row; this one is stored another way.")
    return a.ctypes.data_as(ctypes.POINTER(_TYPES[a.dtype.name]))


def configure(lib):
    """Declare the native kernels."""
    i64, i, f64, at = ctypes.c_int64, ctypes.c_int, ctypes.c_double, ctypes.c_void_p
    source = [at, i, i64, _I, _I, _D]  # counts: values, bytes of one, values per row, rows and columns used, copies per molecule of every row
    for name, args in {
        "law_pair_free_c": [at],
        "law_pair_order_c": [at, i, i, i, _D, _I, _U, _D],
        "law_pair_cr2_c": [i, i64, i, i, at, _I] + [_D] * 6 + [_U],
        "law_close_c": [at],
        "law_shift_c": [at, _D, _D],
        "law_look_c": [at, f64, f64, f64, i, _D, i64, _D, _D],
        "law_fit_c": [at, _D, _D, _D, _B, _I, _I, i64, f64, _D],
        "law_offsets_c": [at, _D, _D],
        "law_apart_c": [at, _D, _D, f64],
        "law_scores_c": [at, _D, i, _D, _D, _D, _D],
        "law_odds_c": [at, i, _D, i, _D, i64, f64, _D],
        "law_lone_c": [at, _D, i, _D, _D, _D, _D],
        "law_totals_c": [i64, i64, *source, _D, _D, _D],
        "law_pairs_line_c": [i64, i64, *source] + [_D] * 9,
        "law_excess_c": [i64, i64, *source] + [_D] * 8,
        "law_average_c": [i64, i64, *source] + [_D] * 4 + [_I, _I, i64, _D, _D, _D],
        "law_estimable_c": [i64, i64, i, i, _D, _D, _U],
        "law_noise_c": [i, i64, i64] + [ctypes.POINTER(at)] * 3 + [_D, _D],
        "law_zero_c": [i64, i, i] + [_D] * 5 + [f64, f64, _D],
        "law_effects_c": [i64, i, i, i] + [_D] * 6 + [f64, _D, _D],
        "law_medians_c": [i64, i64, _D, _D, i, _D],
        "law_per_donor_begin_c": [i64, i64, _D, _D, _D, _D, _D],
        "law_evidence_c": [i64, i, i, i, i, i, i] + [_D] * 8 + [f64, f64, _D, _I, _D, _D, i, f64, _D, i, _D, _D, _D, _D, _F, _F, _F, _D],
        "law_pool_c": [i64, i, i64, _F, _F, _D, _D],
        "law_sum_own_c": [i, i64, _I, i, i, i, _F, _U, _D, _D, _D, i, f64, _D, _D, _I, i64, _D, _D],
        "law_cr2_c": [i, i64, i, i, _D, _D, _D, _D, _D, _D, _D, _D, _D, _D, _U],
        "law_pursue_c": [i64, i, _D, _L, i, i, _D, i, i, _I, _L, _D],
        "law_gaps_c": [i64, i, _D, _L, i, i, _I, _L, _D],
        "law_between_c": [i64, i, _D, _D, _L, i, _D, _D],
        "law_ratios_c": [i64, i, _D, _D],
        "law_sides_c": [i64, _I, _I, i64, _I, at, at, i, i, i, _U, _D],
        "law_place_c": [i64, _I, _I, i64, _I, at, at, i, i, _D, i, _D, _L, _D, _D],
        "law_nearby_c": [i64, i, _D, i, _I, i64, _D],
        "law_strays_c": [i, i, i64, i64, _I, at, i, _U, _D, _D],
        "law_destinations_c": [i, i, i64, i64, _I, at, i, _U, _D, _I, _D, _D],
        "law_cloud_c": [i64, i, _D, _I, _D, _D],
        "law_turn_c": [i64, i, i, _D, _I, _D, _D, _D],
    }.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, None
    for name, args, back in (
        ("law_pair_table_c", [i, i64, *source] + [_D] * 4 + [_I], at),
        ("law_pair_open_c", [at, i, i64, i, i, _I] + [_D] * 5, at),
        ("law_open_c", [i64, i64, i, i, *source, i64] + [_D] * 8 + [_I], at),
        ("law_table_c", [at, i, i, i, f64, f64, f64, f64, f64] + [_D] * 5, i64),
        ("law_shapes_c", [i64, i, i, _D, _D, _I, _D, f64, i, _I, i, _D, f64, _D, _D], i),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, back


def _lib(backend):
    if backend == "numpy":
        return None
    from ._backends import _load_cpp_lib
    lib = _load_cpp_lib()
    return lib if lib is not None and hasattr(lib, "law_open_c") else None


def _even(a):
    """Digits beyond 2^-40 dropped: next to 6144 that is the last digit of a double."""
    return (np.asarray(a, dtype=np.float64) + 6144.0) - 6144.0


def _even_counts(a):
    """The same relative to each value: 40 of the 53 bits are kept."""
    return ((np.ascontiguousarray(a, dtype=np.float64).view(np.int64) + 4096) & ~8191).view(np.float64)


class Counts:
    """Counts of some donors and genes, left where they were added up: rows and columns of an array, every row divided by its copies per molecule."""

    def __init__(self, source, rows=None, cols=None, per=None):
        source = np.asarray(source)
        self.source = source if source.dtype.name in ("uint8", "uint16", "uint32", "float64") and source.flags.c_contiguous else np.ascontiguousarray(source, dtype=np.float64)
        self.rows, self.cols = (np.arange(n) if a is None else np.ascontiguousarray(a, dtype=np.int64) for a, n in ((rows, source.shape[0]), (cols, source.shape[1])))
        self.per = np.ones(len(self.rows)) if per is None else np.ascontiguousarray(per, dtype=np.float64)
        self.shape = len(self.rows), len(self.cols)

    def dense(self):
        return _even_counts(self.source[np.ix_(self.rows, self.cols)].astype(np.float64) / self.per[:, None])

    def take(self, cols):
        return Counts(self.source, self.rows, self.cols[cols], self.per)

    def native(self):
        return self.source.ctypes.data_as(ctypes.c_void_p), self.source.itemsize, self.source.shape[1], _ptr(self.rows), _ptr(self.cols), _ptr(self.per)

    def totals(self, lib):
        """Of every gene: sum, sum of squares, and a sum that tells which donors have the counts."""
        D, G = self.shape
        if lib is not None:
            out = np.empty(G), np.empty(G), np.empty(G)
            lib.law_totals_c(D, G, *self.native(), *map(_ptr, out))
            return out
        C = self.dense()
        return C.sum(axis=0), (C * C).sum(axis=0), np.sqrt(np.arange(2.0, D + 2.0)) @ C


class _PairTable:
    """Finite-exposure molecule pairs, in canonical gene and donor order."""

    @classmethod
    def make(cls, st, k, rows, genes, copies, lib):
        c = Counts(st["C"][k], rows, genes, copies[rows])
        y2, yl = st["squares"](k)
        z, curvature = _cell_line(st, k, rows)
        entries = np.zeros(1, dtype=np.int64)
        obj = cls()
        obj.lib, obj.shape = lib, c.shape
        obj.address = lib.law_pair_table_c(*c.shape, *c.native(), _ptr(y2), _ptr(yl), _ptr(z), _ptr(curvature), _ptr(entries))
        if entries[0] < 0:
            return None  # the dense layout requires less storage
        if not obj.address:
            raise MemoryError("Could not reserve memory for the molecule-pair table.")
        obj.complete = entries[0] == c.shape[0] * c.shape[1]
        return obj

    def __del__(self):
        if getattr(self, "address", None):
            self.lib.law_pair_free_c(self.address)

    def prepare(self, X, q):
        D, G = self.shape
        self.turn = np.lexsort((*np.round(X, 9).T, np.zeros(D)))
        inv = np.empty(D, dtype=np.int64)
        inv[self.turn] = np.arange(D)
        u = np.ascontiguousarray(X / np.linalg.norm(X, axis=0))
        ok = np.empty(G, dtype=np.uint8)
        self.moments = np.empty((3, G))
        self.lib.law_pair_order_c(self.address, D, X.shape[1], q, _ptr(u), _ptr(inv), _ptr(ok), _ptr(self.moments))
        return np.flatnonzero(ok)

    def totals(self, lib):
        return self.moments

    def open(self, X, q, order):
        D, G = self.shape
        self.at = order
        Q = np.ascontiguousarray(np.linalg.pinv(X))
        # If each possible sum on the 2^-40 grid fits in 53 bits, its
        # arithmetic is exact in any order. Otherwise repeat the dense sum.
        grid = np.ldexp(X, 40)
        exact = D * np.max(np.abs(grid)) <= 2.0 ** 53 and np.array_equal(grid, np.rint(grid))
        live = None if exact else np.zeros((D, G))
        self.sums = np.zeros((len(order), X.shape[1]))
        self.n = np.empty(len(order))
        node = self.lib.law_pair_open_c(self.address, D, len(order), X.shape[1], q, _ptr(order), _ptr(X), _ptr(Q), _ptr(self.sums), _ptr(live), _ptr(self.n))
        if not node:
            raise MemoryError("Could not reserve memory for fitting molecule pairs.")
        if live is not None:
            try:
                self.sums = (X.T @ live)[:, order].T
            except BaseException:
                self.lib.law_close_c(node)
                raise
        return node

    def typical(self, coef, X):
        if self.complete:
            return coef @ X.mean(axis=0)
        return np.einsum("gi,ig->g", coef, self.sums.T) / self.n


# ---------------------------------------------------------------------------
# Fits of all genes of a node. Their state (coefficients, donor effects, most likely donor variance) is kept from call to call: every fit starts from the last.
# Results are in the order of `order`. Two versions: native, and the same steps in NumPy.
# ---------------------------------------------------------------------------
class Fits:
    def __init__(self, C, LL, X, q, off, wt, pc, order, lib):
        self.lib, self.shape, self.p, self.q, self.top = lib, (C.shape[0], len(order)), X.shape[1], q, None
        if isinstance(C, _PairTable):
            self.pairs = C  # the node borrows its observations
            self.node = C.open(X, q, order)
            return
        pair = pc if isinstance(pc, tuple) else (None, None)
        self.node = lib.law_open_c(
            *self.shape, self.p, q, *C.native(), C.shape[1], _ptr(LL), _ptr(X), _ptr(np.ascontiguousarray(np.linalg.pinv(X))), _ptr(off), _ptr(wt), _ptr(None if isinstance(pc, tuple) else pc), *map(_ptr, pair), _ptr(order))
        if not self.node:
            raise MemoryError("Isocline could not reserve memory for the fits of one cell state.")

    def close(self):
        if self.node:
            self.lib.law_close_c(self.node)
            self.node = None

    __del__ = close

    def shift(self, m, zero=None):
        """Sizes of the donors change by the factor exp(m); zero: what this takes from the tested coefficients."""
        self.lib.law_shift_c(self.node, _ptr(np.ascontiguousarray(m)), _ptr(None if zero is None else np.ascontiguousarray(zero)))

    def look(self, grid, every=1):
        """A first look: log likelihood of the genes (every `every`-th eight of them; 0 for others) at some log donor variances, near enough to learn from all genes."""
        x, A = np.empty(self.shape[1]), np.zeros((self.shape[1], len(grid)))
        self.lib.law_look_c(self.node, FIRST, *RANGE, len(grid), _ptr(grid), every, _ptr(x), _ptr(A))
        return A

    def fit(self, E):
        """Coefficients and the variance of the tested ones at one donor variance per gene."""
        coef, var = np.empty((self.shape[1], self.p)), np.empty(self.shape[1])
        self.lib.law_fit_c(self.node, _ptr(E), _ptr(coef), _ptr(var), None, None, None, 0, 0.0, None)
        return coef, var

    def residuals(self, E, order, unit, samples, wide):
        """Standardised donor effects in steps of 1/16, gene order[g] (row) x sample unit[d] (column); and the largest factor by which the variance of the contrast would grow if one
        donor's effect had variance `wide` more, as far as its residual could not show it."""
        coef, var, lone = np.empty((self.shape[1], self.p)), np.empty(self.shape[1]), np.empty(self.shape[1])
        R = np.zeros((self.shape[1], samples), dtype=np.int8)
        self.lib.law_fit_c(self.node, _ptr(E), _ptr(coef), _ptr(var), _ptr(R), _ptr(np.ascontiguousarray(order, dtype=np.int64)), _ptr(np.ascontiguousarray(unit, dtype=np.int64)), samples, float(wide), _ptr(lone))
        return R, lone

    def offsets(self, E):
        """Median over genes of what every donor's log count differs by from its rate without donor effect, weighted by information."""
        m = np.empty(self.shape[0])
        self.lib.law_offsets_c(self.node, _ptr(E), _ptr(m))
        return m

    def apart(self, E, X, tol):
        """A gene that holds much of the information of a donor sets the donor's size, and then looks steady. So every gene is measured against the sizes that the other genes give: what a
        median changes by without the gene, less what the design X takes up (weighted by donor information), is added to the gene's log exposures. Below tol it is left out."""
        self.lib.law_apart_c(self.node, _ptr(E), _ptr(np.ascontiguousarray(X)), tol)

    def scores(self, E):
        """Where "no change" lies seen from every gene. One step away from it, the tested coefficients held at zero, the others at their best: what it does to the tested ones is their score over its
        information. If nothing changes its mean is zero and its variance the one returned, however few the molecules; an estimate from counts of 0 and 1 has neither. How far a gene is from the
        zero: twice the log likelihood it costs. The square of a score would take one molecule where a tenth was expected for a large effect."""
        b, v, far = np.empty((self.shape[1], self.q)), np.empty(self.shape[1]), np.empty(self.shape[1])
        first = self.top is None
        if first:
            self.top = np.empty(self.shape[1])  # log likelihood of every gene at its best, wherever the zero is
        self.lib.law_scores_c(self.node, _ptr(E), first, _ptr(self.top), _ptr(b), _ptr(v), _ptr(far))
        return b, v, far

    def table(self):
        """The marginal likelihood of every gene as a function of its donor variance, at POINTS points over the range where it matters: log variances; log likelihood, all
        coefficients integrated out, plus the log weight of a point; signed root of the likelihood ratio in units of the coefficient; coefficient (0 if several are
        tested together); variance."""
        free, out = self.shape[0] - self.p, [np.empty((self.shape[1], POINTS)) for _ in range(5)]
        self.again = self.lib.law_table_c(self.node, _nodes(free), EVERY, POINTS, *RANGE, *_steps(free), ROUGH, *map(_ptr, out))
        return out

    def odds(self, E, sizes, every):
        """How often single donors are far off, by size: learned from all donors of every `every`-th eight genes, each given the others, at donor variances E (some x genes) to average over."""
        out = np.empty(len(sizes))
        self.lib.law_odds_c(self.node, len(E), _ptr(np.ascontiguousarray(E)), len(sizes), _ptr(sizes), every, 1e-6, _ptr(out))
        return out

    def lone(self, E, sizes, odds):
        weight, grow = (np.empty((self.shape[1], len(sizes))) for _ in range(2))
        self.lib.law_lone_c(self.node, _ptr(E), len(sizes), _ptr(sizes), _ptr(odds), _ptr(weight), _ptr(grow))
        return weight, grow


FIRST = -2.0  # log donor variance from which the first look starts
EVERY = 2  # likelihood fits, with and without what is tested, at every second node
ROUGH = 0.2  # what the last terms of a polynomial may still change: log likelihood, or standard deviations of the coefficient


def _nodes(free):
    """Donor variances at which a gene is fitted; a polynomial through them gives the rest. The fewer donors, the longer the range."""
    return 13 if free < 20 else 9


def _steps(free):
    """Lengths over which a posterior of the log donor variance and the bells of its distribution vary."""
    return 1.15 * math.sqrt(2.0 / max(free, 1)), WIDTH / 1.5


class _FitsNumpy:
    def __init__(self, C, LL, X, q, off, wt, pc, order, lib=None):
        self.shape, self.X, self.p, self.q, self.top = (C.shape[0], len(order)), X, X.shape[1], q, None
        take = lambda a, fill: np.full(self.shape, fill) if a is None else _even(np.log1p(np.outer(a[0], a[1][order])) if isinstance(a, tuple) else a[:, order])
        self.C, self.l, self.wt, self.pc = C.take(order).dense(), LL[:, None] + take(off, 0.0), take(wt, 1.0), take(pc, 0.0)
        self.be = (np.linalg.pinv(X) @ (np.log(self.C + 0.5) - self.l)).T
        self.u, self.x = np.zeros(self.shape), np.full(self.shape[1], FIRST)

    def close(self):
        pass

    def shift(self, m, zero=None):
        self.l = self.l + m[:, None]
        if zero is not None:
            self.be[:, -self.q:] -= zero

    def _begin(self, ph, p, be):
        """Donor effects near their mode."""
        m = np.exp(np.minimum(self.l + self.X[:, :p] @ be[:, :p].T, 40.0))
        return ph * m / (1.0 + ph * m) * np.log((self.C + 0.5) / (m + 0.5))

    def _score(self, g, ph, p, be, u, firth):
        """Rates, information, score, inverse of its Cholesky factor, leverage and Newton step of the genes g."""
        X, C, wt = self.X[:, :p], self.C[:, g], self.wt[:, g]
        e = np.minimum(self.l[:, g] + u + X @ be[:, :p].T, 40.0)
        m = np.exp(e)
        v = 1.0 / (1.0 + ph * m)
        w = wt * v * m * (1.0 + 0.5 * ph * v ** 3 * np.maximum(1.0 - ph * m, 0.0))
        s = wt * v * (C - m + m * u - 0.5 * ph * m * v)
        A, L = np.einsum("di,dg,dj->gij", X, w, X), np.zeros((len(g), p, p))
        for i in range(p):
            for j in range(i + 1):
                r = A[:, i, j] + (np.maximum(1e-10, 1e-12 * A[:, i, i]) if i == j else 0.0) - np.sum(L[:, i, :j] * L[:, j, :j], axis=1)
                L[:, i, j] = np.where(r > 1e-12, np.sqrt(np.maximum(r, 1e-12)), 1e-6) if i == j else r / L[:, j, j]
        F = np.linalg.solve(L, np.broadcast_to(np.eye(p), L.shape))
        h = np.sum(np.einsum("gij,dj->gdi", F, X) ** 2, axis=2).T * w
        step = np.einsum("gki,gkj,gj->gi", F, F, (s + (0.5 * h * v * v if firth else 0.0)).T @ X)
        t = X @ step.T
        du = v * (ph * (C - m - m * t) - u)
        big = np.max(np.where(wt > 0.0, np.maximum(np.abs(t), np.abs(du)), 0.0), axis=0)
        gain = np.sum(wt * (du ** 2 / ph + (t + du) ** 2 * m), axis=0)
        return e, m, v, w, F, h, step, du, big, gain

    def _run(self, E, p, be, u, firth, maxit, tol):
        """Joint Newton steps for coefficients be and donor effects u, both updated in place; every gene stops on its own: the corrected fit when a step changes no log rate by tol,
        the likelihood fit when a step adds less than tol to twice the log likelihood. Returns the log likelihood where the last step leads (up to second order, with what the step does
        to the spread of the donor effects around their mode) and the inverse Cholesky factor of the information."""
        G = self.shape[1]
        ll, out, live, back, was = np.zeros(G), np.zeros((G, p, p)), np.arange(G), np.zeros((G, p)), np.zeros(G)
        for it in range(maxit):
            ph, b, a = E[None, live] + self.pc[:, live], be[live], u[:, live]
            e, m, v, w, F, h, step, du, big, gain = self._score(live, ph, p, b, a, firth)
            f = np.where(big <= 1.5, 1.0, 1.5 / np.maximum(big, 1e-300))
            f = np.where((np.sum(step * back[live], axis=1) < 0.0) & (2.0 * big > was[live]), 0.5, 1.0) * f  # to and fro without getting smaller: meet in the middle
            back[live], was[live] = step, big
            stop = ((big if firth else gain) < tol) | (it == maxit - 1)
            t, C = self.X[:, :p] @ step.T + du, self.C[:, live]
            now = np.sum(self.wt[:, live] * (C * e - m - 0.5 * (a ** 2 / ph - np.log(v)) + (C - m) * t - a * du / ph - 0.5 * (du ** 2 / ph + m * t ** 2 + (1.0 - v) * t * (1.0 + 0.5 * v * t))), axis=0)
            ll[live[stop]], out[live[stop]] = now[stop], F[stop]
            b[:, :p] += f[:, None] * step
            be[live], u[:, live] = b, a + f * du
            live = live[~stop]
            if live.size == 0:
                break
        return ll, out

    def _var(self, F):
        return np.exp(2.0 / self.q * np.sum(np.log(np.diagonal(F, axis1=1, axis2=2)[:, -self.q:]), axis=1))

    def _locate(self, tol):
        """Most likely log donor variance of every gene, by joint steps of coefficients, donor effects and log variance until none is larger than tol, and what tells where its
        likelihood lies."""
        G, (low, high) = self.shape[1], RANGE
        S1, fr, one, live = np.zeros(G), np.zeros(G), np.zeros(G), np.arange(G)
        for it in range(25):
            E = np.exp(self.x[live])
            ph, u, wt = E[None] + self.pc[:, live], self.u[:, live], self.wt[:, live]
            _, m, v, w, _, h, step, du, big, _ = self._score(live, ph, self.p, self.be[live], u, True)
            f = np.where(big > 1.5, 1.5 / np.maximum(big, 1.5), 1.0)
            u = u + f * du
            self.be[live] += f[:, None] * step
            self.u[:, live] = u
            r, h = E * m * v, np.minimum(h, 1.0)
            a = np.sum(wt * (E * (u / ph) ** 2 - r * (1.0 - h) - r * v * u) - h * v * v * E * (u / ph), axis=0)
            S1[live], fr[live], one[live] = a, np.sum(wt * r * (1.0 - h), axis=0), np.sum(wt * (1.0 - h), axis=0)
            s = np.clip(self.x[live] + np.clip(a / np.maximum(np.sum(wt * r * r * (1.0 - h), axis=0), 1e-300), -2.5, 2.5), low, high) - self.x[live]
            go = np.maximum(np.abs(s), big) >= tol
            if it < 24:
                self.x[live[go]] += s[go]
            live = live[go]
            if live.size == 0:
                break
        t = np.clip(np.log(np.exp(np.clip(-(self.l + self.u + self.X @ self.be.T), -40.0, 690.0)) + self.pc), low, high + 1.0)
        on, tot = self.wt > 0.0, np.maximum(self.wt.sum(axis=0), 1e-300)
        free = np.maximum(on.sum(axis=0) - self.p, 1.0)
        q, E, mean = np.clip(fr / np.maximum(one, 1e-300), 1e-12, 1.0 - 1e-9), np.exp(self.x), np.sum(self.wt * t, axis=0) / tot
        s = E * (1.0 - q) / q
        sd = np.sqrt(np.maximum(np.sum(self.wt * t * t, axis=0) / tot - mean ** 2, 0.0))
        return {"s": s, "S": (E + s) * np.maximum(1.0 + S1 / (q * free), 1e-3), "free": free, "some": np.clip((on & (self.C > 0.0)).sum(axis=0) - self.p, 1.0, free), "values": np.exp(mean[:, None] + sd[:, None] * FOUR)}

    def look(self, grid, every=1):
        self.u, self.x = self._begin(math.exp(FIRST) + self.pc, self.p, self.be), np.full(self.shape[1], FIRST)
        r = self._locate(0.1)
        t = np.exp(grid)[None] + r["s"][:, None]
        return np.where((np.arange(self.shape[1]) // 8 % every == 0)[:, None], -0.5 * r["free"][:, None] * (np.log(t) + r["S"][:, None] / t), 0.0)

    def fit(self, E):
        F = self._run(E, self.p, self.be, self.u, True, 100, 1e-6)[1]
        return self.be.copy(), self._var(F)

    def _state(self, E):
        """At a finished fit: rates, information, leverage, and the squared weight of a donor's score in what is tested, in units of its information."""
        ph = E[None] + self.pc
        _, m, _, w, F, h, *_ = self._score(np.arange(self.shape[1]), ph, self.p, self.be, self.u, True)
        return ph, m, w, h, np.sum(np.einsum("gij,dj->gdi", F, self.X)[:, :, -self.q:] ** 2, axis=2).T

    def residuals(self, E, order, unit, samples, wide):
        self.fit(E)
        ph, m, w, h, own = self._state(E)
        r = np.where(self.wt > 0.0, self.u / ph / np.sqrt(np.maximum(m / (1.0 + ph * m), 1e-300)), 0.0)
        R = np.zeros((self.shape[1], samples), dtype=np.int8)
        R[np.ix_(order, unit)] = np.rint(np.clip(16.0 * r, -127.0, 127.0)).T
        return R, np.max(w * w * own * wide / (1.0 + wide * np.where(1.0 - h > 1e-6, w * (1.0 - h), 0.0)), axis=0)

    def offsets(self, E):
        e = np.minimum(self.l + self.X @ self.be.T, 40.0)
        m, on = np.exp(e), self.C > 0.0
        return weighted_medians(np.where(on, np.log(np.where(on, self.C, 1.0)) - e, 0.0), np.where(on, self.wt * m / (1.0 + (E[None] + self.pc) * m), 0.0), None)

    def apart(self, E, X, tol):
        e = np.minimum(self.l + self.X @ self.be.T, 40.0)
        m, T, all_ = np.exp(e), np.zeros(self.shape), np.zeros(self.shape[0])
        for d in range(self.shape[0]):
            j = np.flatnonzero(self.C[d] > 0.0)
            y, w = np.log(self.C[d, j]) - e[d, j], self.wt[d, j] * m[d, j] / (1.0 + (E[j] + self.pc[d, j]) * m[d, j])
            all_[d] = w.sum()
            by, last = np.argsort(y, kind="stable"), len(j) - 1
            if last < 1:
                continue
            j, y, w = j[by], y[by], w[by]
            mid, c, k = weighted_median(y, w), np.cumsum(w), np.arange(last + 1)
            light = 2.0 * min(w[(y >= mid - tol) & (y < mid)].sum(), w[(y > mid) & (y <= mid + tol)].sum())
            if w.max() <= light:
                continue  # no gene can move it by more

            def first(at, side):  # the first value, this one left out, up to which the weight reaches `at` (or exceeds it)
                i = np.searchsorted(c, at, side)
                i = np.where(i >= k, np.maximum(np.searchsorted(c, at + w, side), k + 1), i)
                return y[np.where(i > last, np.where(k < last, last, last - 1), i)]

            half = 0.5 * (c[-1] - w)
            T[d, j] = np.where((half > 0.0) & (w > light), 0.5 * (first(half * (1.0 - 1e-12), "left") + first(half * (1.0 + 1e-12), "right")) - mid, 0.0)
        half = np.sqrt(all_)[:, None]
        Q = np.linalg.qr(half * X)[0]
        T -= X @ np.linalg.lstsq(half * X, Q @ (Q.T @ (half * T)), rcond=None)[0]
        self.l = self.l + np.where(np.max(np.abs(T), axis=0) > tol, T, 0.0)

    def scores(self, E):
        ph, be = E[None] + self.pc, self.be.copy()
        if self.top is None:
            self.top = self._run(E, self.p, self.be.copy(), self.u.copy(), False, 100, 1e-6)[0]
        be[:, -self.q:] = 0.0
        u = self._begin(ph, self.p - self.q, be)
        ll = self._run(E, self.p - self.q, be, u, False, 100, 1e-6)[0]
        _, _, _, _, F, _, step, *_ = self._score(np.arange(self.shape[1]), ph, self.p, be, u, False)
        return step[:, -self.q:], self._var(F), np.maximum(2.0 * (self.top - ll), 0.0)

    def _ends(self, r, nats=22.0):
        """Where -(free / 2) (y + S exp(-y)), y = log(E + s), lies within `nats` of its top."""
        low, high = RANGE
        a, b = np.log(math.exp(low) + r["s"]), np.log(math.exp(high) + r["s"])
        t = np.clip(np.log(r["S"]), a, b)
        k = r["S"] * np.exp(-t)
        z, go = 2.0 * nats / r["some"] + 1.0, np.ones(len(t), dtype=bool)
        for _ in range(30):
            step = np.where(go, (z + k * (np.exp(-z) - 1.0) - 2.0 * nats / r["some"]) / np.maximum(1.0 - k * np.exp(-z), 1e-9), 0.0)
            z, go = z - step, go & (np.abs(step) >= 1e-6)
        hi = np.where(t + z >= b, high, np.log(np.maximum(np.exp(t + z) - r["s"], math.exp(low))))
        z, go = np.ones(len(t)), np.ones(len(t), dtype=bool)
        for _ in range(60):
            new = np.where(go, np.log((2.0 * nats / r["free"] + z) / k + 1.0), z)
            z, go = new, go & (np.abs(new - z) >= 1e-6)
        return np.where((t <= a) | (t - z <= a), low, np.log(np.maximum(np.exp(t - z) - r["s"], math.exp(low)))), hi

    def table(self):
        (D, G), p, (low, high) = self.shape, self.p, RANGE
        N, (fine, flat) = _nodes(D - p), _steps(D - p)
        r = self._locate(0.25)
        lo, hi = self._ends(r)
        out, todo, whole = [np.empty((G, POINTS)) for _ in range(5)], np.arange(G), self.__dict__.copy()
        for _ in range(3):  # N points, or twice as many, for genes whose polynomial does not follow the likelihood
            coarse = []
            for turn in range(10):
                for name in ("C", "l", "wt", "pc"):
                    setattr(self, name, whole[name][:, todo])
                self.shape, v4, a, z = (D, todo.size), r["values"][todo], lo[todo], hi[todo]
                x, ll, b, v, root, ends = self._nodes(N, whole["be"][todo].copy(), v4, a, z)
                # the likelihood goes on beyond an end, or part of the range is empty
                top, at, wide = ll.max(axis=1), np.arange(todo.size), np.maximum(0.5 * (z - a), 0.5)
                full = ll >= (top - 40.0)[:, None]
                first, last = np.maximum(np.argmax(full[:, 1:], axis=1), 0), N - 1 - np.argmax(full[:, -2::-1], axis=1)
                na = np.where(ll[:, 0] > top - 16.0, np.maximum(a - wide, low), np.where(first > 0, x[at, first], a))
                nz = np.where(ll[:, -1] > top - 16.0, np.minimum(z + wide, high), np.where(last < N - 1, x[at, last], z))
                redo = ((na != a) | (nz != z)) & (turn < 9)
                *new, left = _interpolated(x, ll, b, v, root, v4, a, z, ends, fine, flat)
                for o, n in zip(out, new):
                    o[todo[~redo]] = n[~redo]
                lo[todo[redo]], hi[todo[redo]] = na[redo], nz[redo]
                coarse.append(todo[~redo & (left > ROUGH)])
                todo = todo[redo]
                if todo.size == 0:
                    break
            todo, N = np.concatenate(coarse), 2 * N - 1
            if todo.size == 0:
                break
        self.__dict__.update(whole)
        return out

    def _nodes(self, N, be, v4, lo, hi):
        """The three fits at N Chebyshev points between lo and hi: corrected at all of them, likelihood fits with and without the tested columns at every EVERY-th."""
        p, q, G = self.p, self.q, self.shape[1]
        ends = [_coordinate(a[:, None], v4)[:, 0] for a in (lo, hi)]
        x = _positions(0.5 * (ends[0] + ends[1])[:, None] - 0.5 * (ends[1] - ends[0])[:, None] * np.cos(np.pi * np.arange(N) / (N - 1))[None], lo, hi, lambda x: _coordinate(x, v4))
        ll, b, v, root = np.empty((G, N)), np.empty((G, N)), np.empty((G, N)), np.empty((G, (N - 1) // EVERY + 1))
        db = du = nb = nb_ = nu = nu_ = 0.0  # what the likelihood fits differ by from the corrected one
        ahead = lambda k, step: np.minimum((x[:, k] - x[:, k - step]) / np.maximum(x[:, k - step] - x[:, k - 2 * step], 1e-9), 2.0) if k >= 2 * step else np.zeros(G)
        for k in range(N):
            E = np.exp(x[:, k])
            if k == 0:
                u = self._begin(E[None] + self.pc, p, be)
                b_, u_ = be, u
            else:
                f = ahead(k, 1)
                be, b_, u, u_ = be + f[:, None] * (be - b_), be, u + f * (u - u_), u
            be, u = be.copy(), u.copy()
            l, F = self._run(E, p, be, u, True, 60, 1e-2)
            ll[:, k], v[:, k], b[:, k] = l - np.sum(np.log(1.0 / np.diagonal(F, axis1=1, axis2=2)), axis=1), self._var(F), be[:, -1] if q == 1 else 0.0
            if k % EVERY:
                continue
            b1, u1 = (be.copy(), u.copy()) if k == 0 else (be + db, u + du)
            l1 = self._run(E, p, b1, u1, False, 60, 1e-3)[0]
            db, du, l0 = b1 - be, u1 - u, np.zeros(G)
            if p > q:
                if k == 0:
                    b0, u0 = be.copy(), self._begin(E[None] + self.pc, p - q, be)
                else:
                    f = ahead(k, EVERY)
                    nb, nb_, nu, nu_ = nb + f[:, None] * (nb - nb_), nb, nu + f * (nu - nu_), nu
                    b0, u0 = be + nb, u + nu
                l0 = self._run(E, p - q, b0, u0, False, 60, 1e-3)[0]
                nb, nu = b0 - be, u0 - u
                if k == 0:
                    nb_, nu_ = nb, nu
            root[:, k // EVERY] = np.where((q == 1) & (b1[:, -1] < 0.0), -1.0, 1.0) * np.sqrt(np.maximum(2.0 * (l1 - l0), 0.0) * v[:, k]) - b[:, k]
        return x, ll, b, v, root, ends

    def odds(self, E, sizes, every):
        some, L, keep = np.flatnonzero(np.arange(self.shape[1]) // 8 % every == 0), 0.0, (self.be, self.u)
        for v in E:
            self.be, self.u = keep[0].copy(), keep[1].copy()
            self._run(v, self.p, self.be, self.u, True, 100, 1e-3)
            ph, m, w, h, _ = self._state(v)
            h = np.minimum(h, 1.0)
            see, by = (1.0 - h > 1e-6) & (w > 0.0), h / np.maximum(1.0 - h, 1e-12) / np.maximum(w, 1e-300)
            e = self.l + self.X @ self.be.T - np.clip(by * self.wt * (self.C - m), -20.0, 20.0)
            one, u = _marginal(self.C, e, ph + by)
            for j, s in enumerate(sizes):
                ll, u = _marginal(self.C, e, ph + by + s, u)
                more = np.exp(np.where(see, np.clip(ll - one, -300.0, 300.0), 0.0)) / len(E)
                L = L + more[:, :, None] * (np.arange(len(sizes)) == j)
        self.be, self.u = keep
        L = np.maximum(L[:, some].reshape(-1, len(sizes)), 1e-35)
        start = np.r_[1.0 - len(sizes) * 1e-4, np.full(len(sizes), 1e-4)]
        return _most_likely(np.column_stack([np.ones(len(L)), L]), 1e-6, start, 1.0)[1:]

    def lone(self, E, sizes, odds):
        self.fit(E)
        ph, m, w, h, own = self._state(E)
        seen, r, weight, grow = np.where(1.0 - h > 1e-6, w * (1.0 - h), 0.0), self.wt * (self.C - m), [], []
        for s, o in zip(sizes, odds):
            q = 1.0 + s * seen
            by = np.where(w > 0.0, w * w * own * s / q, 0.0)
            like = np.where(seen > 0.0, np.exp(np.minimum(0.5 * (r * r * s / q - np.log(q)), 0.0)), 1.0)
            weight.append(np.sum(np.where(by > 1.0, o * like, 0.0), axis=0))
            grow.append(np.max(np.where(by > 1.0, by, 0.0), axis=0))
        return np.stack(weight, axis=1), np.stack(grow, axis=1)


FOUR = np.array([[-1.3767, -0.3246, 0.3246, 1.3767]])  # four equally likely values that stand for a normal distribution


def _coordinate(x, v4):
    """Coordinate in which the likelihood of a gene is smooth: mean of log(E + s) over four values s that stand for its donors' counting variances."""
    return np.mean(np.log(np.exp(x)[:, :, None] + v4[:, None, :]), axis=2)


def _positions(goal, lo, hi, at):
    """Where the rising function `at` takes the values `goal`, between lo and hi."""
    a, b = np.broadcast_to(lo[:, None], goal.shape).copy(), np.broadcast_to(hi[:, None], goal.shape).copy()
    for _ in range(60):
        m = 0.5 * (a + b)
        up = at(m) > goal
        a, b = np.where(up, a, m), np.where(up, m, b)
    m = 0.5 * (a + b)
    m[:, 0], m[:, -1] = lo, hi
    return m


def _interpolated(x, ll, b, v, root, v4, lo, hi, ends, fine, flat):
    """Values at POINTS points, evenly spaced in coordinate / fine + log variance / flat, of the polynomials through the fits at the nodes; and how much their last two terms still
    change: log likelihood, or root of the likelihood ratio in standard deviations at the top."""
    at = lambda x: _coordinate(x, v4) / fine + x / flat
    first, last = (at(a[:, None]) for a in (lo, hi))
    new = _positions(first + (last - first) * np.linspace(0.0, 1.0, POINTS)[None], lo, hi, at)
    y, ex = _coordinate(new, v4), np.exp(new)[:, :, None]
    mid, half = 0.5 * (ends[0] + ends[1])[:, None], 0.5 * (ends[1] - ends[0])[:, None]
    t = np.clip((y - mid) / np.maximum(half, 1e-300), -1.0, 1.0)

    def terms(F):
        n = F.shape[1]
        return np.linalg.solve(np.polynomial.chebyshev.chebvander(-np.cos(np.pi * np.arange(n) / (n - 1)), n - 1), F.T).T

    through = lambda c: np.einsum("gkn,gn->gk", np.polynomial.chebyshev.chebvander(t, c.shape[1] - 1), c)
    slope, N = np.mean(ex / (ex + v4[:, None, :]), axis=2), ll.shape[1]
    cl, cr, coef = terms(ll), terms(root), through(terms(b))
    left = np.maximum(np.sum(np.abs(cl[:, -2:]), axis=1), np.sum(np.abs(cr[:, -2:]), axis=1) / np.sqrt(v[np.arange(len(v)), np.argmax(ll, axis=1)]))
    lv = through(terms(np.log(v) - (mid - np.cos(np.pi * np.arange(N) / (N - 1))[None] * half)))
    return new, through(cl) - np.log(slope / fine + 1.0 / flat), through(cr) + coef, coef, np.exp(lv + y), left


def _marginal(c, e, f, u=None):
    """Log likelihood of counts c with log rate e plus a normal effect of variance f, integrated out by Laplace's method (constants left out), and the effect at the mode; u: where to start."""
    m0 = np.exp(np.clip(e, -700.0, 40.0))
    u, live = f * m0 / (1.0 + f * m0) * np.log((c + 0.5) / (m0 + 0.5)) if u is None else u, 1.0
    for _ in range(40):
        m = m0 * np.exp(np.clip(u, -40.0, 40.0))
        s = live * np.clip((u - f * (c - m)) / (1.0 + f * m), -3.0, 3.0)
        u = u - s
        live = np.where(np.abs(s) > 1e-2, live, 0.0)
        if not np.any(live):
            break
    m = m0 * np.exp(np.clip(u, -40.0, 40.0))
    return c * (e + u) - m - 0.5 * (u * u / f + np.log1p(f * m)), u


# ---------------------------------------------------------------------------
# What genes have in common
# ---------------------------------------------------------------------------
def neighbours(like):
    """Genes in bins of equal rank by the property `like`, None: all in one (genes with the same value share a bin), and for every window the weight of a gene of
    any bin for every other bin: first all genes alike, then triangles that span a part of all genes at half height, reflected at both ends. Returns the order of
    the genes, the bin of every gene in that order, and the weights."""
    if like is None:
        return None, np.zeros(1, dtype=np.int64), np.ones((1, 1, 1))
    G, like = len(like), np.round(like, 10)
    order = np.argsort(like, kind="stable")
    first = np.r_[0, np.flatnonzero(np.diff(like[order])) + 1, G]
    rank = np.repeat(0.5 * (first[1:] + first[:-1]), np.diff(first))  # middle rank of the genes with the same value
    _, b = np.unique(np.minimum((rank * (BINS / G)).astype(np.int64), BINS - 1), return_inverse=True)
    at = np.bincount(b, weights=rank) / np.bincount(b)
    W = [np.ones((len(at), len(at)))]
    for width in WINDOWS * G:
        W.append(sum(np.maximum(1.0 - np.abs(d) / width, 0.0) for d in (at[:, None] - at[None], at[:, None] + at[None], 2.0 * G - at[:, None] - at[None])))
    return order, b.ravel().astype(np.int64), np.ascontiguousarray(W)


def _step(p, R, H, weight, extra):
    """One Newton step for the log of the shares p, none changing by more than a factor e^2 at once or falling below what the extra genes give it; and the log likelihood it
    should gain, infinite if it was cut short. R, H: sums over genes of total weight `weight` of posterior shares and their products."""
    n, total = len(p), weight + len(p) * extra
    grad = R + extra - total * p
    y = np.linalg.solve(H + np.eye(n) * extra, grad)
    big = np.max(np.abs(y))
    p = np.maximum(p * np.exp(y * min(1.0, 2.0 / max(big, 1e-300))), extra / total)
    return p / p.sum(), np.inf if big > 2.0 else 0.5 * grad @ y


def _most_likely(L, tol, start=None, extra=None):
    """Shares of n kinds that make genes most likely. L: genes x kinds, likelihoods. `extra` more genes of every kind (None: one gene, shared evenly among all) make the problem
    strictly concave: it has one solution. Newton steps from the shares `start` or, after five rounds of EM, from even ones, until one should gain less than tol of
    log likelihood."""
    (G, n), p = L.shape, start
    extra = 1.0 / n if extra is None else extra
    if start is None:
        p = np.full(n, 1.0 / n)
        for _ in range(5):
            p = (np.sum(L * p / (L @ p)[:, None], axis=0) + extra) / (G + n * extra)
    for _ in range(200):
        r = L * p / (L @ p)[:, None]
        p, gain = _step(p, r.sum(axis=0), r.T @ r, G, extra)
        if gain < tol:
            break
    return p


def _expected(A, x, rho):
    w = np.exp(A - A.max(axis=1, keepdims=True)) * rho
    return (w * x).sum(axis=1) / w.sum(axis=1)


def _shapes(A, x, like, lib, tol=1e-6):
    """Distribution of the log donor variance of every gene, as shares of bells (LOG_VAR, WIDTH), learned from genes near it in the property `like` (None: from all
    alike): from what donors of one arm differ by (A, log likelihood of every gene at its points x, all coefficients integrated out), so genes that change do not
    look variable. How near: windows count by how well they predict every bin of genes from the genes around it, its own left out. Returns the learned density at
    every gene's points, the window that counts most, and the expected log donor variance.

    Bins next to each other want nearly the same shares: sums over the genes of every bin, taken at one point, give the shares of one bin after the other by one
    Newton step from there. A step that gains g over genes of total weight t leaves about g^2 / t to gain: where that is more than `left`, the sums are taken anew
    where the step led."""
    (G, K), J = A.shape, len(LOG_VAR)
    order, b, W = neighbours(like)
    if like is None:
        order, b = np.arange(G), np.zeros(G, dtype=np.int64)
    B, rho = W.shape[1], np.empty((G, K))
    if lib is not None:
        x, mean = np.ascontiguousarray(x), np.empty(G)
        window = lib.law_shapes_c(G, K, J, _ptr(A), _ptr(x), _ptr(order), _ptr(LOG_VAR), WIDTH, B, _ptr(b), len(W), _ptr(W), tol, _ptr(rho), _ptr(mean))
        return rho, window, mean
    given, A, x = (A, x), A[order], x[order]
    H = np.exp(-0.5 * ((x[:, None, :] - LOG_VAR[None, :, None]) / WIDTH) ** 2)
    L = np.maximum(np.einsum("gk,gjk->gj", np.exp(A - A.max(axis=1, keepdims=True)), H), 1e-35)
    common = _most_likely(L, tol)
    if len(W) == 1:
        rho[order] = np.einsum("j,gjk->gk", common, H)
        return rho, 0, _expected(*given, rho)
    first, size, parts = np.searchsorted(b, np.arange(B + 1)), np.bincount(b, minlength=B), (B + 7) // 8

    def learn(v, own, point, row, left):
        """Shares of every bin, and where every part of eight bins was last expanded."""
        V, out, point = W[v], np.empty((B, J)), point.copy()
        for part in range(parts):
            if part % row:
                point[part] = point[part - 1]
            m, hi, R, S = point[part], min(8 * part + 8, B), np.zeros((B, J)), np.zeros((B, J, J))
            known = False
            for c in range(8 * part, hi):
                a = V[c].copy()
                if not own:
                    a[c] = 0.0
                weight, out[c] = a @ size, m
                for _ in range(200):
                    if not known:
                        for i in np.flatnonzero(np.any(V[c:hi] > 0.0, axis=0)):
                            r = L[first[i]:first[i + 1]] * m
                            r /= r.sum(axis=1, keepdims=True)
                            R[i], S[i] = r.sum(axis=0), r.T @ r
                    known = True
                    if weight <= 0.0:
                        out[c] = m
                        break
                    out[c], gain = _step(m, a @ R, np.einsum("i,ijk->jk", a, S), weight, weight / (J * G))
                    if gain * gain <= left * weight:
                        break
                    m, known = out[c].copy(), False
            point[part] = m
        return out, point

    start, score, points = np.tile(common, (parts, 1)), np.empty(len(W)), []
    for v in range(len(W)):  # from the widest window on
        p, point = learn(v, False, points[-1] if v > 1 else start, 4 if v == 1 else 1, 2e-4)
        points.append(point)
        score[v] = np.log(np.sum(L * p[b], axis=1)).sum()
    weight = np.exp(score - score.max())
    use = np.flatnonzero(weight >= 1e-3)
    rho[order] = np.einsum("gj,gjk->gk", (sum(weight[v] * learn(v, True, points[v], 1, 2e-7)[0] for v in use) / weight[use].sum())[b], H)
    return rho, int(np.argmax(score)), _expected(*given, rho)


def _zero(b, var, far, E, s2, lib):
    """Zero of a contrast: the most likely centre of the effects b (genes x coefficients), var their variance, if they are normal around it with variances s2 in units of the donor variance and
    unknown shares, reached uphill from 0. far: how far every gene is from 0 (see Fits.scores); from there distances change as those of normal numbers. Where many genes do not change,
    they decide; where all change a little, all do."""
    small, c = 1e-4 * math.sqrt(np.median(var)), np.zeros(b.shape[1])
    if lib is not None:
        b = np.ascontiguousarray(b)
        lib.law_zero_c(*b.shape, len(s2), _ptr(b), _ptr(var), _ptr(far), _ptr(E), _ptr(s2), 1e-2, small, _ptr(c))
        return c
    t, pi = var[:, None] + s2[None] * E[:, None], None
    for _ in range(200):
        d = b - c
        L = -0.5 * (np.maximum(far * var + np.sum(c * (c - 2.0 * b), axis=1), 0.0)[:, None] / t + b.shape[1] * np.log(t))
        L = np.maximum(np.exp(L - L.max(axis=1, keepdims=True)), 1e-35)
        pi = _most_likely(L, 1e-2, pi)
        if len(pi) > 1 and pi[0] < 0.5:
            rest = float(pi[1:].sum())
            pi = pi.copy()
            pi[0] = 0.5
            pi[1:] = pi[1:] * (0.5 / rest) if rest > 0.0 else 0.5 / (len(pi) - 1)
        r = L * pi / (L @ pi)[:, None]
        one, two = np.sum(r / t, axis=1)[:, None], np.sum(r / t ** 2, axis=1)[:, None]
        step = np.sum(one * d, axis=0) / np.maximum(np.sum(one - (two - one ** 2) * d * d, axis=0), 0.1 * one.sum())  # Newton; at most ten times the step of EM
        c = c + step
        if np.max(np.abs(step)) < small:
            break
    return c

def _effects(A, bt, v, x, rho, s2, q, lib, tol=1e-6):
    """Shares of the effect sizes (variance s2 in units of the donor variance) under which all genes are most likely, given the density rho of the log donor variance
    at every gene's points x. bt, v: observed effect and its variance there. Returns the shares and the log likelihood."""
    if lib is not None:
        pi, ll = np.empty(len(s2)), np.empty(1)
        lib.law_effects_c(*A.shape, len(s2), q, _ptr(A), _ptr(bt), _ptr(v), _ptr(x), _ptr(s2), _ptr(rho), tol, _ptr(pi), _ptr(ll))
        return pi, float(ll[0])
    w, t = np.exp(A - A.max(axis=1, keepdims=True)) * rho, v[:, None, :] + s2[None, :, None] * np.exp(x)[:, None, :]
    l = -0.5 * (bt[:, None, :] ** 2 / t + q * np.log(t))
    shift = np.max(np.where(w[:, None, :] > 0.0, l, -np.inf), axis=(1, 2))
    shift = np.where(np.isfinite(shift), shift, 0.0)
    L = np.einsum("gk,gmk->gm", w, np.exp(np.maximum(np.minimum(l - shift[:, None, None], 0.0), -700.0)))
    best = np.maximum(L.max(axis=1), 1e-300)
    L = np.maximum(L / best[:, None], 1e-35)
    pi = _most_likely(L, tol)
    return pi, float(np.log(L @ pi).sum() + np.log(best).sum() + shift.sum())


def noise_tail(dims, sizes, df=None):
    """P(|noise| > size) for standard normal (df is None/inf) or Student-t / F(dims, df) noise in `dims` dimensions."""
    if df is not None and np.isfinite(df) and df < 1e5:
        z2 = np.asarray(sizes, dtype=np.float64) ** 2
        return np.ascontiguousarray(np.maximum(special.betainc(0.5 * df, 0.5 * dims, df / (df + z2)), 1e-320))
    z2 = 0.5 * np.asarray(sizes, dtype=np.float64) ** 2
    return np.ascontiguousarray(np.maximum(special.erfc(np.sqrt(z2)) if dims == 1 else special.gammaincc(0.5 * dims, z2), 1e-320))


def _tail_at(tab, z):
    z_arr = np.asarray(z, dtype=np.float64)
    nz = len(tab)
    x = np.maximum(z_arr, 0.0) * ((nz - 1) / ZMAX)
    xc = np.minimum(x, nz - 1.000001)
    i = xc.astype(int)
    out = tab[i] + (xc - i) * (tab[i + 1] - tab[i])
    t_end = float(tab[-1])
    if t_end > 1e-250 and nz >= 3 and float(tab[-2]) > t_end:
        over = x >= (nz - 1)
        if np.any(over):
            slope = math.log(float(tab[-2]) / t_end) / math.log((nz - 1) / (nz - 2))
            out = np.where(over, np.maximum(1e-300, t_end * np.power(np.maximum(z_arr / ZMAX, 1.0), -slope)), out)
    return out


def _inv_tail_at(tab, p):
    p_arr = np.asarray(p, dtype=np.float64)
    out = np.interp(p_arr, tab[::-1], ZFINE[::-1])
    t_end = float(tab[-1])
    nz = len(tab)
    if t_end > 1e-250 and nz >= 3 and float(tab[-2]) > t_end:
        under = p_arr < t_end
        if np.any(under):
            slope = math.log(float(tab[-2]) / t_end) / math.log((nz - 1) / (nz - 2))
            out = np.where(under, ZMAX * np.power(t_end / np.maximum(p_arr, 1e-300), 1.0 / slope), out)
    return out


def _excess2(m, s2, delta):
    s = np.sqrt(np.maximum(s2, 1e-300))
    out = 0.0
    for a in (m - delta, -m - delta):
        z = a / s
        out = out + (a * a + s2) * special.ndtr(z) + a * s * np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return np.where(s2 > 0.0, out, np.maximum(np.abs(m) - delta, 0.0) ** 2)


def _evidence(A, bt, b, v, x2, s2, q, pi, rho, c0, delta, tail, lib, odd, order, ref_tail=None):
    """Evidence and null probability at the observed effects and along a grid of effects; root evidence at given noise sizes; posterior summaries. odd: (genes x sizes) probability that a
    donor is off without showing it, and the factor by which that adds to the variance of the contrast. order: row of every gene in what is returned."""
    (G, K), M, J, Z = A.shape, len(s2), len(EFFECTS), len(NOISE)
    e0, p0, E, lP, rE, summ = np.empty(G), np.empty(G), *(np.empty((G, n), dtype=np.float32) for n in (J, J, Z)), np.empty((G, 7))
    cal_t = (ref_tail is not None) and (ref_tail is not tail)
    rt = tail if not cal_t else np.ascontiguousarray(ref_tail, dtype=np.float64)
    if lib is not None:
        lib.law_evidence_c(G, K, M, q, J, EVEN, Z, _ptr(A), _ptr(bt), _ptr(b), _ptr(v), _ptr(x2), _ptr(s2), _ptr(pi), _ptr(rho), float(c0), float(delta), _ptr(EFFECTS), _ptr(order),
                           _ptr(tail), _ptr(rt) if cal_t else None, len(ZFINE), ZMAX, _ptr(NOISE), 0 if odd is None else odd[0].shape[1], *(map(_ptr, odd) if odd is not None else (None, None)), _ptr(e0), _ptr(p0), _ptr(E), _ptr(lP), _ptr(rE), _ptr(summ))
        return e0, p0, E, lP, rE, summ
    w = np.exp(A - A.max(axis=1, keepdims=True)) * rho
    w /= w.sum(axis=1, keepdims=True)
    mean = (w * v).sum(axis=1)
    x = delta + np.sqrt(mean)[:, None] * EFFECTS[None]
    w, t2 = np.where(w < 1e-12, 0.0, w), np.exp(x2)
    share = np.minimum(t2 * c0 / v, 1.0)
    widths = s2[None, :, None] * t2[:, None, :]
    it = 1.0 / (v[:, None, :] + widths)
    la = widths * it
    base = w[:, None, :] * pi[None, :, None] * it ** (0.5 * q)
    isd = 1.0 / np.sqrt(v)

    def null(z):
        a = np.abs(z)
        if delta <= 0.0:
            p = (w * _tail_at(tail, a * isd)).sum(axis=1)
        else:
            one = lambda z: np.where(z >= 0, 0.5, -0.5) * _tail_at(tail, np.abs(z)) + (z < 0)
            p = (w * (one((a - delta) * isd) + one((a + delta) * isd))).sum(axis=1)
        if odd is None:
            return p
        off, far = odd[0].sum(axis=1), np.maximum(np.abs((w * z).sum(axis=1)) - delta, 0.0)[:, None] / np.sqrt(mean[:, None] * (1.0 + odd[1]))
        o = (odd[0] * _tail_at(tail, np.minimum(far, ZMAX))).sum(axis=1)
        return np.where(off < 1.0, (1.0 - off) * p + o, o / np.maximum(off, 1e-300))

    for j in range(-1, J):
        z = bt if j < 0 else np.broadcast_to(x[:, j:j + 1], (G, K))
        le = -0.5 * z[:, None, :] ** 2 * it
        lmx = np.max(np.where(base > 0.0, le, -np.inf), axis=(1, 2), keepdims=True)
        lmx = np.where(np.isfinite(lmx), lmx, 0.0)
        d = base * np.exp(np.maximum(le - lmx, -700.0))
        tot = d.sum(axis=(1, 2))
        gain = la * la * z[:, None, :] ** 2 / v[:, None, :] + q * la if delta <= 0.0 else _excess2(la * z[:, None, :], la * v[:, None, :], delta) / v[:, None, :]
        ev, pv = (d * gain).sum(axis=(1, 2)) / tot, null(z)
        if j >= 0:
            E[:, j], lP[:, j] = ev, np.log(np.maximum(pv, 1e-300))
            continue
        e0, p0 = ev, pv
        neg = np.where(widths > 0, special.ndtr(-la * b[:, None, :] / np.sqrt(np.maximum(la * v[:, None, :], 1e-300))), 0.5)
        zero = np.zeros(G)
        summ = np.stack([(w * b).sum(1), (w * v).sum(1), (w * x2).sum(1), ((d * la).sum(1) * b).sum(1) / tot if q == 1 else zero, (d * neg).sum((1, 2)) / tot if q == 1 else zero,
                         d[:, s2 == 0].sum((1, 2)) / tot, (w * share).sum(1)], axis=1)
    if cal_t:
        zr0 = np.interp(-p0, -tail, ZFINE)
        zq0 = np.interp(-p0, -rt, ZFINE)
        sc0 = np.where(zr0 > 1e-12, np.minimum(zq0 / np.where(zr0 > 1e-12, zr0, 1.0), 1.0), 1.0)
        e0 = e0 * (sc0 * sc0)
        p_grid = np.exp(lP.astype(np.float64))
        zr_g = np.interp(-p_grid, -tail, ZFINE)
        zq_g = np.interp(-p_grid, -rt, ZFINE)
        sc_g = np.where(zr_g > 1e-12, np.minimum(zq_g / np.where(zr_g > 1e-12, zr_g, 1.0), 1.0), 1.0)
        E = (E.astype(np.float64) * (sc_g * sc_g)).astype(np.float32)
    E = np.maximum.accumulate(E, axis=1)
    for g in range(G):
        ze = np.maximum.accumulate(np.interp(-np.exp(lP[g].astype(np.float64)), -rt, ZFINE))
        j = np.clip(np.searchsorted(ze[1:J - 1], NOISE), 0, J - 2)
        d = ze[j + 1] - ze[j]
        re = np.sqrt(E[g])
        rE[g] = re[j] + np.where(d > 1e-9, np.maximum((NOISE - ze[j]) / np.maximum(d, 1e-300), 0.0), 0.0) * (re[j + 1] - re[j])
    back = np.empty(G, dtype=np.int64)
    back[order] = np.arange(G)
    return tuple(a[back] for a in (e0, p0, E, lP, rE, summ))


def _pool(E, lP, T, lib):
    """Mean over genes of P(evidence >= T)."""
    G, J = E.shape
    out = np.zeros(len(T))
    if lib is not None:
        lib.law_pool_c(G, J, len(T), _ptr(E), _ptr(lP), _ptr(T), _ptr(out))
        return out
    for e, l in zip(E.astype(np.float64), lP.astype(np.float64)):
        j = np.minimum(np.searchsorted(e, T), J - 1)
        i = np.maximum(j - 1, 0)
        de = e[j] - e[i]
        r = np.where(j == 0, np.where(e[0] >= T, 0.0, l[0]), l[i] + (T - e[i]) / np.maximum(de, 1e-300) * (l[j] - l[i]))
        r = np.where(e[j] < T, np.where(de < 1e-12, -1e9, l[j] + (l[j] - l[i]) / np.maximum(de, 1e-12) * (T - e[j])), r)
        out += np.exp(np.minimum(np.maximum(r, -746.0), 0.0)) * (r > -745.0)
    return out / G


def _unit(key):
    with np.errstate(over="ignore"):
        z = (key + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return ((z >> np.uint64(11)).astype(np.float64) + 0.5) / 9007199254740992.0


def weighted_medians(Y, W, lib):
    """Weighted median of every row of Y; W: weights of the same shape, or one row for all. Values of weight 0 do not count; a row without weight gives 0."""
    if lib is not None:
        Y, W, out = np.ascontiguousarray(Y), np.ascontiguousarray(W), np.empty(len(Y))
        lib.law_medians_c(*Y.shape, _ptr(Y), _ptr(W), int(W.ndim == 1), _ptr(out))
        return out
    W = np.broadcast_to(W, Y.shape)
    return np.array([weighted_median(y[w > 0], w[w > 0]) if np.any(w > 0) else 0.0 for y, w in zip(Y, W)])


def weighted_median(y, w):
    j = np.argsort(y, kind="stable")
    c = np.cumsum(w[j])
    half, n = 0.5 * c[-1], len(y) - 1
    return 0.5 * float(y[j][min(int(np.searchsorted(c, half * (1 - 1e-12))), n)] + y[j][min(int(np.searchsorted(c, half * (1 + 1e-12), side="right")), n)])


def orthogonal_design(X0, X1, block=None):
    """Same model and same test with orthonormal nuisance columns (block means, if given, included) and tested columns orthogonal to them, scaled to the
    spread of two equal groups. Several tested columns become an orthogonal basis of what the design can estimate of them. Returns the design, the number of
    tested columns, and the factor that takes a single fitted coefficient back to its unit; None if nothing is estimable or no residual is left. Units do not
    matter: every column is centred and scaled before it is compared with others."""
    if len(X1) == 0:
        return None
    X0, X1 = (np.asarray(a, dtype=np.float64).reshape(len(X1), -1) for a in (X0, X1))
    D, q = X1.shape

    def unit(X):
        n = np.max(np.abs(X), axis=0, initial=0.0)
        X = X / np.where(n > 0, n, 1.0)
        return X / np.maximum(np.linalg.norm(X, axis=0), 1e-300), n > 0

    if block is None:
        U, ok = unit(X0)
        one = np.full((D, 1), 1.0 / math.sqrt(D))
        r = one - U[:, ok] @ np.linalg.lstsq(U[:, ok], one, rcond=None)[0] if ok.any() else one
        block = np.zeros(D, dtype=np.int64) if np.linalg.norm(r) < 1e-9 else None  # an intercept is part of the model
    if block is not None:
        _, first, inv, n = np.unique(block, return_index=True, return_inverse=True, return_counts=True)
        inv = inv.ravel()

        def centred(X):
            X = X - X[first[inv]]  # exact, however large the common part
            m = np.zeros((len(n), X.shape[1]))
            np.add.at(m, inv, X)
            return X - (m / n[:, None])[inv]

        size0, size1 = np.max(np.abs(X0), axis=0, initial=0.0), np.max(np.abs(X1), axis=0, initial=0.0)
        Z0, Z1 = centred(X0), centred(X1)
        Z0 = Z0[:, np.max(np.abs(Z0), axis=0, initial=0.0) > 1e-13 * size0]
        Z1 = Z1[:, np.max(np.abs(Z1), axis=0, initial=0.0) > 1e-13 * size1]
        means = np.zeros((D, len(n)))
        means[np.arange(D), inv] = 1.0 / np.sqrt(n[inv])
    else:
        Z0, Z1, means = X0, X1, np.zeros((D, 0))
    U0, ok = unit(Z0)
    U0 = U0[:, ok]
    if U0.shape[1]:
        W, s, _ = np.linalg.svd(U0, full_matrices=False)
        U0 = W[:, s > 1e-9 * s[0]]
    U1, ok = unit(Z1)
    U1, Z1 = U1[:, ok], Z1[:, ok]
    if means.shape[1]:  # rounding left by large common parts
        U0, U1 = U0 - means @ (means.T @ U0), U1 - means @ (means.T @ U1)
    R = U1 - U0 @ (U0.T @ U1)
    R -= U0 @ (U0.T @ R)
    left = np.linalg.norm(R, axis=0)
    R, left, Z1 = R[:, left > 1e-8], left[left > 1e-8], Z1[:, left > 1e-8]
    if R.shape[1] == 0:
        return None
    spread = 0.5 * math.sqrt(D)  # norm of a centred 0/1 column of two equal groups
    if q == 1:
        top = np.max(np.abs(Z1[:, 0]))
        X, back = R / left * spread, spread / (left[0] * np.linalg.norm(Z1[:, 0] / top)) / top
    else:
        W, s, _ = np.linalg.svd(R / left, full_matrices=False)
        W = W[:, s > 1e-8 * s[0]]
        X, back = W * np.where(W[np.argmax(np.abs(W), axis=0), np.arange(W.shape[1])] < 0, -1.0, 1.0) * spread, 1.0
    X = np.ascontiguousarray(np.column_stack([means, U0, X]))
    return (X, W.shape[1] if q > 1 else 1, back) if X.shape[0] > X.shape[1] else None


FAR = 4.0 ** np.arange(-3.0, 4.0)  # how much larger than usual the variance of a donor's effect may, rarely, be


def _odd_donors(fits, A, x, rho, E):
    """One donor's effect in one gene is, rarely, far larger than the gene's donors vary: a gene the donor lacks, say. How often and how far is learned from every donor of every gene, each
    predicted from the others, and one more case of every size. A donor whose effect the residuals show needs nothing: it has raised the variance. One they cannot show
    (alone in its arm, or beside donors with almost no molecules) leaves the possibility open. Leverage decides, not the number of donors. Returns, for every gene and
    size, the probability that a donor is off without showing it, and the factor by which that adds to the variance of the contrast."""
    (D, G), c = fits.shape, np.cumsum(np.exp(A - A.max(axis=1, keepdims=True)) * rho, axis=1)
    at = lambda t: np.exp(x[np.arange(G), np.minimum(np.sum(c < t * c[:, -1:], axis=1), x.shape[1] - 1)])
    odds = fits.odds(np.stack([at(t) for t in (0.15, 0.5, 0.85)]), FAR, max(1, D * G // 2_000_000))  # over what is known of the gene's variance; that many pairs of donor and gene tell enough
    return fits.lone(E, FAR, odds)


def _own_basis(Q):
    """Basis of the span of the orthogonal, equally long columns Q that depends on the span alone: the projections of single donors, each orthogonal to those before."""
    Q, B, size = Q.copy(), np.empty_like(Q), np.linalg.norm(Q[:, :1])
    for j in range(Q.shape[1]):
        n = np.sum(Q * Q, axis=1)
        v = Q @ Q[np.argmax(n > 0.618 * n.max())]
        v /= np.linalg.norm(v)
        Q -= np.outer(v, v @ Q)
        B[:, j] = v * size
    return B



def _smyth_d0(var_excess):
    """Exact inverse of trigamma(d0 / 2) = var_excess via Newton iteration (Smyth 2004, zero magic constants)."""
    if var_excess <= 1e-6:
        return math.inf
    x = max(0.5, (1.0 + math.sqrt(1.0 + 2.0 * var_excess)) / (2.0 * var_excess))
    for _ in range(25):
        f = float(special.polygamma(1, x)) - var_excess
        fp = float(special.polygamma(2, x))
        if abs(fp) < 1e-30:
            break
        dx = f / fp
        x = max(1e-3, x - dx)
        if abs(dx) <= 1e-9 * max(x, 1.0):
            break
    return 2.0 * x


def _eb_cr2_scale(R_g, nu_g, ok_g):
    """Smyth EB moderation of per-gene CR2/model variance ratios using both MAD and exact upper-half chi2 variance."""
    G = R_g.shape[0]
    if not np.any(ok_g):
        return np.ones(G), math.inf
    r_ok = np.maximum(R_g[ok_g], 1e-6)
    nu_ok = nu_g[ok_g]
    med_chi2 = np.log(np.maximum(special.chdtri(nu_ok, 0.5) / nu_ok, 1e-12))
    e_ok = np.log(r_ok) - med_chi2
    log_r0 = float(np.median(e_ok))
    R0 = max(1.0, float(math.exp(log_r0)))
    mad_e = 1.4826 * float(np.median(np.abs(e_ok - log_r0)))
    var_sampling = float(np.median(special.polygamma(1, 0.5 * nu_ok)))
    ve_mad = max(0.0, mad_e * mad_e - var_sampling)
    dev = e_ok - log_r0
    up = dev[dev > 0.0]
    if up.size >= 5:
        nu_med = float(np.median(nu_ok))
        qs = (np.arange(1, 100) + 0.5) / 200.0 + 0.5
        ref_up = np.log(np.maximum(special.chdtri(nu_med, 1.0 - qs) / nu_med, 1e-12)) - math.log(max(float(special.chdtri(nu_med, 0.5) / nu_med), 1e-12))
        ve_up = max(0.0, float(np.mean(up * up)) - float(np.mean(ref_up * ref_up)))
    else:
        ve_up = 0.0
    d0 = _smyth_d0(max(ve_mad, ve_up))
    if not np.isfinite(d0):
        return np.full(G, R0), math.inf
    scale = np.where(ok_g, (d0 * R0 + nu_g * np.maximum(R_g, 1.0)) / (d0 + nu_g), R0)
    return np.clip(scale, 1.0, 1e6), float(d0 + np.median(nu_ok))


def _cluster_cr2_eb(C_mat, LL, X, q, coef, E_vec, off, pc, wt, cluster, lib=None):
    """Bell-McCaffrey cluster-robust CR2 sandwich variance ratio + Satterthwaite df + Smyth EB moderation.

    Uses the exact log-normal-Poisson Laplace score u_hat / phi (so homoscedastic log-normal nulls have R == 1.000
    even at large donor SD = 0.9), exact chi-square median centering, and a one-sided protective floor >= 1.0 so
    discrete sparse Poisson counts never under-estimate Fisher variance.
    """
    D, p = X.shape
    G = len(E_vec)
    if D <= p or G == 0:
        return np.ones(G), math.inf
    cl = np.arange(D, dtype=np.int64) if cluster is None else np.asarray(cluster, dtype=np.int64)
    uniq_cl, inv_cl = np.unique(cl, return_inverse=True)
    C_n = int(uniq_cl.size)
    if C_n <= 1:
        return np.ones(G), math.inf

    if C_n == D and lib is not None and hasattr(lib, 'law_cr2_c'):
        R_g = np.ones(G, dtype=np.float64)
        nu_g = np.full(G, float(max(D - p, 1)), dtype=np.float64)
        ok_u8 = np.zeros(G, dtype=np.uint8)
        LL_c = np.ascontiguousarray(LL, dtype=np.float64)
        X_c = np.ascontiguousarray(X, dtype=np.float64)
        cf_c = np.ascontiguousarray(coef, dtype=np.float64)
        E_c = np.ascontiguousarray(E_vec, dtype=np.float64)
        off_c = None if off is None else np.ascontiguousarray(off, dtype=np.float64)
        pc_c = None if pc is None else np.ascontiguousarray(pc, dtype=np.float64)
        wt_c = None if wt is None else np.ascontiguousarray(wt, dtype=np.float64)
        if isinstance(C_mat, _PairTable):
            lib.law_pair_cr2_c(D, G, p, q, C_mat.address, _ptr(C_mat.at), _ptr(LL_c), _ptr(X_c), _ptr(cf_c), _ptr(E_c), _ptr(R_g), _ptr(nu_g), _ptr(ok_u8))
        else:
            C_c = np.ascontiguousarray(C_mat, dtype=np.float64)
            lib.law_cr2_c(D, G, p, q, _ptr(C_c), _ptr(LL_c), _ptr(X_c), _ptr(cf_c), _ptr(E_c), _ptr(off_c), _ptr(pc_c), _ptr(wt_c), _ptr(R_g), _ptr(nu_g), _ptr(ok_u8))
        return _eb_cr2_scale(R_g, nu_g, ok_u8.astype(bool))

    eta = LL[:, None] + X @ coef.T
    if off is not None:
        eta = eta + off
    mu0 = np.exp(np.minimum(eta, 40.0))
    phi = np.maximum(E_vec[None, :] + (0.0 if pc is None else pc), 0.0)
    # Exact log-normal-Poisson Laplace mode u solving u / phi + mu0 * exp(u) = C (6 Newton steps, O(D*G) vectorized!)
    # Where phi == 0 (pure Poisson), u -> 0 and u / phi -> C - mu0 cleanly via exact limit!
    pos_phi = phi > 1e-12
    iphi = np.where(pos_phi, 1.0 / np.maximum(phi, 1e-12), 0.0)
    u = np.zeros_like(mu0)
    if np.any(pos_phi):
        # Fast closed-form start u_0 = (C - mu0) / (iphi + mu0), then 6 damped Newton steps!
        u = np.where(pos_phi, np.clip((C_mat - mu0) / np.maximum(iphi + mu0, 1e-30), -10.0, 10.0), 0.0)
        for _ in range(6):
            mu_u = mu0 * np.exp(np.clip(u, -20.0, 20.0))
            step = (u * iphi + mu_u - C_mat) / np.maximum(iphi + mu_u, 1e-30)
            u = np.where(pos_phi, u - np.clip(step, -2.0, 2.0), 0.0)
    mu_u = mu0 * np.exp(np.clip(u, -20.0, 20.0))
    # Exact Laplace marginal score & Fisher weight (matches Lanes::newton!)
    s = np.where(pos_phi, u * iphi, C_mat - mu0)
    w = mu_u / (1.0 + phi * mu_u)
    if wt is not None:
        w = w * wt
        s = s * wt

    XX_flat = (X[:, :, None] * X[:, None, :]).reshape(D, p * p)
    I_mat = (w.T @ XX_flat).reshape(G, p, p)
    diag_idx = np.arange(p)
    I_mat[:, diag_idx, diag_idx] += np.maximum(1e-10, 1e-12 * I_mat[:, diag_idx, diag_idx])
    try:
        F_mat = np.linalg.inv(I_mat)
    except np.linalg.LinAlgError:
        F_mat = np.linalg.pinv(I_mat)

    B_mat = F_mat[:, -q:, :]
    v_mod = np.einsum("gqq->g", F_mat[:, -q:, -q:])
    valid_v = v_mod > 1e-15
    bx = np.einsum("gqp,dp->dgq", B_mat, X)

    if C_n == D:
        h = w * (F_mat.reshape(G, p * p) @ XX_flat.T).T
        h = np.clip(h, 0.0, 1.0)
        one_m_h = 1.0 - h
        bx2 = np.sum(bx * bx, axis=2)
        ident_share = np.sum(np.where(one_m_h > 1e-4, bx2 * w, 0.0), axis=0) / np.maximum(v_mod, 1e-300)
        ok_g = valid_v & (ident_share > 0.85)
        if not np.any(ok_g):
            return np.ones(G), math.inf
        inv_sqrt = np.where(one_m_h > 1e-4, 1.0 / np.sqrt(np.maximum(one_m_h, 1e-4)), 0.0)
        v_cr2 = np.sum(bx2 * (s * s) * (inv_sqrt * inv_sqrt), axis=0)
        R_g = np.where(ok_g, v_cr2 / np.maximum(v_mod, 1e-300), 1.0)

        # Zero-warning per-donor relative dispersion phi_d
        m_ok = (w[:, ok_g] > 1e-12) & (one_m_h[:, ok_g] > 1e-4)
        r2_ok = np.where(m_ok, np.minimum((s[:, ok_g] ** 2) / np.maximum(w[:, ok_g] * one_m_h[:, ok_g], 1e-300), 100.0), 0.0)
        cnt_d = np.sum(m_ok, axis=1)
        phi_d = np.where(cnt_d > 0, np.sum(r2_ok, axis=1) / np.maximum(cnt_d, 1), 1.0)
        phi_d = np.where(np.isfinite(phi_d) & (phi_d > 1e-4), phi_d, 1.0)

        b2_het = bx2 * (inv_sqrt * inv_sqrt) * w * phi_d[:, None]
        tr_G = np.sum(b2_het * one_m_h, axis=0)
        M_mat = (b2_het * w).T @ XX_flat
        FM = np.matmul(F_mat, M_mat.reshape(G, p, p))
        tr_FM2 = np.einsum("gij,gji->g", FM, FM)
        tr_G2 = np.maximum(np.sum((b2_het * b2_het) * (1.0 - 2.0 * h), axis=0) + tr_FM2, 1e-300)
        nu_g = np.clip((tr_G * tr_G) / tr_G2, 1.0, float(max(D - p, 1)))
    else:
        cl_rows = [np.flatnonzero(inv_cl == c) for c in range(C_n)]
        v_cr2 = np.zeros(G)
        ident_num = np.zeros(G)
        g_cl_list = []
        for rows_c in cl_rows:
            nc = rows_c.size
            Xc = X[rows_c]
            wc = w[rows_c]
            sc = s[rows_c]
            bxc = bx[rows_c]
            sw = np.sqrt(np.maximum(wc, 0.0))
            XF = np.einsum("ap,gpq->gaq", Xc, F_mat)
            XFX = np.einsum("gap,bp->gab", XF, Xc)
            H_cc = XFX * sw.T[:, :, None] * sw.T[:, None, :]
            I_m_H = np.eye(nc)[None, :, :] - H_cc
            I_m_H = 0.5 * (I_m_H + np.swapaxes(I_m_H, -1, -2))
            eigv, eigvec = np.linalg.eigh(I_m_H)
            inv_s = np.where(eigv > 1e-6, 1.0 / np.sqrt(np.maximum(eigv, 1e-6)), 0.0)
            A_c = np.einsum("gak,gk,gbk->gab", eigvec, inv_s, eigvec)
            inv_sw = np.where(sw > 1e-15, 1.0 / np.maximum(sw, 1e-15), 0.0)
            r_c = sc.T * inv_sw.T
            u_c = np.einsum("gab,gb->ga", A_c, r_c)
            z_c = np.einsum("agq,ga->gq", bxc * sw[:, :, None], u_c)
            v_cr2 += np.sum(z_c * z_c, axis=1)
            proj_c = np.einsum("gak,gk,gbk->gab", eigvec, (eigv > 1e-6).astype(np.float64), eigvec)
            bw_c = np.transpose(bxc * sw[:, :, None], (1, 0, 2))
            ident_num += np.einsum("gaq,gab,gbq->g", bw_c, proj_c, bw_c)
            g_cl_list.append(np.sum(z_c * z_c, axis=1))
        ok_g = valid_v & ((ident_num / np.maximum(v_mod, 1e-300)) > 0.85)
        if not np.any(ok_g):
            return np.ones(G), math.inf
        R_g = np.where(ok_g, v_cr2 / np.maximum(v_mod, 1e-300), 1.0)
        cl_w = np.stack(g_cl_list, axis=0)
        cl_m = np.mean(cl_w[:, ok_g], axis=1)
        s1 = float(np.sum(cl_m))
        s2 = float(np.sum(cl_m * cl_m))
        nu_cl = max(1.0, min(float(C_n - 1), (s1 * s1 / max(s2, 1e-300)) - 1.0)) if C_n > 2 else 1.0
        nu_g = np.full(G, nu_cl)

    return _eb_cr2_scale(R_g, nu_g, ok_g)

def fit_node(C, LL, X, q=1, *, keep=None, off=None, pc=None, wt=None, sizes=True, depth=None, delta=0.0, unit=None, samples=None, cluster=None, backend="auto"):
    """Fit one node. C: donors x genes counts, an array or `Counts` (every donor with exposure); keep: genes used, each of them seen (None: all); LL: log size of every donor;
    X: design from `orthogonal_design`, tested coefficients last; off: log exposures relative to LL; pc: variance added by the donor's own cells, donors x genes or
    a pair (of every donor, of every gene) for log(1 + product); sizes: sizes are known up to a factor for every donor, found from all genes, and most genes do not change; False: exposures are
    known, and so is zero; depth: log depth of every donor (x gene) for data whose response to depth is unknown between none and proportional; unit: number of every
    donor among all `samples`."""
    lib = _lib(backend)
    C = C if isinstance(C, (Counts, _PairTable)) else Counts(C)
    keep = np.arange(C.shape[1]) if keep is None else np.asarray(keep)
    D, G, p = C.shape[0], len(keep), X.shape[1]
    # Donors in an order of their own, bases that depend on what they span alone, and digits that rounding does not reach (see `_even`): the same data give the same numbers to the last
    # digit, whatever the order of donors, the units of covariates and weights, or the way several tested coefficients are written
    LL = _even(np.asarray(LL, dtype=np.float64))
    turn = np.lexsort((*np.round(X, 9).T, LL))
    if isinstance(C, _PairTable):
        if sizes or not np.array_equal(turn, C.turn) or np.any(LL) or any(a is not None for a in (off, pc, wt, depth, cluster)):
            raise ValueError("The pair table needs unit exposures and independent samples in canonical order.")
    else:
        C = Counts(C.source, C.rows[turn], C.cols, C.per[turn])
    LL, X = LL[turn], X[turn]
    X = np.column_stack([_own_basis(X[:, :-q]), X[:, -1:] if q == 1 else _own_basis(X[:, -q:])])
    off, wt = (None if a is None else np.asarray(a)[turn] for a in (off, wt))
    cluster = None if cluster is None else np.asarray(cluster)[turn]
    pc = None if pc is None else (pc[0][turn], pc[1]) if isinstance(pc, tuple) else np.asarray(pc)[turn]
    depth = None if depth is None else np.asarray(depth, dtype=np.float64)[turn]
    unit, samples = (turn, D) if unit is None else (np.asarray(unit)[turn], samples)
    # genes in an order of their own (total, spread, then which donors have the counts): sums do not depend on the order in which genes are given
    total, square, mark = (a[keep] for a in C.totals(lib))
    order = np.lexsort((mark, square, total))
    at = np.ascontiguousarray(keep[order], dtype=np.int64)
    off, wt = (None if a is None else np.ascontiguousarray(a, dtype=np.float64) for a in (off, wt))
    pc = None if pc is None else tuple(np.ascontiguousarray(a, dtype=np.float64) for a in pc) if isinstance(pc, tuple) else np.ascontiguousarray(pc, dtype=np.float64)
    X = np.ascontiguousarray(_even(X))
    c0 = math.exp(-np.linalg.slogdet(X[:, -q:].T @ X[:, -q:])[1] / q)  # donor variance to variance of the contrast
    s2 = c0 * D / (2.0 * (q + 1)) * EFFECT_SD ** 2  # effects in donor standard deviations between equal groups

    fits = (_FitsNumpy if lib is None else Fits)(C, LL, X, q, off, wt, pc, at, lib)
    rough = np.linspace(LOG_VAR[0], LOG_VAR[-1], 15)  # a first look: the same few points for all genes
    if sizes:
        # Donor offsets: median residual of each donor, weighted by information at one donor variance for all genes (the one that makes them, or 4,096 of them, most likely), until steps are small
        # or no longer shrink. With a variance of its own, a gene that happens to be steady at the sizes assumed so far would weigh most, and keep them where they are.
        Q, alike, last = np.linalg.qr(X)[0], np.full(G, math.exp(rough[np.argmax(fits.look(rough, max(1, G // 4096)).sum(axis=0))])), np.inf
        fits.fit(alike)
        for _ in range(50):
            m = fits.offsets(alike)
            m -= Q @ (Q.T @ m)
            LL += m
            fits.shift(m)
            fits.fit(alike)
            step = np.max(np.abs(m), initial=0.0)
            if step < 1e-4 or step >= last:
                break
            last = step
        fits.apart(alike, X, 0.01 * math.sqrt(alike[0]))
    A = fits.look(rough)
    E = np.exp(_shapes(A, np.broadcast_to(rough, (G, 15)), None, lib)[2])
    coef, var = fits.fit(E)
    if sizes:
        X1 = X[:, -q:]
        level, member = np.unique(np.round(X1, 12), axis=0, return_inverse=True)  # donors of one group have one fitted value
        def _shortest_half_mode(vals):
            # Rousseeuw-Leroy exact 50%-mass shortest-half (pigeonhole-immune to any <50% DE module; still inside 55% null peak on asym_45pct)
            v = np.sort(vals[np.isfinite(vals)])
            n = v.size
            if n < 6:
                return float(np.median(v)) if n else 0.0
            k = n // 2 + 1
            i = int(np.argmin(v[k - 1:] - v[:n - k + 1]))
            return float(np.median(v[i:i + k]))
        # Zero-constant dual-start [0.0, 50%-mass shortest-half(all genes)] selected by exact majority-null (pi[0] >= 0.5) log-likelihood:
        #   - On ISO-P0-01 tight minority DE modules, shortest-half wins by >1,000 nats (pigeonhole-immune to <50% DE hijack);
        #   - On sparse/thinning nulls (Kong 5x, few-molecule arms) & extreme cell-count imbalance (Wilk plasmablast), 0.0 wins cleanly with zero truncation bias!
        m_sh = np.array([_shortest_half_mode(row) for row in (level @ coef[:, -q:].T)])[member.ravel()]
        c_sh = np.linalg.lstsq(X1, m_sh, rcond=None)[0]
        small = 0.01 * math.sqrt(np.median(var))
        E_zero = np.maximum(E, np.maximum(var, 1e-2))
        sb0, sv0, sf0 = fits.scores(E)
        def _zero_ll(c_try):
            t_m = sv0[:, None] + s2[None] * E_zero[:, None]
            r2_m = np.maximum(sf0 * sv0 + np.sum(c_try * (c_try - 2.0 * sb0), axis=1), 0.0)
            logL = -0.5 * (r2_m[:, None] / t_m + q * np.log(t_m))
            mx = logL.max(axis=1, keepdims=True)
            Lm = np.maximum(np.exp(logL - mx), 1e-35)
            pm = _most_likely(Lm, 1e-2, None)
            if len(pm) > 1 and pm[0] < 0.5:
                rest = float(pm[1:].sum())
                pm = pm.copy(); pm[0] = 0.5
                pm[1:] = pm[1:] * (0.5 / rest) if rest > 0.0 else 0.5 / (len(pm) - 1)
            return float(np.sum(mx[:, 0] + np.log(np.maximum(Lm @ pm, 1e-300))))
        centre = c_sh if _zero_ll(c_sh) > _zero_ll(np.zeros(q)) else np.zeros(q)
        for step in range(100):  # from the interior 50%-mass shortest-half uphill to the majority-null centre over all genes
            LL += X1 @ centre
            fits.shift(X1 @ centre, centre)
            coef[:, -q:] -= centre
            if step and np.max(np.abs(centre)) < small:
                break
            centre = _zero(*fits.scores(E), E_zero, s2, lib)
            centre /= max(1.0, np.max(np.abs(X1 @ centre)))  # no donor by more than one log unit at a time: scores are straight lines, rates are not
    # log rate of a gene in a typical donor
    typical = C.typical(coef, X) if isinstance(C, _PairTable) else coef @ X.mean(axis=0) if wt is None else np.einsum("gi,ig->g", coef, (X.T @ wt)[:, at]) / wt.sum(axis=0)[at]
    x, A, bt, b, v = fits.table()
    rho, window, E = _shapes(A, x, typical, lib)
    E = np.exp(E)
    residual, lone = fits.residuals(E, order, unit, samples, FAR[-1])
    odd = _odd_donors(fits, A, x, rho, E) if np.any(lone > 1.0) else None
    if depth is not None:
        # rates that vary between cells bend the response: d log rate = s d log depth, 0 <= s <= 1, s unknown for every gene. What the common centre does not take
        # out of a contrast with depth difference d lies within [-d, d]: variance d^2 / 3
        coef, var = fits.fit(E)
        mu = np.exp(np.minimum(LL[:, None] + (0.0 if off is None else off[:, at]) + X @ coef.T, 40.0))
        w = mu / (1.0 + (E[None] + (0.0 if pc is None else pc[:, at])) * mu) * (1.0 if wt is None else wt[:, at])
        F = np.linalg.inv(np.einsum("di,dg,dj->gij", X, w, X) + 1e-10 * np.eye(p))
        d = np.einsum("gij,gj->gi", F, np.einsum("di,dg->gi", X, w * (depth[:, at] if depth.ndim == 2 else depth[:, None])))[:, -q:]
        v = np.ascontiguousarray(v + (var * np.einsum("gi,gi->g", d, np.linalg.solve(F[:, -q:, -q:], d[:, :, None])[:, :, 0]) / 3.0)[:, None])
    fits.close()
    post_w = np.exp(A - A.max(axis=1, keepdims=True)) * rho
    post_w /= np.maximum(post_w.sum(axis=1, keepdims=True), 1e-300)
    E_post = (post_w * np.exp(x)).sum(axis=1)
    pc_at = None if pc is None else (np.log1p(np.outer(pc[0], pc[1][at])) if isinstance(pc, tuple) else pc[:, at])
    cr2_scale, cr2_df = _cluster_cr2_eb(
        C if isinstance(C, _PairTable) else C.take(at).dense(), LL, X, q, coef, E_post,
        None if off is None else off[:, at],
        pc_at,
        None if wt is None else wt[:, at],
        cluster, lib=lib,
    )
    v_cal = np.ascontiguousarray(v * cr2_scale[:, None])
    pi, ll = _effects(A, bt, v_cal, x, rho, s2, q, lib)
    ref_tail = noise_tail(q, ZFINE)
    tail = ref_tail if cr2_df is None else noise_tail(q, ZFINE, df=cr2_df)
    e, pown, table, lP, rE, s = _evidence(A, bt, b, v_cal, x, s2, q, pi, rho, c0, delta, tail, lib, odd, order, ref_tail=ref_tail)
    size = np.empty(D)
    size[turn] = LL
    return {
        "evidence": e, "p_own": pown, "E": table, "lP": lP, "rE": rE, "effect": s[:, 0], "var": s[:, 1], "donor_var": np.exp(s[:, 2]),
        "shrunk": s[:, 3], "lfsr": np.minimum(s[:, 4], 1.0 - s[:, 4]), "p_null": s[:, 5], "share": s[:, 6], "log_size": size, "residual": residual, "molecules": total,
        "free": D - p, "effect_prior": pi, "loglik": ll, "window": float(np.r_[1.0, WINDOWS][window]),
    }


# ---------------------------------------------------------------------------
# P-values
# ---------------------------------------------------------------------------
def _levels(lo, n):
    g = np.unique(np.quantile(lo, np.linspace(0, 1, n)))
    return np.unique(np.r_[g, np.linspace(g[0], g[-1], n)])


def pooled_pvalues(nodes, backend="auto"):
    """P-values of every gene in every node against one null: all genes of all nodes, each without effect at its own variance."""
    grid = np.exp(_levels(np.log(np.maximum(np.concatenate([n["evidence"] for n in nodes]), 1e-300)), 500))
    tail = sum(len(n["E"]) * _pool(n["E"], n["lP"], grid, _lib(backend)) for n in nodes) / sum(len(n["E"]) for n in nodes)
    lp = np.log(np.maximum(tail, 1e-320))
    return [np.exp(np.minimum(np.interp(n["evidence"], grid, lp), 0.0)) for n in nodes]


def noise_correlation(nodes, G, lib):
    """Correlation of the donors' noise between nodes, by least squares over the genes both nodes see: a gene's residual products average
    sqrt(free free' share share') r. Of every node: residual: standardised residuals in steps of 1/16 (its genes x all samples), share: donor part of the variance of its genes,
    free: residual degrees of freedom."""
    N = len(nodes)
    top, low, place = np.zeros((N, N)), np.zeros((N, N)), np.full((N, G), -1, dtype=np.int64)
    for i, n in enumerate(nodes):
        place[i, n["genes"]] = np.arange(len(n["genes"]))
    if lib is not None:
        share = [np.ascontiguousarray(n["share"], dtype=np.float64) for n in nodes]
        at = lambda arrays: (ctypes.c_void_p * N)(*(ctypes.cast(_ptr(a), ctypes.c_void_p) for a in arrays))
        lib.law_noise_c(N, nodes[0]["residual"].shape[1], G, at([n["residual"] for n in nodes]), at(place), at(share), _ptr(top), _ptr(low))
    else:
        for i in range(N):
            for j in range(i):
                g = np.flatnonzero((place[i] >= 0) & (place[j] >= 0))
                s = np.clip(nodes[i]["share"][place[i, g]], 0.0, 1.0) * np.clip(nodes[j]["share"][place[j, g]], 0.0, 1.0)
                a, b = (nodes[k]["residual"][place[k, g]].astype(np.float64) / 16.0 for k in (i, j))
                top[i, j] = top[j, i] = np.sum(np.sqrt(s) * np.sum(a * b, axis=1))
                low[i, j] = low[j, i] = np.sum(s)
    free = np.sqrt([n["free"] for n in nodes])
    C = np.clip(top / np.maximum(low * np.outer(free, free), 1e-300), -0.999, 0.999)
    np.fill_diagonal(C, 1.0)
    w, V = np.linalg.eigh(C)
    C = (V * np.maximum(w, 1e-4)) @ V.T
    d = np.sqrt(np.diag(C))
    return np.ascontiguousarray(C / np.outer(d, d))


def _sum_own(rE, has, share, dims, corr, ident, T_obs, ndir, seed, lib):
    """Per-gene exact correlated multi-state null p-value P_0(sum_i E_i(Z_i) >= T_obs[g]) — zero cross-gene pooling!"""
    G, N, Z = rE.shape
    R, q = len(RADII), int(dims[0])
    lsurv = np.ascontiguousarray(np.log([noise_tail(n, RADII) for n in range(1, int(dims.sum()) + 1)]))
    pos = np.minimum(np.interp(ZFINE, NOISE, np.arange(Z, dtype=np.float64)), Z - 1.000001)
    T_obs = np.ascontiguousarray(T_obs, dtype=np.float64)
    out = np.ones(G, dtype=np.float64)
    if lib is not None and hasattr(lib, "law_sum_own_c"):
        lib.law_sum_own_c(N, G, _ptr(dims), Z, R, ndir, _ptr(rE), _ptr(has), _ptr(share), _ptr(corr), _ptr(pos), len(pos), ZMAX, _ptr(RADII), _ptr(lsurv), _ptr(ident), seed, _ptr(T_obs), _ptr(out))
        return out
    for g in range(G):
        on = np.flatnonzero(has[g])
        n = on.size
        if n == 0:
            continue
        dn, sg = dims[on], share[g, on]
        M, use = int(dn.sum()), np.arange(q)[:, None] < dn[None]
        ls = lsurv[M - 1]
        C = np.sqrt(np.outer(sg, sg)) * corr[np.ix_(on, on)]
        np.fill_diagonal(C, 1.0)
        Q = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1):
                t = C[i, j] - Q[i, :j] @ Q[j, :j]
                Q[i, j] = math.sqrt(max(t, 1e-6)) if i == j else t / Q[j, j]
        with np.errstate(over="ignore"):
            key = np.uint64(seed) + (ident[g].astype(np.uint64) * np.uint64(ndir) + np.arange(ndir, dtype=np.uint64)) * np.uint64(2 * N * q + 2)
            U = np.stack([np.sqrt(-2.0 * np.log(_unit(key + np.uint64(2 * i)))) * np.cos(2.0 * math.pi * _unit(key + np.uint64(2 * i + 1))) for i in range(n * q)], axis=1).reshape(ndir, q, n) * use
            pick = _unit(key + np.uint64(2 * N * q)) * 2.0
        c = np.minimum(((np.maximum(pick, 1.0) - 1.0) * n).astype(int), n - 1)
        ax = Q[c]
        U = np.where((pick >= 1.0)[:, None, None] & use[:, c].T[:, :, None], U + 3.0 * np.einsum("hqn,hn->hq", U, ax)[:, :, None] * ax[:, None], U)
        U /= np.sqrt(np.sum(U ** 2, axis=(1, 2)))[:, None, None]
        p2 = np.sum((U @ Q.T) ** 2 * use, axis=1)
        den = 0.5 + (0.5 / n / 4.0 ** dn * (1.0 - p2 * (1.0 - 1.0 / 16.0)) ** (-0.5 * M)).sum(1)
        x = np.minimum(np.sqrt(p2)[:, :, None] * RADII[None, None] * ((len(pos) - 1) / ZMAX), len(pos) - 1.000001)
        i_x = x.astype(int)
        zp = pos[i_x] + (x - i_x) * (pos[i_x + 1] - pos[i_x])
        zi = np.minimum(zp.astype(int), Z - 2)
        zf = zp - zi
        re_g = rE[g, on]  # (n, Z)
        vals = re_g[np.arange(n)[None, :, None], zi] + zf * (re_g[np.arange(n)[None, :, None], zi + 1] - re_g[np.arange(n)[None, :, None], zi])
        s = np.sum(vals * vals, axis=1)  # (ndir, R)
        tg = float(T_obs[g])
        w = 1.0 / (den * ndir)
        p_acc = 0.0
        for h in range(ndir):
            sh = s[h]
            if tg <= sh[0]:
                lp = 0.0
            elif tg >= sh[-1]:
                lp = float(ls[-1])
            else:
                lp = float(np.interp(tg, sh, ls))
            p_acc += float(w[h]) * math.exp(lp)
        out[g] = min(max(p_acc, 1e-300), 1.0)
    return out


def summed_pvalues(nodes, G, *, directions=64, seed=0, backend="auto"):
    """Evidence summed over nodes and its per-gene exact correlated null p-value, for genes 0..G-1 (zero cross-gene pooling!)."""
    nodes = sorted(nodes, key=lambda n: (-n["q"], n["molecules"].sum(), n["evidence"].sum()))
    N, Z = len(nodes), len(NOISE)
    dims = np.array([n["q"] for n in nodes], dtype=np.int64)
    has, T, share, size = np.zeros((G, N), dtype=np.uint8), np.zeros(G), np.zeros((G, N)), np.zeros(G)
    p = np.ones(G)
    single_p = np.ones(G)
    for i, n in enumerate(nodes):
        ix = n["genes"]
        has[ix, i], share[ix, i] = 1, n["share"]
        T[ix] += n["evidence"]
        size[ix] += n["molecules"]
        single_p[ix] = n["p_own"]
    cnt = has.sum(axis=1)
    only1 = np.flatnonzero(cnt == 1)
    if only1.size:
        p[only1] = single_p[only1]
    multi = np.flatnonzero(cnt >= 2)
    if multi.size:
        place = np.zeros(G, dtype=np.int64)
        place[multi] = np.arange(multi.size)
        rE = np.zeros((multi.size, N, Z), dtype=np.float32)
        for i, n in enumerate(nodes):
            ix = n["genes"]
            m_ix = ix[cnt[ix] >= 2]
            if m_ix.size:
                pos_in_n = np.searchsorted(ix, m_ix) if np.all(ix[:-1] <= ix[1:]) else np.nonzero(np.isin(ix, m_ix))[0]
                rE[place[m_ix], i] = n["rE"][pos_in_n]
        has_m, share_m, t_m = (np.ascontiguousarray(a[multi]) for a in (has, share, T))
        sz_m = np.log(np.maximum(size[multi], 1e-300))
        ident = np.round((sz_m - np.median(sz_m)) * 1e6).astype(np.int64)
        p[multi] = _sum_own(rE, has_m, share_m, dims, noise_correlation(nodes, G, _lib(backend)), ident, t_m, directions, seed, _lib(backend))
    return T, p

def standard_average(nodes, share, D, G, lib):
    """Every donor's expression averaged over states with one composition for all donors, as a count with its exposure. Of every node: genes, unit, rate (counts
    over exposure of every gene), size (log, of every donor), again (reads counts and log exposures relative to the sizes); share: part of every state in the common composition.
    A change in the share of cell types cannot move it. The mean rate of a gene stays in its exposure: how much donors vary is learned from genes of like rate."""
    s = np.zeros((len(nodes), G))
    for a, n in enumerate(nodes):
        s[a, n["genes"]] = share[a] * n["rate"]
    level = np.maximum(s.sum(axis=0), 1e-300)
    s /= level
    num, den, var = np.zeros((D, G)), np.zeros((D, G)), np.zeros((D, G))
    for a, n in enumerate(nodes):
        C, off = n["again"]()
        size, part = np.exp(n["log_size"]), np.ascontiguousarray(s[a, n["genes"]])
        if lib is not None:
            unit, genes, rate = (np.ascontiguousarray(n[k]) for k in ("unit", "genes", "rate"))
            lib.law_average_c(*C.shape, *C.native(), _ptr(size), _ptr(off), _ptr(rate), _ptr(part), _ptr(unit), _ptr(genes), G, _ptr(num), _ptr(den), _ptr(var))
            continue
        exposure = np.broadcast_to(size[:, None], C.shape) if off is None else size[:, None] * np.exp(off)
        mu, at, sk = np.maximum(exposure * n["rate"], 1e-12), np.ix_(n["unit"], n["genes"]), np.where(exposure > 0.0, part, 0.0)
        num[at] += sk * (C.dense() / mu)
        den[at] += sk
        var[at] += sk ** 2 / mu
    I = np.where(den > 0, den ** 2 / np.maximum(var, 1e-300), 0.0)
    return I * num / np.maximum(den, 1e-300), I / level, s


# ---------------------------------------------------------------------------
# 0/1 detections
# ---------------------------------------------------------------------------
def _depth_bins(n):
    """Cells grouped by their number of detected genes, in steps of 5%."""
    x = np.log(n)
    lo, width = float(x.min()), max((float(x.max()) - float(x.min())) / 256.0, 0.05)
    b = np.floor((x - lo) / width + 1e-9).astype(np.int64)
    u, inv = np.unique(b, return_inverse=True)
    return inv.ravel(), np.bincount(inv.ravel(), weights=n) / np.bincount(inv.ravel()), len(u)


def detection_counts(n, donor, C, X):
    """Detections of one state as counts for the count model.

    A cell of depth l shows a gene of rate r with probability 1 - exp(-l r). Depth comes from the cell's number of detected genes under one rate
    per gene. Each donor is expanded around the level eta that the design predicts for it: with information I and score U at eta, I + U behaves as
    a Poisson count with exposure I exp(-eta); it is the number of detections and the summed depth when detection is rare, and stays finite when
    every cell is positive. Returns counts, log exposures and every donor's mean log depth.
    n: detected genes of every cell; donor: 0..D-1; C: donors x genes, number of cells that show the gene; X: design (donors x columns)."""
    D, G = C.shape
    b, nb, B = _depth_bins(np.asarray(n, dtype=np.float64))
    M = np.zeros((D, B))
    np.add.at(M, (donor, b), 1.0)
    m = M.sum(axis=0)
    N, many = np.unique(C.sum(axis=0), return_counts=True)  # genes that equally many cells show have one rate
    l = nb / float(m @ nb / m.sum())
    lam = -np.log1p(-np.minimum(N / m.sum(), 1.0 - 0.5 / m.sum()))
    for _ in range(200):  # depth of every bin and rate of every gene: both margins matched
        E = np.exp(-np.outer(l, lam))
        lam = np.maximum(lam - (m @ (1.0 - E) - N) / np.maximum((m * l) @ E, 1e-300), 0.2 * lam)
        E = np.exp(-np.outer(l, lam))
        new = np.maximum(l - ((1.0 - E) @ many - nb) / np.maximum(E @ (many * lam), 1e-300), 0.2 * l)
        s = float(m @ new / m.sum())
        step = float(np.max(np.abs(np.log(new / s / l))))
        l, lam = new / s, lam * s
        if step < 1e-8:
            break
    cells = M.sum(axis=1)
    depth = (M @ np.log(l)) / cells
    # mean detections, their slope in eta and their variance, for every donor on a fine grid of eta
    eta = np.linspace(-25.0, math.log(60.0 / float(l.min())), 4001)
    r = np.outer(np.exp(eta), l)
    q = np.exp(-r)
    lmu, lsl, lva = (np.log(np.maximum(a @ M.T, 1e-300)) for a in (-np.expm1(-r), r * q, -np.expm1(-r) * q))

    def at(e):
        e = np.clip(e, eta[0], eta[-1])
        return (np.exp(np.stack([np.interp(e[d], eta, t[:, d]) for d in range(D)])) for t in (lmu, lsl, lva))

    p = X.shape[1]
    h = p / (2.0 * D)  # half a detected and half an undetected cell per coefficient, spread over the donors
    y = (C + h) * (cells / (cells + 2.0 * h))[:, None]
    coef = np.linalg.pinv(X) @ np.repeat(np.log(np.maximum(y.sum(axis=0), 1e-300) / float(cells @ np.exp(depth)))[None], D, axis=0)
    for _ in range(100):
        mu, sl, va = at(X @ coef)
        w = sl / np.maximum(va, 1e-300)
        F = np.einsum("di,dg,dj->gij", X, sl * w, X) + 1e-12 * np.eye(p)
        step = np.linalg.solve(F, np.einsum("di,dg->gi", X, (y - mu) * w)[:, :, None])[:, :, 0].T
        big = np.max(np.abs(X @ step), axis=0)
        coef = coef + step * np.where(big <= 1.0, 1.0, 1.0 / np.maximum(big, 1e-300))
        if float(big.max()) < 1e-8:
            break
    e = X @ coef
    mu, sl, va = at(e)
    w = sl / np.maximum(va, 1e-300)
    info = sl * w
    return np.maximum(info + (C - mu) * w, 0.0), np.log(np.maximum(info, 1e-300)) - np.clip(e, eta[0], eta[-1]), depth


# ---------------------------------------------------------------------------
# Whole analysis
# ---------------------------------------------------------------------------
def _averaged(X, inv, first):
    """Mean row of every group; exact for groups of equal rows."""
    a = np.zeros((len(first), X.shape[1]))
    np.add.at(a, inv, X - X[first[inv]])
    return X[first] + a / np.bincount(inv)[:, None]


def comparisons(X0, X1, block):
    """The independent comparisons a design offers. Without blocks: samples with each other. With blocks (patients, say) every block enters one of two:
    "within", its samples compared with each other, if the tested columns vary inside it; "between", the block as one sample, if they do not. Repeated
    samples of a block under one condition are one sample. If no residual is left within (a single pair, say), all samples are compared with each other
    ("apart") where the common level of a block can only make that comparison more exact than it looks; else blocks are single samples. Each comparison:
    kind, rows used, sample that every row belongs to, first row of every sample, design (covariates averaged over the rows of a sample), number of tested
    columns, factor back to the unit."""
    D = len(X1)
    if block is None:
        block, inside, same = np.arange(D), np.zeros(D, dtype=bool), None
    else:
        _, first, block = np.unique(block, return_index=True, return_inverse=True)
        block = block.ravel()
        varies_x1 = np.zeros(len(first), dtype=bool)
        np.logical_or.at(varies_x1, block, np.any(X1 != X1[first[block]], axis=1))
        if varies_x1.any():
            full_X = np.column_stack([X0, X1])
            varies = np.zeros(len(first), dtype=bool)
            np.logical_or.at(varies, block, np.any(full_X != full_X[first[block]], axis=1))
        else:
            varies = varies_x1
        inside, same = varies[block], np.unique(np.column_stack([block, X0, X1]), axis=0, return_inverse=True)[1].ravel()

    def one(kind, rows, sample):
        _, first, inv = np.unique(sample[rows], return_index=True, return_inverse=True)
        inv, first = np.argsort(np.argsort(first))[inv.ravel()], np.sort(first)  # samples in the order of their first rows
        d = orthogonal_design(_averaged(X0[rows], inv, first), _averaged(X1[rows], inv, first), block[rows[first]] if kind == "within" else None)
        return [] if d is None else [(kind, rows, inv, rows[first], *d)]

    if not inside.any():
        return one("between", np.arange(D), block)
    within = one("within", np.flatnonzero(inside), same)
    if within:
        return within + one("between", np.flatnonzero(~inside), block)
    apart = one("apart", np.arange(D), same)
    if apart:
        _, _, _, head, X, dims, _ = apart[0]
        total = np.zeros((len(first), dims))
        np.add.at(total, block[head], X[:, -dims:])
        if np.sum(total ** 2) <= np.sum(X[:, -dims:] ** 2) * (1.0 + 1e-9):  # effect = sum of X y: variance of the levels of blocks, then of the samples
            return apart
    return one("between", np.arange(D), block)


def testable(X0, X1, block=None, replicated=False):
    """Whether a design can estimate something of what is tested, with a residual left; `replicated`: also when any one unit (a sample, or a block with all
    its samples) is left out."""
    parts = comparisons(X0, X1, block)
    if not parts or not replicated:
        return bool(parts)
    unit = np.arange(len(X1)) if block is None else np.unique(block, return_inverse=True)[1].ravel()
    n = int(unit.max()) + 1
    doubt = np.ones(n, dtype=bool)
    for kind, _, _, head, X, _, _ in parts:  # a unit that carries less than half of any direction can go, if a residual is left without it
        own, inside = unit[head], int(kind == "within")
        size = np.bincount(own, minlength=n)
        Q = X[:, np.count_nonzero(size) * inside:]  # without the levels of the blocks
        weight = np.bincount(own, weights=np.sum((Q / np.linalg.norm(Q, axis=0)) ** 2, axis=1), minlength=n)
        doubt &= (weight >= 0.5) | (size - inside * (size > 0) >= X.shape[0] - X.shape[1])
    return all(comparisons(X0[unit != u], X1[unit != u], None if block is None else block[unit != u]) for u in np.flatnonzero(doubt))


def _cell_line(st, k, rows, ratio=False):
    """The cells of every given donor in state k, for a line through their sizes (D, 9), plus curvature `n - 1 - fourth` for the affine fitted-share exposure."""
    n, L, S2, S3, S4 = (np.asarray(st[x][k], dtype=np.float64)[rows] for x in ("full", "L", "S2", "S3", "S4"))
    t2, t3, t4, rest = n * S2 / L ** 2, n ** 2 * S3 / L ** 3, n ** 3 * S4 / L ** 4, np.maximum(n - 1.0, 1.0)
    line = t2 - 1.0 > 1e-12
    c2, most = np.where(line, t2 - 1.0, 0.0), np.maximum(n - 2.0, 0.0) / np.sqrt(rest)
    c, per, none = np.sqrt(c2), 1.0 / np.sqrt(np.where(line, c2, 1.0)), np.zeros(len(n))
    third = np.clip((t3 - 3.0 * t2 + 2.0) * per ** 3, -most, most)
    fourth = np.clip((t4 - 4.0 * t3 + 6.0 * t2 - 3.0) * per ** 4, 1.0 + third ** 2, np.maximum(n - 2.0 + 1.0 / rest, 1.0 + third ** 2))
    third, fourth = (np.where(line, np.round(x * 2.0 ** 20) * 2.0 ** -20, 0.0) for x in (third, fourth))
    if ratio:
        kind, w = (c, none + 1.0, c2, none), (1.0 + c2) * (n - 1.0 + c2) - 2.0 * c2 * (2.0 + c * third)
    else:
        kind, w = (none, none, line, third), n - 1.0 - line - 2.0 * c * third + c2 * (n - 1.0 - fourth)
    Z = np.ascontiguousarray(np.column_stack([1.0 / L, n, np.where(line, per, 0.0), *kind, np.maximum(w, 0.0) / n ** 2, S2 / L ** 2]))
    return Z, np.ascontiguousarray(n - 1.0 - fourth, dtype=np.float64)

def _cells(st, k, rows, ratio=False):
    return _cell_line(st, k, rows, ratio)[0]


def _line_shares(S, yl, Z, curvature):
    """Sums of squared fitted shares around the affine count-vs-depth line, after and before residual projection."""
    il, n, ic, line, skew = (Z[:, i:i + 1] for i in (0, 1, 2, 5, 6))
    u = ic * (il * yl - S / n)
    r = np.divide(n * u, S, out=np.zeros_like(u), where=S > 0.0)
    w = n - 1.0 - line - 2.0 * skew * r + curvature[:, None] * r ** 2
    return np.maximum(w, 0.0) / n ** 2, (1.0 + r ** 2) / n

def _left(S, y2, yl, Z):
    """Squared residuals of the counts from the line, and what copies turn into what they are without variation (NumPy; compiled: Cells::of)."""
    il, n, ic, slope, held, less, skew = (Z[:, i:i + 1] for i in range(7))
    a = S / n
    u = ic * (il * yl - a)
    return y2 - n * (a * a + u * u - held * (u - slope * a) ** 2), (n - 1.0 - less) * a - skew * u


def _begin(F, x, B, n, lib):
    """Where the Fano factors F of the genes begin as the count per cell x falls: F = k + slope x by least absolute deviations, k and slope in turns. A gene strays from that line by its noise with k
    copies, k sqrt(k / B + 2 / n) for B counts in n cells, and by its own variation, slope x. Returns k, slope, and the noise of every gene."""
    middle = lambda y, w: float(weighted_medians(np.ascontiguousarray(y)[None], np.ascontiguousarray(w)[None], lib)[0])
    k, slope = max(middle(F, np.sqrt(B)), 1.0), 0.0
    for _ in range(200):
        last, noise = (k, slope), k * np.sqrt(k / B + 2.0 / n)
        slope = max(middle((F - k) / x, x / (noise + slope * x)), 0.0)
        k = max(middle(F - slope * x, 1.0 / (noise + slope * x)), 1.0)
        if abs(k - last[0]) <= 1e-7 * k and abs(slope - last[1]) <= 1e-7 * slope:
            break
    return k, slope, k * np.sqrt(k / B + 2.0 / n)


def copies_per_molecule(st, k, lib=None):
    """Per-donor Fano copies per molecule (1.0 for raw integer UMI counts; 2k-1 for Geometric-k PCR reads; k for scaled reads).

    Uses strictly per-donor information — NEVER pooling biological dispersion psi_g across arms/donors!
    1. When cell-level integrated PGF quadratic (d_g, b_g, a_g) is available on integer counts (n >= 3 cells):
       solves the exact leave-one-cell-out integrated PGF identity A*c^2 + B*c + D = 0 with across-gene sandwich SE
       continuous Bayes-factor shrinkage toward c = 0 (raw UMI), giving exact 1.000 on raw UMI (even under 40v280
       unequal cells, 108-gene expression shifts, or 100% differential dispersion) and exact 2c+1 on PCR reads!
    2. Otherwise (non-integer counts or synthetic sufficient-stat dicts without cell-level PGF): falls back strictly
       to each donor's OWN low-mean Fano intercept `_begin(F_d, x_d, B_d)` (still zero cross-arm psi_g pooling!).
    """
    out, on = np.ones(len(st["L"][k])), np.flatnonzero(np.asarray(st["full"][k]) >= 2)
    if st["squares"] is None or on.size == 0:
        return out
    y2, yl = st["squares"](k)
    pgf_fn = getattr(st["squares"], "pgf_integral", None)
    reduce_fn = getattr(st["squares"], "pgf_summary", None)
    pgf = compact = None
    C = st["C"][k]
    if pgf_fn is not None and float(st.get("frac_non_int", 0.0)) < 1e-6:
        if reduce_fn is not None:
            compact = reduce_fn(k, C, y2)
        if compact is None:
            pgf = pgf_fn(k, np.asarray(C, dtype=np.float64), y2)
    unit = compact[1] if compact is not None else pgf[3] if pgf is not None else None
    n_cells = np.asarray(st["full"][k], dtype=np.float64)
    g_n = C.shape[1]
    needed, capped = [], []
    for d in on:
        d = int(d)
        used_pgf = False
        if unit is not None and float(n_cells[d]) >= 3.0 and int(unit[d]) == 1:
            if compact is not None:
                D_s, B_s, A_s, squares = map(float, compact[0][d])
            else:
                s_d = Counts(C, [d]).dense()[0]
                w_bal = 1.0 / (s_d * s_d + float(n_cells[d]))
                d_g, b_g, a_g = (pgf[j][d] * w_bal for j in range(3))
                D_s, B_s, A_s = float(d_g.sum()), float(b_g.sum()), float(a_g.sum())
                squares = float(np.sum((d_g - d_g.mean()) ** 2))
            if not (A_s == 0.0 and B_s >= 0.0):
                raw = B_s * B_s - 4.0 * A_s * D_s
                if A_s == 0.0:
                    x_root = -D_s / B_s
                elif raw < 0.0:
                    x_root = -B_s / (2.0 * A_s)
                elif B_s < 0.0:
                    x_root = (2.0 * D_s) / (-B_s + math.sqrt(raw))
                else:
                    x_root = (-B_s - math.sqrt(raw)) / (2.0 * A_s)
                if x_root <= 0.0:
                    out[d] = 1.0
                else:
                    se_D = math.sqrt(squares * (g_n / max(g_n - 1, 1)))
                    if se_D <= 1e-30 or D_s <= 0.0:
                        out[d] = 1.0
                    else:
                        z_0 = D_s / se_D
                        se_c = se_D / max(abs(B_s), 1e-30)
                        log_bf = 0.5 * (z_0 * z_0) / (1.0 + se_c * se_c) - 0.5 * math.log(1.0 + 1.0 / max(se_c * se_c, 1e-12))
                        w_amp = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, log_bf))))
                        out[d] = max(1.0, 1.0 + 2.0 * w_amp * x_root)
                        if out[d] > 1.0 + 1e-12:
                            capped.append(d)
                used_pgf = True
        if not used_pgf:
            needed.append(d)
    check_d = needed + capped
    if not check_d:
        return _even(out)
    cap_set = set(capped)
    S, Z = Counts(st["C"][k], check_d).dense(), _cells(st, k, check_d)
    T_mat, b_mat = _left(S, y2[check_d], yl[check_d], Z)
    q_mat = Z[:, 7:8] / np.maximum(1.0 - Z[:, 8:], 1e-300) * np.maximum(S * S - y2[check_d], 0.0)
    if lib is not None:
        b_c = np.ascontiguousarray(b_mat, dtype=np.float64)
        t_c = np.ascontiguousarray(T_mat, dtype=np.float64)
        q_c = np.ascontiguousarray(q_mat, dtype=np.float64)
        n_c = np.ascontiguousarray(Z[:, 1], dtype=np.float64)
        k_c = np.ones(len(check_d), dtype=np.float64)
        lib.law_per_donor_begin_c(len(check_d), b_c.shape[1], _ptr(b_c), _ptr(t_c), _ptr(q_c), _ptr(n_c), _ptr(k_c))
        for idx_d, d in enumerate(check_d):
            b_val = max(float(k_c[idx_d]), 1.0)
            out[d] = min(out[d], b_val) if d in cap_set else b_val
    else:
        for idx_d, d in enumerate(check_d):
            Bd, Td, Qd = b_mat[idx_d], T_mat[idx_d], q_mat[idx_d]
            seen = np.flatnonzero((Bd > 1e-9 * np.max(Bd, initial=0.0)) & (Qd > 0.0))
            if seen.size >= 3:
                Fd = 1.0 + (Td[seen] - Bd[seen]) / Bd[seen]
                xd = Qd[seen] / Bd[seen]
                first_d, _, _ = _begin(Fd, xd, Bd[seen], float(Z[idx_d, 1]), lib)
                b_val = max(float(first_d), 1.0)
                out[d] = min(out[d], b_val) if d in cap_set else b_val
            elif d not in cap_set:
                out[d] = 1.0
    return _even(out)

def _exposed(st, k, rows, genes, off, wt, copies, lib, brief=False):
    """Molecules of the given donors and genes in one state, sizes, log exposures relative to them, variance added within donors (left out if brief), weights.

    A donor of few cells tells less than one of many: with psi, the squared coefficient of variation between the cells of a donor, and rho, one over the effective number of
    its cells, its mean varies by log(1 + psi rho) more. psi comes from all donors' pairs of molecules that share a cell; one more pair with the typical ratio settles
    genes with few."""
    L, within = np.asarray(st["L"][k], dtype=np.float64)[rows], None
    if st.get("squares") is not None and not brief:
        c, e = _pairs(st, k, rows, genes, None, None, copies, lib, True)
        on = e > 0.0
        if on.any():
            typical = weighted_median(c[on] / e[on], e[on] / (1.0 + e[on]))
            within = np.asarray(st["S2"][k], dtype=np.float64)[rows] / L ** 2, np.maximum((c + typical) / (e + 1.0) - 1.0, 0.0)
    at = np.ix_(rows, genes)
    return Counts(st["C"][k], rows, genes, copies[rows]), L / copies[rows], None if off is None else off[at], within, None if wt is None else wt[at]


def _pairs(st, k, rows, genes, off, wt, copies, lib, together=False):
    """The variation between the cells of a donor as a count with an exposure. If cells differed in size only, S molecules would fall into cells in proportion to size, and e = S (S - 1) w / 2 pairs
    would share one, w = sum of squared relative sizes (as far as they are free, see `_cells`). The squared residuals of the counts tell how many do: e (1 + psi), psi = squared coefficient of
    variation between cells. Copies of one molecule are pairs, too, (copies - 1) / 2 copies for every molecule that is free. All pairs together are a count: never negative, and Poisson if psi = 0, at
    any depth, number and size of cells. Its exposure is what it would be if psi were that of all donors together. Its variance on the log scale is larger by 2 psi (psi + 2 / m) rho / (1 + psi) for
    gamma cells of m molecules, times the squared share of pairs that are no copies. together: only the sums over donors of pairs that are no copies, and of e, for the variance of the donors' means; these are
    ratios of sums over cells (see _cells)."""
    C, (y2, yl) = Counts(st["C"][k], rows, genes, copies[rows]), st["squares"](k)
    Z, curvature = _cell_line(st, k, rows, together)
    if lib is not None:
        both, out = [np.empty(C.shape[1]) for _ in range(2)], [None] * 3 if together else [np.empty(C.shape) for _ in range(3)]
        lib.law_pairs_line_c(*C.shape, *C.native(), _ptr(y2), _ptr(yl), _ptr(Z), _ptr(curvature), *map(_ptr, out), *map(_ptr, both))
        if together:
            return both
        c, le, pc = out
    else:
        at, kd, m = np.ix_(rows, genes), copies[rows][:, None], C.dense()
        S, cross = np.asarray(st["C"][k], dtype=np.float64)[at], yl[at]
        T, b = _left(S, y2[at], cross, Z)
        w, rho = (Z[:, 7:8], Z[:, 8:]) if together else _line_shares(S, cross, Z, curvature)
        e = np.maximum(m * (m - 1.0), 0.0) * w / 2.0
        c, b = (np.where(e > 0.0, x, 0.0) for x in (np.maximum(e + (T - b) / (2.0 * kd ** 2), 0.0), (kd - 1.0) * b / (2.0 * kd ** 2)))
        if together:
            return (c - b).sum(axis=0), e.sum(axis=0)
        typical = np.maximum((c - b).sum(axis=0) / np.maximum(e.sum(axis=0), 1e-300), 0.0)
        psi = np.maximum(np.maximum(np.where(e > 0.0, (c - b) / np.maximum(e, 1e-300), 1.0), typical) - 1.0, 0.0)  # of the donor or of all together, whichever is larger
        here, mean = e * (1.0 + psi), e * typical + b
        pc = (here / np.maximum(here + b, 1e-300)) ** 2 * np.minimum(2.0 * psi * (psi + 2.0 / np.maximum(m * rho, 1e-300)) * rho / (1.0 + psi), 1e3)
        c = np.where(mean > 0.0, c, 0.0)
        with np.errstate(divide="ignore"):
            le = np.log(mean)
    return c, np.ones(len(rows)), le, pc, None if wt is None else wt[np.ix_(rows, genes)]


def _read(st, k, there, genes, rows, inv, head, X, off, wt, copies, cells, spread, lib, brief=False, independent=True):
    """What one comparison of state k is fitted on: counts, sizes, log exposures, variance added within samples (not if brief), weights, log depth.
    there: samples with cells; rows: those of the comparison; inv: the unit of each; head: first row of every unit."""
    at, dep = there[rows], None
    if spread and independent and cells is None and wt is None and off is None and len(head) == len(rows) and lib is not None:
        pairs = _PairTable.make(st, k, at, genes, copies, lib)
        if pairs is not None:
            return pairs, np.ones(len(at)), None, None, None, None
    if cells is None:
        C, L, o, pc, w = _pairs(st, k, at, genes, off, wt, copies, lib) if spread else _exposed(st, k, at, genes, off, wt, copies, lib, brief)
    else:
        state, donor, n = cells
        c = (state == k) & (n > 0)
        where = np.full(len(st["L"][k]), -1)
        where[there] = np.arange(there.size)
        full = np.zeros((there.size, X.shape[1]))
        full[rows] = X[inv]
        rest = np.setdiff1d(np.arange(there.size), rows)  # samples outside this comparison keep levels of their own
        full = np.column_stack([full, np.eye(there.size)[:, rest]])
        C, o, dep = (a[rows] for a in detection_counts(n[c], where[donor[c]], np.asarray(st["C"][k], dtype=np.float64)[np.ix_(there, genes)], full))
        L, pc, o, w = np.ones(rows.size), None, o if off is None else o + off[np.ix_(at, genes)], None if wt is None else wt[np.ix_(at, genes)]
    if len(head) < len(rows):
        C, pc = C.dense() if isinstance(C, Counts) else C, np.log1p(np.outer(*pc)) if isinstance(pc, tuple) else pc
        C, L, o, pc, w, dep = _merge(inv, C, L, o, pc, w, dep, None if dep is None else np.asarray(st["count"][k], dtype=np.float64)[at])
    return C if isinstance(C, Counts) else Counts(C), L, o, pc, w, dep


def _merge(inv, C, L, off, pc, wt, depth=None, cells=None):
    """Repeated samples of one unit become one sample."""
    n = int(inv.max()) + 1
    S = np.zeros((n, len(inv)))
    S[inv, np.arange(len(inv))] = 1.0
    E = L[:, None] * (np.ones_like(C) if off is None else np.exp(off))
    if wt is not None:
        w = wt / np.maximum((S.T @ (S @ (wt * E))) / np.maximum(S.T @ (S @ E), 1e-300), 1e-300)
        wt = (S @ (wt * E)) / np.maximum(S @ E, 1e-300)
        C, E = C * w, E * w
    Eb, Lb = S @ E, S @ L
    pcb = None if pc is None else (S @ (E ** 2 * pc)) / np.maximum(Eb ** 2, 1e-300)
    if depth is not None:
        depth = (S @ (depth * cells.reshape(-1, *[1] * (depth.ndim - 1)))) / np.maximum(S @ cells, 1e-300).reshape(-1, *[1] * (depth.ndim - 1))
    with np.errstate(divide="ignore"):
        return S @ C, Lb, np.log(Eb / Lb[:, None]), pcb, wt, depth


def _estimable(X, q, live, lib):
    """Genes whose tested coefficients can be estimated, with a residual left, from the samples that tell something about them."""
    U, (D, G) = np.ascontiguousarray(X / np.linalg.norm(X, axis=0)), live.shape
    if lib is not None:
        live, ok = np.ascontiguousarray(live, dtype=np.float64), np.empty(G, dtype=np.uint8)
        lib.law_estimable_c(D, G, X.shape[1], q, _ptr(U), _ptr(live), _ptr(ok))
        return ok.astype(bool)
    live, p = live > 0.0, X.shape[1]
    ok, some = np.ones(G, dtype=bool), np.flatnonzero(~live.all(axis=0))
    for s in range(0, some.size, 4096):
        g = some[s:s + 4096]
        A = np.einsum("di,dg,dj->gij", U, live[:, g].astype(np.float64), U)
        full, rest = ((np.linalg.eigvalsh(B) > 1e-9).sum(axis=1) if B.shape[1] else 0 for B in (A, A[:, :p - q, :p - q]))
        ok[g] = (full - rest == q) & (live[:, g].sum(axis=0) > full)
    return ok


def _relative(w):
    """Weights of every gene relative to their mean over the samples that count: only ratios of weights carry meaning."""
    if w is None:
        return None
    top = w.max(axis=0)
    w = w / np.where(top > 0, top, 1.0)
    return w / np.maximum(w.sum(axis=0) / np.maximum((w > 0).sum(axis=0), 1), 1e-300)


def infer(st, states, X0, X1, *, block=None, off=None, wt=None, delta=0.0, cells=None, spread=False, backend="auto"):
    """Differential expression from the sufficient statistics of cell states.

    states: states to use; X0, X1: nuisance and tested columns of the design over all samples; block: unit of every sample when units were sampled repeatedly;
    cells: for 0/1 input (state, sample, detected genes) of every cell; spread: compare the variation between the cells of a donor instead of the level.
    Every state gives one node per comparison that the design offers to its samples; the evidence of a gene is the sum over its nodes."""
    K, (_, D, G) = len(states), st["C"].shape
    X0, X1 = (np.asarray(a, dtype=np.float64).reshape(D, -1) for a in (X0, X1))
    q = X1.shape[1]
    if q > 1 and delta > 0.0:
        raise ValueError("lfc_threshold needs a single tested coefficient (q == 1).")
    lib = _lib(backend)
    # a sample made of several rows is known by the first of them, the same one in every state
    first = {"between": np.arange(D)}
    if block is not None:
        for name, key in (("between", np.asarray(block)[:, None]), ("within", np.column_stack([block, X0, X1]))):
            _, head, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
            first[name] = head[inv.ravel()]
        first["apart"] = first["within"]

    def fit(kind, read, X, dims, back, genes, unit, cluster=None):
        """One node with its genes and samples. read() gives counts, sizes, log exposures, variance added within samples, weights, log depth."""
        C, L, o, pc, w, dep = read()
        if isinstance(C, _PairTable):
            keep = C.prepare(X, dims)
        else:
            w = _relative(w)
            if o is not None and not np.isfinite(o).all():  # no exposure, no information
                here = np.isfinite(o)
                o, w = np.where(here, o, 0.0), here.astype(np.float64) if w is None else _relative(w * here)
            total = C.totals(lib)[0]
            seen = total > 0 if w is None else np.einsum("dg,dg->g", C.dense(), w) > 0
            if w is not None:
                seen &= _estimable(X, dims, w, lib)
            keep = np.flatnonzero(seen)
        if keep.size == 0:
            return None
        node = fit_node(C, np.log(L), X, dims, keep=keep, off=o, pc=pc, wt=w, sizes=not spread, depth=dep, delta=delta / back, unit=unit, samples=D, cluster=cluster, backend=backend)
        for name, f in (("effect", back), ("shrunk", back), ("var", back ** 2)):
            node[name] = node[name] * f
        node.update(kind=kind, q=dims, genes=genes[keep], unit=unit, depth=dep[:, keep] if dep is not None and dep.ndim == 2 else dep)
        if spread:
            return node
        size = np.exp(node["log_size"])
        node["rate"] = node["molecules"] / np.maximum(np.full(keep.size, size.sum()) if o is None else size @ np.exp(o[:, keep]), 1e-300)
        held = None if cells is None else (C.take(keep).dense().astype(np.float32), o[:, keep].astype(np.float32))  # detections are costly to turn into counts a second time

        def again():
            if held is not None:
                return Counts(held[0]), np.ascontiguousarray(held[1], dtype=np.float64)
            C, _, o, *_ = read(brief=True)
            return C.take(keep), None if o is None else np.ascontiguousarray(o[:, keep])

        node["again"] = again
        return node

    def pvalues(group):
        if len(group) == 1:
            e, p = np.zeros(G), np.ones(G)
            e[group[0]["genes"]], p[group[0]["genes"]] = group[0]["evidence"], group[0]["p_own"]
            return e, p
        return summed_pvalues(group, G, backend=backend)

    def effect(group):
        """log2 effect, shrunken effect, standard error, local false sign rate: comparisons weighted by their information."""
        w, b, s, l = np.zeros(G), np.zeros(G), np.zeros(G), np.ones(G)
        for n in group:
            ix, v = n["genes"], 1.0 / n["var"]
            w[ix] += v
            b[ix] += v * n["effect"]
            s[ix] += v * n["shrunk"]
            l[ix] = np.minimum(l[ix], n["lfsr"])
        ok, u = w > 0, np.where(w > 0, w, 1.0)
        return ok, b / u / LN2, s / u / LN2, 1.0 / np.sqrt(u) / LN2, l

    by_state = []
    for k in states:
        group = []
        by_state.append(group)
        there, genes = np.flatnonzero(np.asarray(st["L"][k]) > 0), np.flatnonzero(np.asarray(st["C"][k]).sum(axis=0) > 0)
        if there.size == 0 or genes.size == 0:
            continue
        if spread and not testable(X0[there], X1[there], None if block is None else block[there], replicated=True):
            continue  # one sample's cells, however many, do not show how samples of its arm differ
        known = st.setdefault("copies", {})  # the same for every question asked of these sums
        if cells is None and k not in known:
            known[k] = copies_per_molecule(st, k, lib)
        copies = known[k] if cells is None else None
        blk_there = None if block is None else block[there]
        for kind, rows, inv, head, X, dims, back in comparisons(X0[there], X1[there], blk_there):
            cl_node = None
            if blk_there is not None:
                bk_sub = blk_there[head]
                if any(int(np.sum(bk_sub == bv)) > 1 + dims for bv in np.unique(bk_sub)):
                    cl_node = bk_sub
            node = fit(kind, partial(_read, st, k, there, genes, rows, inv, head, X, off, wt, copies, cells, spread, lib, independent=cl_node is None), X, dims, back, genes, first[kind][there[head]], cluster=cl_node)
            if node is not None:
                group.append(node)

    nodes = [n for group in by_state for n in group]
    out = {name: np.full((K, G), np.nan) for name in ("log2fc", "shrunk", "se", "lfsr", "pval")}
    tested_k = np.zeros((K, G), dtype=bool)
    for i, group in enumerate(by_state):
        for n in group:
            tested_k[i, n["genes"]] = True
    tested = tested_k.any(axis=0)
    fill = np.nan if q > 1 else 0.0
    gene = {"pval": np.ones(G), "pval_global": np.ones(G), "evidence": np.zeros(G), "tested": tested, "log2fc": np.full(G, fill), "shrunk": np.full(G, fill), "peak_log2fc": np.full(G, fill), "se": np.full(G, np.nan), "lfsr": np.full(G, np.nan if q > 1 else 1.0)}
    used = [i for i, group in enumerate(by_state) if group]
    result = {"states": out, "tested_states": tested_k, "gene": gene, "nodes": nodes, "used": used, "q": q, "kinds": {n["kind"] for n in nodes}}
    if not nodes:
        return result
    single = [i for i in used if len(by_state[i]) == 1]
    for i in single:
        out["pval"][i] = 1.0
        out["pval"][i, by_state[i][0]["genes"]] = by_state[i][0]["p_own"]
    for i in used:
        if i not in single:
            out["pval"][i] = pvalues(by_state[i])[1]
    if q == 1:
        best = np.full(G, -1.0)
        for i in used:
            ok, *v = effect(by_state[i])
            for name, a in zip(("log2fc", "shrunk", "se", "lfsr"), v):
                out[name][i, ok] = a[ok]
            e = np.zeros(G)
            for n in by_state[i]:
                e[n["genes"]] += n["evidence"]
            up = ok & (e > best)
            gene["peak_log2fc"][up], best[up] = v[0][up], e[up]
    if len(nodes) == 1:
        gene["evidence"][nodes[0]["genes"]] = nodes[0]["evidence"]
        gene["pval"] = np.where(tested, out["pval"][used[0]], 1.0)
    else:
        gene["evidence"], gene["pval"] = pvalues(nodes)
    # the average over states at one composition for all samples: the mean share of a state among the cells of a sample
    average = [] if spread else nodes
    if len(used) > 1 and not spread:
        average = []
        n_cells = np.asarray(st["count"], dtype=np.float64)[np.asarray(states, dtype=int)]
        share = np.mean((n_cells / np.maximum(n_cells.sum(axis=0), 1.0))[:, n_cells.sum(axis=0) > 0], axis=1)
        for kind in ("within", "between", "apart"):
            part = [(i, n) for i in used for n in by_state[i] if n["kind"] == kind]
            if not part:
                continue
            unit = np.unique(np.concatenate([n["unit"] for _, n in part]))
            place = np.zeros(D, dtype=np.int64)
            place[unit] = np.arange(unit.size)
            link = np.zeros((unit.size, len(part)))
            for a, (_, n) in enumerate(part):
                link[place[n["unit"]], a] = 1.0
            # samples that share no state, not even through others, have no common scale: one level for every connected group
            groups, member = csgraph.connected_components(sparse.csr_matrix(link @ link.T), directed=False)
            heads, inv = np.unique(first[kind], return_inverse=True)
            x0, x1 = (_averaged(a, inv.ravel(), heads)[np.searchsorted(heads, unit)] for a in (X0, X1))
            d = orthogonal_design(np.column_stack([x0, np.eye(groups)[member]]) if groups > 1 else x0, x1, block[unit] if kind == "within" else None)
            if d is None:
                continue
            X, dims, back = d
            C, E, s = standard_average([n for _, n in part], share[[i for i, _ in part]], D, G, lib)
            seen = np.flatnonzero((C[unit].sum(axis=0) > 0) & (E[unit].max(axis=0) > 0))
            dep = None
            if cells is not None:
                dep, pos = np.zeros((D, G)), np.zeros((D, G))
                for a, (_, n) in enumerate(part):
                    dep[np.ix_(n["unit"], n["genes"])] += s[a, n["genes"]] * n["depth"][:, None]
                    pos[np.ix_(n["unit"], n["genes"])] += s[a, n["genes"]]
                dep = (dep / np.maximum(pos, 1e-300))[np.ix_(unit, seen)]
            with np.errstate(divide="ignore"):
                o = np.log(E[np.ix_(unit, seen)])
            values = Counts(C, unit, seen), np.ones(unit.size), o, None, None if wt is None else wt[np.ix_(unit, seen)], dep
            node = fit(kind, lambda brief=False: values, X, dims, back, seen, unit)
            if node is not None:
                average.append(node)
    if average:
        gene["pval_global"] = gene["pval"].copy() if average is nodes else pvalues(average)[1]
        if q == 1:
            ok, *v = effect(average)
            for name, a in zip(("log2fc", "shrunk", "se", "lfsr"), v):
                gene[name][ok] = a[ok]
    else:
        gene["pval_global"] = gene["pval"].copy()
    for n in nodes + average:  # what only the p-values need
        for name in ("E", "lP", "rE", "residual", "again"):
            n.pop(name, None)
    return result
