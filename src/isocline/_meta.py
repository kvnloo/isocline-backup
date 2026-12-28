"""Joint tests of disjoint feature panels with explicit genomic locus correspondence.

A feature is a sum of molecule counts, not a set of names to be matched by spelling.
A declared bundle of loci cannot be broken apart from that sum.  We keep the finest
coarsening that assigns every feature in a connected set to the same family, then
compare only observations of *the same subset* of a family.  An unlinked feature
belongs only to the study in which it was observed.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
import json
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import sparse, special, stats

from .api import de, IsoclineResult


@dataclass
class MetaResult:
    """One row per support, a complete feature map, and the independent study fits."""
    table: pd.DataFrame
    feature_map: pd.DataFrame
    studies: dict[str, IsoclineResult]


def _key(study, loci):
    # Unlike a joined string, a JSON array is unambiguous even if the input names
    # contain separator characters.  Private and public labels are disjoint.
    return json.dumps([study, *loci], ensure_ascii=False, separators=(',', ':'))


def _plan(panels, links):
    """Union overlapping locus sets without assigning a molecule to two units."""
    parent, size, atoms = {}, {}, {}

    def root(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def join(a, b):
        a, b = root(a), root(b)
        if a == b:
            return
        if size[b] > size[a]:
            a, b = b, a
        parent[b] = a
        size[a] += size[b]

    for study, local in panels.items():
        if len(set(local)) != len(local) or not all(isinstance(x, str) and x for x in local):
            raise ValueError('Each study needs distinct, nonempty string feature IDs')
        for name in local:
            key = study, name
            ids = links.get(key)
            if ids is None:
                atoms[key] = ()
                continue
            ids = (ids,) if isinstance(ids, str) else tuple(ids)
            if not ids or not all(isinstance(x, str) and x for x in ids):
                raise ValueError(f'Expected nonempty locus IDs for {key!r}')
            ids = atoms[key] = tuple(sorted(set(ids)))
            for x in ids:
                parent.setdefault(x, x)
                size.setdefault(x, 1)
                join(x, ids[0])
    unknown = set(links).difference(atoms)
    if unknown:
        raise ValueError(f'Unknown study or feature in links: {next(iter(unknown))!r}')

    present, family = defaultdict(set), defaultdict(list)
    for (s, _), ids in atoms.items():
        if ids:
            present[s, root(ids[0])].update(ids)
    for x in parent:
        family[root(x)].append(x)
    support = {k: _key(None, sorted(v)) for k, v in present.items()}
    members = {k: _key(None, sorted(v)) for k, v in family.items()}
    answer = []
    for (s, f), ids in atoms.items():
        if ids:
            r = root(ids[0])
            group, unit = members[r], support[s, r]
        else:
            group = unit = _key(s, [f])
        answer.append((s, f, ids, group, unit))
    return pd.DataFrame(answer, columns=['study', 'feature', 'loci', 'family', 'gene'])


def _coarsen(X, labels):
    """Every raw column contributes once.  Do not create a zero-padded union."""
    if not hasattr(X, 'shape') or len(X.shape) != 2 or X.shape[1] != len(labels):
        raise ValueError('Each matrix needs one column per feature')
    if sparse.issparse(X):
        a = X.tocoo(copy=False)
        values = a.data
    else:
        values = a = np.asarray(X)
    if values.dtype.kind not in 'biuf' or not np.isfinite(values).all() or np.any(values < 0) or np.any(values != np.rint(values)):
        raise ValueError('Use raw nonnegative integer counts before coarsening')
    a = a.astype(np.float64, copy=False)
    depth = np.asarray(a.sum(axis=1)).ravel()
    if np.any(depth >= 2 ** (np.finfo(np.float64).nmant + 1)):
        raise ValueError('A row total is too large for exact float64 arithmetic')
    codes, keys = pd.factorize(labels, sort=True)
    H = sparse.csr_matrix((np.ones(len(codes)), codes, np.arange(len(codes)+1)), shape=(len(codes), len(keys)))
    Y = (a.tocsr() @ H).tocsr() if sparse.issparse(a) else (H.T @ a.T).T
    if sparse.issparse(Y):
        Y.sort_indices()
    if not np.array_equal(depth, np.asarray(Y.sum(axis=1)).ravel()):
        raise ArithmeticError('Feature coarsening changed molecule totals')
    return Y, np.asarray(keys)


def _combine(fits):
    """Fisher's global null and Bonferroni partial conjunction, over observed tests only."""
    rows = pd.concat([f.table.assign(study=s) for s, f in fits.items()], ignore_index=True)
    code, keys = pd.factorize(rows.gene, sort=True)
    g = len(keys)
    seen = np.bincount(code, minlength=g)
    ok = np.isfinite(rows.se.values) & (rows.se.values > 0.)
    p, b, j = rows.pval.values[ok], rows.log2fc.values[ok], code[ok]
    if not (np.isfinite(p) & (p >= 0) & (p <= 1) & np.isfinite(b)).all():
        raise ArithmeticError('Invalid result for an estimable feature')
    def total(x):
        return np.bincount(j, weights=x, minlength=g)
    times = np.bincount(j, minlength=g)
    active, repeated = times > 0, times >= 2
    with np.errstate(divide='ignore'):
        logp = -np.log(p)
    q, rep = np.full(g, np.nan), np.full(g, np.nan)
    q[active] = special.gammaincc(times[active], total(logp)[active])
    # A singleton recovers the native study p-value, including an exact zero.
    single = times[j] == 1
    q[j[single]] = p[single]
    order = np.lexsort((p, j))
    rep[repeated] = np.minimum(1., (times[repeated]-1.) * p[order[np.cumsum(times)[repeated]-times[repeated]+1]])
    def bh(x):
        use = np.isfinite(x)
        y = x.copy()
        if use.any():
            y[use] = stats.false_discovery_control(x[use], method='bh')
        return y
    # Descriptive precision-weighted mean, NOT the null tested by Fisher.
    w = rows.se.values[ok] ** -2
    mean = np.full(g, np.nan)
    mean[active] = total(w*b)[active] / total(w)[active]
    pos, neg = total(b > 0).astype(int), total(b < 0).astype(int)
    return pd.DataFrame(dict(gene=keys, measured=seen, tested=times, positive=pos, negative=neg,
                             mean_log2fc=mean, pval=q, padj=bh(q),
                             pval_two_studies=rep, padj_two_studies=bh(rep)))


def _normalize_links(links):
    if links is None:
        return {}
    if isinstance(links, pd.DataFrame):
        cols = list(links.columns)
        if not {'study', 'feature', 'locus'}.issubset(cols):
            raise ValueError("DataFrame links must contain columns 'study', 'feature', and 'locus'")
        out = defaultdict(list)
        for s, f, loc in zip(links['study'], links['feature'], links['locus']):
            out[(str(s), str(f))].append(str(loc))
        return {k: tuple(v) for k, v in out.items()}
    return links


def _oriented_fit(obj, donor_key, formula, contrast, block, strata_key, lfc_threshold, backend):
    """Fit one direction in design order; orient every signed output on return.

    Integrating a likelihood on a numerical grid twice, once per direction,
    can move the posterior mean by more than roundoff. The test is two-sided;
    which level is printed first must not change the fitted contrast.
    """
    factor, numerator, denominator = contrast
    levels = pd.Categorical(obj.obs[factor]).categories.astype(str)
    if not levels.is_unique:
        raise ValueError('Contrast levels must be distinguishable by their string labels')
    i, j = levels.get_indexer([numerator, denominator])
    if min(i, j) < 0:
        raise ValueError('Both contrast levels must occur in every study')
    reverse = i < j
    direction = (factor, denominator, numerator) if reverse else contrast
    fit = de(obj, donor_key, formula, direction, block=block, strata_key=strata_key, lfc_threshold=lfc_threshold, backend=backend)
    if reverse:
        for c in ('log2fc', 'log2fc_shrunk', 'peak_log2fc', 'stat'):
            fit.table[c] = -fit.table[c]
        if fit.stratum_log2fc is not None:
            fit.stratum_log2fc = -fit.stratum_log2fc
            fit.stratum_log2fc_shrunk = -fit.stratum_log2fc_shrunk
        fit.diagnostics['contrast_cols'] = [f'{factor}:{numerator}_vs_{denominator}']
    return fit


def meta_de(studies, donor_key, formula, contrast, *, links=None, block=None, strata_key=None, lfc_threshold=0.0, backend='auto'):
    """Test independent raw count studies with partially overlapping annotations.

    `studies` maps distinct study names to in-memory AnnData-like objects. Use
    one row per donor for bulk. `donor_key` is the sample column; `block`, if
    given, identifies repeated samples from a donor. Donor IDs must be globally
    unambiguous. `contrast` is (factor, numerator, denominator), with the same
    biological meaning in each study. Each study must identify that comparison.

    `links[(study, local_feature)]` is a string locus ID or a set of such IDs.
    Missing links stay private, even for identical spellings. Loci must denote
    the same measurement across studies. Multiple columns pooled into a locus
    must count disjoint molecules. The map cannot correct overlapping reads,
    genome-build mismatches, or a misdeclared or missing correspondence.

    Each study is fitted separately on its entire measured panel. `pval` tests
    no change in *any* study. `pval_two_studies` tests change in at most one
    study, irrespective of direction. Both inherit the validity of the input
    p-values; the former requires independent studies. Neither is a test of a
    common effect or a direction. Each family is BH-adjusted separately.
    A feature not measured in a study contributes neither a count nor a test.
    """
    if not studies or not all(isinstance(s, str) and s for s in studies):
        raise ValueError('Supply named studies')
    if not (isinstance(contrast, tuple) and len(contrast) == 3 and all(isinstance(x, str) for x in contrast)):
        raise ValueError('Use an oriented (factor, numerator, denominator) contrast')
    if contrast[1] == contrast[2]:
        raise ValueError('Identical contrast levels')
    order = sorted(studies)
    panels = {s: list(studies[s].var_names) for s in order}
    bridge = _plan(panels, _normalize_links(links))
    owners = set()
    for s in order:
        ids = studies[s].obs[donor_key if block is None else block]
        if ids.isna().any():
            raise ValueError('Every donor needs an ID')
        here = set(ids.astype(str))
        if owners.intersection(here):
            raise ValueError('A donor ID occurs in multiple studies; independence is required')
        owners.update(here)
    results = {}
    for s, rows in bridge.groupby('study', sort=True):
        a = studies[s]
        x, var = _coarsen(a.X, rows.gene)
        obj = SimpleNamespace(X=x, obs=a.obs, obs_names=a.obs.index, var_names=var, n_vars=len(var))
        results[s] = _oriented_fit(obj, donor_key, formula, contrast, block, strata_key, lfc_threshold, backend)
    return MetaResult(_combine(results), bridge, results)
