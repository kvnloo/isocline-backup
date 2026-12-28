"""The average over cell states learns how much donors vary from genes of like expression."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

import isocline
from anndata import AnnData


def test_average_over_states_is_calibrated_when_genes_change():
    """4 v 4 donors, two cell types, a tenth of the genes fourfold up. Fitted relative to its own mean rate, a gene used to be compared with genes that happened to have its sample variance."""
    false, small = 0, []
    for seed in range(777, 783):
        r = np.random.default_rng(seed)
        D, per, G = 8, 300, 1000
        d = np.repeat(np.arange(D), per)
        case, kind = (d >= D // 2).astype(int), np.arange(D * per) % 2
        marker, change = np.zeros(G), np.zeros(G)
        base = r.normal(-6.5, 1.0, G)
        marker[100:300], change[:100] = r.choice([-1.0, 1.0], 200) * 1.5, np.log(4.0)
        rate = np.exp(base + np.outer(kind, marker) + np.outer(case, change) + r.normal(0.0, 0.15, (D, G))[d])
        Y = sp.csr_matrix(r.poisson(2000.0 * rate / rate.sum(axis=1, keepdims=True)).astype(np.float32))
        obs = pd.DataFrame({"d": [f"D{i}" for i in d], "c": pd.Categorical(np.where(case, "B", "A"), ["A", "B"]), "k": kind.astype(str)}, index=[f"c{i}" for i in range(len(d))])
        p = isocline.de(AnnData(X=Y, obs=obs), "d", "~ c", "c[T.B]", strata_key="k").table["pval_global"].to_numpy()
        order = np.argsort(p)
        n = np.max(np.r_[0, np.flatnonzero(p[order] <= 0.05 * np.arange(1, G + 1) / G) + 1])
        assert np.mean(np.isin(np.arange(100), order[:n])) == 1.0
        false += int(np.sum(order[:n] >= 100))
        small.append(p[100:])
    assert false <= 40  # 5% of 700 calls would be 35; it was 64
    assert np.mean(np.concatenate(small) < 0.005) < 0.0075
