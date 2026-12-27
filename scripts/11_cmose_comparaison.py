"""CMOSE : mesures strictement comparables a A1 et A3 de DAiSEE, et effet apparie du decoupage (apres 10).

Ajoute apres avoir vu les resultats de 10 ; memes modeles que 10.
Plis "communs" identiques a 10 ; plis "separes" retires au sort (AUROC globale 0,670 ici, 0,653 dans 10).
"""
import importlib, time
from commun import *
m = importlib.import_module("10_cmose")
from analyses import moyenne_sans_soi, auroc_ponderee


def part_etu(y, s, w=None):
    """Composante etudiant corrigee du hasard (moments, un facteur), et eta carre."""
    K = s.max() + 1
    n, S, T = np.bincount(s, minlength=K).astype(float), np.bincount(s, y, K), np.bincount(s, y * y, K)
    w = np.ones(K) if w is None else w
    N, k = w @ n, w.sum()
    c = (w @ S) ** 2 / N
    ssb, sst = w @ (S ** 2 / n) - c, w @ T - c
    e = (sst - ssb) / (N - k)
    b = max(0, (ssb - (k - 1) * e) / (N - (w @ n ** 2) / N))
    return b / (b + e), ssb / sst


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    d, X, N, _ = m.charge()
    rng = np.random.default_rng(GRAINE + 1)
    L = []

    def ajoute(jeu, mesure, est, bt=None):
        lo, hi = ic(bt) if bt is not None else (np.nan, np.nan)
        L.append(dict(jeu=jeu, mesure=mesure, estimation=est, ic95_bas=lo, ic95_haut=hi))

    D = lire_daisee()
    for jeu, y, s in (("CMOSE", d.y.values.astype(float), d.etu.values),
                      ("DAiSEE", D.Engagement.values.astype(float), codes(D.etudiant))):
        K = s.max() + 1
        W = rng.multinomial(K, np.full(K, 1 / K), size=2000).astype(float)
        P = np.array([part_etu(y, s, w) for w in W])
        o = part_etu(y, s)
        ajoute(jeu, "part_etudiant_note_finale_corrigee", o[0], P[:, 0])
        ajoute(jeu, "eta2_etudiant_note_finale", o[1], P[:, 1])
        c = (y <= 1)
        sc = moyenne_sans_soi(c.astype(float), s)
        ajoute(jeu, "auroc_etudiant_connu_taux_sans_extrait", auroc(c, sc),
               np.concatenate([auroc_ponderee(c, sc, w[:, s]) for w in np.array_split(W, 10)]))

    v = d.i3d.values
    dv, Xv, s = d[v].reset_index(drop=True), X[v], codes(d.etu.values[v])
    y = (dv.y.values <= 1).astype(float)
    r10 = np.random.default_rng(GRAINE)
    plis = {k: p for k, p in m.fait_plis(s, dv.seance.values, r10, m.REP).items() if k != "seances_separees"}
    with ProcessPoolExecutor(4, initializer=m.init, initargs=(dict(X=Xv, y=y),)) as ex:
        Z = m.predit(ex, plis, "y")
    K = s.max() + 1
    idx = [np.flatnonzero(s == k) for k in range(K)]

    def mesures(sel, g):
        r = {}
        for dec in plis:
            a = [(m.rapport(m.prepare_auc(z[sel], p[sel], 5)(y[sel])),
                  m.rapport(m.prepare_auc(z[sel], g * 5 + p[sel], 5 * K)(y[sel]))) for z, p in zip(Z[dec], plis[dec])]
            r[dec] = np.mean(a, 0)
        return np.r_[r["etudiants_communs"] - r["etudiants_separes"], r["etudiants_communs"], r["etudiants_separes"]]

    o = mesures(np.arange(len(y)), s)
    B = []
    for _ in range(500):
        t = rng.integers(0, K, K)
        B.append(mesures(np.concatenate([idx[k] for k in t]), np.repeat(np.arange(K), [len(idx[k]) for k in t])))
    B = np.array(B)
    B = np.column_stack([B, B[:, 0] - B[:, 1]])
    o = np.r_[o, o[0] - o[1]]
    for k, nom in ((0, "gain_communs_moins_separes_total"), (1, "gain_communs_moins_separes_intra"),
                   (6, "gain_total_moins_gain_intra")):
        ajoute("CMOSE", nom, o[k], B[:, k])
    print("rappel de 10 (communs total, intra ; separes total, intra) :", o[2:6].round(4))
    T = pd.DataFrame(L)
    print(T.round(3).to_string(index=False))
    T.to_csv(TABLEAUX / "CMOSE_comparaison.csv", index=False, float_format="%.5f")
    print("%.0f s" % (time.time() - t0))