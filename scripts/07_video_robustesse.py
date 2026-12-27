"""A4, etape 3 : le signal du moment resiste-t-il aux explications simples ?

Controles ajoutes APRES avoir vu les resultats de 06 (donc exploratoires), modele principal,
etudiants separes :
1. decalage circulaire des notes dans chaque etudiant et video : garde la continuite des notes ;
2. paires d'extraits distants de 30 s au plus : une derive lente ne peut presque rien y expliquer ;
3. DAiSEE et Khan et Safa compares sur les memes extraits (bootstrap apparie sur les etudiants) ;
4. part des etudiants dont l'AUROC propre depasse 0,5.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import importlib, time
from commun import *
v6 = importlib.import_module("06_video_moment")
REP, P7, B7 = 5, 2000, 2000


def init(g):
    v6.G_ = g
    v6.MODELES[1:] = []          # modele principal seulement


def pli(a):
    r, tr, te = a
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    S, H, E = (v6.G_[k] for k in "SHE")

    def std(X):
        X = np.where(np.isnan(X), np.nanmedian(X[tr], 0), X)
        return np.clip((X - X[tr].mean(0)) / (X[tr].std(0) + 1e-9), -6, 6)

    def pca(X, k):
        X = np.where(np.isnan(X), np.nanmean(X[tr], 0), X)
        return PCA(k, svd_solver="randomized", random_state=GRAINE).fit(X[tr]).transform(X)
    X = np.hstack([std(S), std(np.hstack([pca(H, 30), pca(E, 15)]))])
    out = []
    for nom, y in v6.G_["cibles"].items():
        a_, b_ = tr[~np.isnan(y[tr])], te[~np.isnan(y[te])]
        f = LogisticRegression(C=0.01, max_iter=500, class_weight="balanced").fit(X[a_], y[a_])
        out.append((nom, r, b_, f.decision_function(X[b_])))
    return out


def proches(d, z, dmax=3):
    """Paires d'extraits (memes etudiant et video) distantes de 1 a dmax extraits."""
    from analyses import paires
    ij = [paires(d, l) for l in range(1, dmax + 1)]
    i, j = np.concatenate([a for a, _ in ij]), np.concatenate([b for _, b in ij])
    return i, j, [np.sign(q[i] - q[j]) for q in z]


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    d, S, H, E, _ = v6.charge()
    s, g = codes(d.etudiant), codes(d.groupe)
    K = s.max() + 1
    cib = {e: ((d[e] <= 1) if e == "Engagement" else (d[e] >= 2)).astype(float).values for e in ETATS}
    k = lire_khan()
    kk = pd.Series(k["New Engagement State"].values,
                   index=k.ClipID.str.strip().str.replace(r"\.\w+$", "", regex=True))
    cib["Khan_non_engage"] = 1 - kk.reindex(d.base).astype(float).values
    rng = np.random.default_rng(GRAINE)          # memes plis que 06
    plis = np.array([(rng.permutation(K) % 5)[s] for _ in range(REP)])
    T = [(r, np.flatnonzero(plis[r] != q), np.flatnonzero(plis[r] == q)) for r in range(REP) for q in range(5)]
    Z = {n: np.full((REP, len(d)), np.nan) for n in cib}
    with ProcessPoolExecutor(4, initializer=init, initargs=(dict(S=S.values, H=H, E=E, cibles=cib),)) as ex:
        for res in ex.map(pli, T):
            for nom, r, te, z in res:
                Z[nom][r, te] = z
    print("modeles %.0f s" % (time.time() - t0), flush=True)
    L, par_etu = [], {}
    for nom, y0 in cib.items():
        v = ~np.isnan(y0)
        dd, y, z = d[v].reset_index(drop=True), y0[v], Z[nom][:, v]
        ss, gg = s[v], codes(g[v])
        G = gg.max() + 1
        o = np.lexsort((dd.extrait.values, gg))           # ordre du temps dans chaque groupe
        n = np.bincount(gg)
        deb = np.r_[0, np.cumsum(n)[:-1]]
        rang = np.arange(len(o)) - deb[gg[o]]
        calc = [v6.prepare_auc(q, gg, G) for q in z]
        intra = lambda y: np.mean([(lambda c: c[0].sum() / c[1].sum())(f(y)) for f in calc])
        i, j, sg = proches(dd, z)
        sg = np.mean(sg, 0)

        def proche(y):
            e = y[i] - y[j]
            m = e != 0
            return .5 + .5 * (e[m] * sg[m]).mean()
        obs = intra(y), proche(y)
        nul = np.empty((P7, 2))
        for b in range(P7):
            dec = np.floor(rng.random(G) * (n - 1)).astype(int) + 1      # decalage non nul
            dec = np.where(n > 1, dec, 0)
            yp = np.empty_like(y)
            yp[o] = y[o][deb[gg[o]] + (rang + dec[gg[o]]) % n[gg[o]]]
            nul[b] = intra(yp), proche(yp)
        # bootstrap etudiants
        sgp = np.zeros(G, int); sgp[gg] = ss
        c_ = np.mean([f(y)[0] for f in calc], 0); w_ = calc[0](y)[1]
        a_s, b_s = np.bincount(sgp, c_, K), np.bincount(sgp, w_, K)
        par_etu[nom] = (a_s, b_s)
        e = y[i] - y[j]; m = e != 0
        p_s, q_s = np.bincount(ss[i][m], .5 + .5 * (e * sg)[m], K), np.bincount(ss[i][m], minlength=K)
        W = np.random.default_rng(GRAINE).multinomial(K, np.full(K, 1 / K), B7)
        bo = [(W @ a_s) / (W @ b_s), (W @ p_s) / (W @ q_s)]
        for q, mes in enumerate(("intra_video_toutes_paires", "intra_video_30_s_au_plus")):
            lo, hi = ic(bo[q])
            L.append(dict(note=nom, mesure=mes, auroc=obs[q], ic95_bas=lo, ic95_haut=hi,
                          decalage_moyenne=nul[:, q].mean(), decalage_p97_5=np.percentile(nul[:, q], 97.5),
                          p_decalage=(1 + (nul[:, q] >= obs[q]).sum()) / (P7 + 1)))
        ok = b_s >= 50
        L.append(dict(note=nom, mesure="part_etudiants_auroc_sup_0_5", auroc=(a_s[ok] / b_s[ok] > .5).mean(),
                      etudiants=int(ok.sum())))
    # comparaison appariee, memes extraits : scores DAiSEE evalues sur les extraits de Khan et Safa
    v = ~np.isnan(cib["Khan_non_engage"])
    gg = codes(g[v]); G = gg.max() + 1
    sgp = np.zeros(G, int); sgp[gg] = s[v]
    r = {}
    for nom in ("Engagement", "Khan_non_engage"):
        y = cib[nom][v]
        f = [v6.prepare_auc(q[v], gg, G)(y) for q in Z[nom]]
        r[nom] = np.bincount(sgp, np.mean([a for a, _ in f], 0), K), np.bincount(sgp, f[0][1], K)
    W = np.random.default_rng(GRAINE).multinomial(K, np.full(K, 1 / K), B7)
    auc = lambda c, w: (w @ c[0]) / (w @ c[1])
    un = np.ones(K)
    di = auc(r["Khan_non_engage"], W) - auc(r["Engagement"], W)
    lo, hi = ic(di)
    L.append(dict(note="Engagement", mesure="memes_extraits_que_Khan", auroc=auc(r["Engagement"], un)))
    L.append(dict(note="Khan_non_engage", mesure="memes_extraits_que_Khan", auroc=auc(r["Khan_non_engage"], un)))
    L.append(dict(note="Khan_moins_Engagement", mesure="difference_memes_extraits", auroc=auc(r["Khan_non_engage"], un) - auc(r["Engagement"], un),
                  ic95_bas=lo, ic95_haut=hi))
    T = pd.DataFrame(L)
    T.to_csv(TABLEAUX / "A4_robustesse.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 220)
    print(T.round(4).to_string(index=False)); print("%.0f s" % (time.time() - t0))
