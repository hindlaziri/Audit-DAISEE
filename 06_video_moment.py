"""A4, etape 2 : la video predit-elle le moment, ou seulement l'etudiant ?

CHOIX FIXES AVANT DE VOIR LES RESULTATS
- Mesure principale : AUROC a l'interieur de chaque etudiant (paires d'extraits du meme etudiant),
  etudiants de test absents de l'entrainement, modele "logistique, toutes mesures".
  4 notes, correction de Holm sur ces 4 tests. Le reste est exploratoire.
- Cibles : comme A3 (engagement <= 1 ; autres etats >= 2).
- p : cibles melangees dans chaque etudiant et video, scores fixes. IC : bootstrap sur les etudiants.
- Temoins : notes de Khan et Safa (memes videos) ; continuite des mesures a 10 s ; reconnaissance
  de l'etudiant d'une video a l'autre.
Usage : python 06_video_moment.py [--partiel]   (--partiel : essai du code, n'ecrit aucun tableau)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys, time, warnings
from analyses import paires
from commun import *

MES = RACINE / "donnees" / "mesures_video"
PARTIEL = "--partiel" in sys.argv
REP = 2 if PARTIEL else 5
B4, P4 = 1000, 2000
MODELES = ["logistique_toutes_mesures", "logistique_mesures_simples",
           "logistique_centree_par_etudiant", "arbres_toutes_mesures"]
PRINCIPAL = MODELES[0]


def charge():
    d = lire_daisee()
    r = [np.load(f) for f in sorted(MES.glob("??????.npz"))]
    noms = [str(x) for x in r[0]["noms"]]
    cid = np.concatenate([z["ClipID"] for z in r])
    S = pd.DataFrame(np.concatenate([z["simples"] for z in r]), columns=noms)
    H = np.concatenate([z["hog_moy"] for z in r])
    E = np.concatenate([z["hog_et"] for z in r])
    pos = pd.Series(np.arange(len(cid)), index=cid).reindex(d.ClipID)
    ok = pos.notna().values
    if not PARTIEL and not ok.all():
        raise SystemExit("Extraits sans mesures : %d" % (~ok).sum())
    d, i = d[ok].reset_index(drop=True), pos[ok].astype(int).values
    S, H, E = S.iloc[i].reset_index(drop=True), H[i], E[i]
    lisible = S.images.notna().values
    d, S, H, E = d[lisible].reset_index(drop=True), S[lisible].reset_index(drop=True), H[lisible], E[lisible]
    # nombre d'images et duree : format du fichier, pas comportement
    S = S.drop(columns=["images", "duree_s"])
    for c in S.columns:
        if c.startswith("mouv") or c.endswith("_et") or "deplacement" in c:
            S[c] = np.log1p(S[c])
    S["visage_absent"] = np.isnan(H).any(1).astype(float)
    return d, S, H, E, int((~lisible).sum())


def centre(X, s):
    """Retire a chaque mesure sa moyenne chez l'etudiant (aucune note utilisee)."""
    X = pd.DataFrame(X)
    return (X - X.groupby(s).transform("mean")).values


def scores_pli(a):
    """Un pli : reduction, standardisation et modeles ajustes sur l'entrainement seulement."""
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    warnings.filterwarnings("ignore")
    r, dec, q, tr, te = a
    S, H, E, s, cibles = G_["S"], G_["H"], G_["E"], G_["s"], G_["cibles"]

    def std(X):
        m = np.nanmedian(X[tr], 0)
        X = np.where(np.isnan(X), m, X)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        return np.clip((X - mu) / sd, -6, 6)

    def pca(X, k):
        X = np.where(np.isnan(X), np.nanmean(X[tr], 0), X)
        p = PCA(k, svd_solver="randomized", random_state=GRAINE).fit(X[tr])
        return p.transform(X)

    A = std(S)
    T = np.hstack([A, std(np.hstack([pca(H, 30), pca(E, 15)]))])
    X = {MODELES[0]: T, MODELES[1]: A, MODELES[2]: std(centre(T, s)), MODELES[3]: T}
    out = []
    for nom, y in cibles.items():
        v = ~np.isnan(y)
        a_, b_ = tr[v[tr]], te[v[te]]
        for m in (MODELES if dec == "separes" else [PRINCIPAL]):
            if m == MODELES[3]:
                f = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_leaf_nodes=15,
                                                   l2_regularization=1.0, class_weight="balanced",
                                                   early_stopping=False, random_state=GRAINE)
            else:
                f = LogisticRegression(C=0.01, max_iter=500, class_weight="balanced")
            f.fit(X[m][a_], y[a_])
            z = f.decision_function(X[m][b_])
            out.append((nom, dec, m, r, q, b_, z))
    return out


def init(g):
    global G_
    G_ = g


def paires_auc(y, z, g, G):
    """Gagnees (ex aequo = 1/2) et nombre de paires, par groupe."""
    return prepare_auc(z, g, G)(y)


def prepare_auc(z, g, G):
    """Trie les scores une fois ; la fonction rendue s'applique a toute permutation des cibles."""
    o = np.lexsort((z, g))
    g, z = g[o], z[o]
    bloc = np.r_[True, (g[1:] != g[:-1]) | (z[1:] != z[:-1])]
    ib = np.cumsum(bloc) - 1
    gb = g[bloc]
    deb = np.r_[True, gb[1:] != gb[:-1]]
    nb, rang = np.bincount(ib), np.cumsum(deb) - 1

    def calcule(y):
        pos = np.bincount(ib, y[o].astype(float))
        neg = nb - pos
        cn = np.cumsum(neg) - neg
        num = np.bincount(gb, pos * (cn - cn[deb][rang] + neg / 2), G)
        return num, np.bincount(gb, pos, G) * np.bincount(gb, neg, G)
    return calcule


def bilan(a):
    """AUROC totale, intra-etudiant, intra-video et entre etudiants pour un jeu de scores hors entrainement."""
    nom, dec, m, y, Z, plis, s, g, graine = a
    rng = np.random.default_rng(graine)
    n, R = len(y), len(Z)
    K, Gg = s.max() + 1, g.max() + 1

    m_ = 1 if dec == "separes" else 10       # etudiants communs : comparer dans un meme pli
    calc = [[prepare_auc(z, k, n_) for k, n_ in ((pl, 5), (s * m_ + pl * (m_ > 1), K * m_),
                                               (g * m_ + pl * (m_ > 1), Gg * m_))] for z, pl in zip(Z, plis)]

    def tout(y):
        # total : paires d'un meme pli, les plis ayant chacun leur modele
        r = [[(lambda c: c[0].sum() / c[1].sum())(f(y)) for f in fs] for fs in calc]
        return np.mean(r, 0)

    obs = tout(y)
    # score remplace par sa moyenne chez l'etudiant : ce que la seule identite apporte
    ent = []
    for z, pl in zip(Z, plis):
        k = s * 10 + pl
        mz = (np.bincount(k, z, K * 10) / np.maximum(np.bincount(k, minlength=K * 10), 1))[k]
        a_, b_ = paires_auc(y, mz, pl, pl.max() + 1)
        ent.append(a_.sum() / b_.sum())
    # permutations dans chaque etudiant et video (un seul passage de rangs par repetition)
    ordre = np.argsort(g, kind="stable")
    nul = np.empty((P4, 3))
    for i in range(P4):
        p = np.lexsort((rng.random(n), g))
        yp = np.empty_like(y)
        yp[ordre] = y[p]
        nul[i] = tout(yp)
    # bootstrap etudiants
    idx = [np.flatnonzero(s == k) for k in range(K)]
    par_s = [paires_auc(y, z, s if dec == "separes" else s * 10 + pl, K if dec == "separes" else K * 10)
             for z, pl in zip(Z, plis)]
    if dec != "separes":
        par_s = [(a_.reshape(K, 10).sum(1), b_.reshape(K, 10).sum(1)) for a_, b_ in par_s]
    par_g = [paires_auc(y, z, g if dec == "separes" else g * 10 + pl, Gg if dec == "separes" else Gg * 10)
             for z, pl in zip(Z, plis)]
    if dec != "separes":
        par_g = [(a_.reshape(Gg, 10).sum(1), b_.reshape(Gg, 10).sum(1)) for a_, b_ in par_g]
    sg = np.zeros(Gg, int)
    sg[g] = s
    bt = np.empty((B4, 3))
    for b in range(B4):
        t = rng.integers(0, K, K)
        w = np.bincount(t, minlength=K).astype(float)
        sel = np.concatenate([idx[k] for k in t])
        u = b % R
        a_, b_ = paires_auc(y[sel], Z[u][sel], plis[u][sel], plis[u].max() + 1)
        bt[b] = (a_.sum() / b_.sum(), np.mean([(w @ c) / (w @ e) for c, e in par_s]),
                 np.mean([(w[sg] @ c) / (w[sg] @ e) for c, e in par_g]))
    L = []
    for j, mes in enumerate(["total", "intra_etudiant", "intra_etudiant_et_video"]):
        lo, hi = ic(bt[:, j])
        L.append(dict(note=nom, decoupage=dec, modele=m, mesure=mes, auroc=obs[j], ic95_bas=lo, ic95_haut=hi,
                      permutation_moyenne=nul[:, j].mean(), permutation_p97_5=np.percentile(nul[:, j], 97.5),
                      p=(1 + (nul[:, j] >= obs[j]).sum()) / (P4 + 1), extraits=n, positifs=int(y.sum()),
                      etudiants=K, etudiants_avec_les_deux_cas=int((par_s[0][1] > 0).sum())))
    L.append(dict(note=nom, decoupage=dec, modele=m, mesure="entre_etudiants_score_moyen", auroc=np.mean(ent),
                  extraits=n, positifs=int(y.sum()), etudiants=K))
    return L


def temoins(d, S, H):
    """Continuite des mesures a 10-30 s, et reconnaissance de l'etudiant d'une video a l'autre."""
    from sklearn.decomposition import PCA
    g, L = codes(d.groupe), []
    X = S.fillna(S.median())
    Hc = PCA(30, random_state=GRAINE).fit_transform(np.where(np.isnan(H), np.nanmean(H, 0), H))
    for c in X.columns:
        x = X[c].values
        for l in (1, 2, 3):
            i, j = paires(d, l)
            n = np.maximum(np.bincount(g[i], minlength=g.max() + 1), 1)
            a = x[i] - (np.bincount(g[i], x[i], g.max() + 1) / n)[g[i]]
            b = x[j] - (np.bincount(g[i], x[j], g.max() + 1) / n)[g[i]]
            q = np.sqrt((a * a).sum() * (b * b).sum())
            L.append(dict(temoin="correlation_intra_groupe", mesure=c, ecart_s=10 * l,
                          valeur=(a * b).sum() / q if q > 0 else np.nan))
    F = np.hstack([X.values, Hc])
    F = (F - F.mean(0)) / (F.std(0) + 1e-9)
    M = pd.DataFrame(F).groupby([d.etudiant.values, d.video.values]).mean()
    v1, v2 = M.xs(1, level=1), M.xs(2, level=1)
    com = v1.index.intersection(v2.index)
    D = ((v2.loc[com].values[:, None] - v1.loc[com].values[None]) ** 2).sum(2)
    L.append(dict(temoin="etudiant_reconnu_video2_vers_video1", mesure="toutes", ecart_s=np.nan,
                  valeur=(D.argmin(1) == np.arange(len(com))).mean()))
    L.append(dict(temoin="idem_au_hasard", mesure="toutes", ecart_s=np.nan, valeur=1 / len(com)))
    return pd.DataFrame(L)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    from sklearn.model_selection import KFold
    t0 = time.time()
    d, S, H, E, illisibles = charge()
    print(len(d), "extraits,", d.etudiant.nunique(), "etudiants ; videos illisibles :", illisibles,
          "; sans visage :", int(S.visage_absent.sum()), flush=True)
    s, g = codes(d.etudiant), codes(d.groupe)
    K = s.max() + 1
    cib = {e: ((d[e] <= 1) if e == "Engagement" else (d[e] >= 2)).astype(float).values for e in ETATS}
    k = lire_khan()
    kk = pd.Series(k["New Engagement State"].values,
                   index=k.ClipID.str.strip().str.replace(r"\.\w+$", "", regex=True))
    cib["Khan_non_engage"] = 1 - kk.reindex(d.base).astype(float).values
    assert set(np.unique(cib["Khan_non_engage"][~np.isnan(cib["Khan_non_engage"])])) == {0.0, 1.0}
    print("Khan : %d extraits, %.1f %% non engages" % (kk.reindex(d.base).notna().sum(),
                                                     100 * np.nanmean(cib["Khan_non_engage"])))
    taches = []
    rng = np.random.default_rng(GRAINE)
    plis = {"separes": np.empty((REP, len(d)), int), "communs": np.empty((REP, len(d)), int)}
    for r in range(REP):
        plis["separes"][r] = (rng.permutation(K) % 5)[s]
        for q, (_, te) in enumerate(KFold(5, shuffle=True, random_state=GRAINE + r).split(d)):
            plis["communs"][r, te] = q
        for dec in plis:
            for q in range(5):
                taches.append((r, dec, q, np.flatnonzero(plis[dec][r] != q), np.flatnonzero(plis[dec][r] == q)))
    G_ = dict(S=S.values, H=H, E=E, s=s, cibles=cib)
    sc = {}
    nproc = 1 if PARTIEL else 4
    with ProcessPoolExecutor(nproc, initializer=init, initargs=(G_,)) as ex:
        for res in ex.map(scores_pli, taches):
            for nom, dec, m, r, q, te, z in res:
                sc.setdefault((nom, dec, m), np.full((REP, len(d)), np.nan))[r, te] = z
        print("modeles : %.0f s" % (time.time() - t0), flush=True)
        jobs = []
        for n_, ((nom, dec, m), Z) in enumerate(sc.items()):
            v = ~np.isnan(cib[nom])
            assert not np.isnan(Z[:, v]).any()
            jobs.append((nom, dec, m, cib[nom][v], Z[:, v], plis[dec][:, v], codes(s[v]), codes(g[v]), GRAINE + n_))
        if PARTIEL:
            P4, jobs = 100, jobs[:3]
            T = pd.DataFrame([l for j in jobs for l in bilan(j)])
        else:
            T = pd.DataFrame([l for b in ex.map(bilan, jobs) for l in b])
    pr = T[(T.decoupage == "separes") & (T.modele == PRINCIPAL) & (T.mesure == "intra_etudiant") & T.note.isin(ETATS)]
    o = pr.sort_values("p").index
    T.loc[o, "p_holm"] = np.minimum(1, np.maximum.accumulate(T.loc[o, "p"].values * np.arange(len(o), 0, -1)))
    W = temoins(d, S, H)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(T[["note", "decoupage", "modele", "mesure", "auroc", "ic95_bas", "ic95_haut", "permutation_moyenne", "p", "p_holm"]].round(4).to_string(index=False))
    print(W.pivot_table(index=["temoin", "mesure"], columns="ecart_s", values="valeur", dropna=False).dropna(how="all").round(3).to_string())
    print(W[W.ecart_s.isna()].to_string(index=False))
    if not PARTIEL:
        T.to_csv(TABLEAUX / "A4_video.csv", index=False, float_format="%.5f")
        W.to_csv(TABLEAUX / "A4_temoins.csv", index=False, float_format="%.5f")
    print("%.0f s" % (time.time() - t0))
