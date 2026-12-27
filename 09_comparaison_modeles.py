"""A4 bis, etape 2 : un modele de visage deja entraine repere-t-il mieux le moment ?

CHOIX FIXES AVANT DE VOIR LES RESULTATS
- Memes plis, meme mesure principale (AUROC intra-etudiant, etudiants separes) et meme regression
  logistique (C = 0,01) que 06. Representation du modele reduite a 45 composantes, comme les
  30 + 15 de 06, plus les 10 sorties et leur ecart-type.
- Comparaison principale : "modele" moins "mesures simples de 06", AUROC intra-etudiant, 4 notes,
  bootstrap apparie sur les etudiants, IC a 95 %, p bilateral, Holm sur 4 tests.
- Exploratoire : les deux reunis, score global, etudiants communs, Khan et Safa, 30 s au plus,
  sorties seules (emotions, valence, activation).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import importlib, time
from commun import *
v6 = importlib.import_module("06_video_moment")
v7 = importlib.import_module("07_video_robustesse")
REP, P9, B9 = 5, 1000, 2000
JEUX = ["simples_06", "modele", "modele_sorties_seules", "reunis"]


def charge_modele(d):
    r = [np.load(f) for f in sorted((RACINE / "donnees" / "mesures_modele").glob("??????.npz"))]
    cid = np.concatenate([z["ClipID"] for z in r])
    i = pd.Series(np.arange(len(cid)), index=cid).reindex(d.ClipID)
    if i.isna().any():
        raise SystemExit("Extraits sans mesures du modele : %d" % i.isna().sum())
    i = i.astype(int).values
    c = lambda n: np.concatenate([z[n] for z in r])[i].astype("f4")
    return c("rep_moy"), c("rep_et"), np.hstack([c("sorties_moy"), c("sorties_et")])


def init(g):
    global G_
    G_ = g


def pli(a):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    dec, r, tr, te = a

    def std(X):
        X = np.where(np.isnan(X), np.nanmedian(X[tr], 0), X)
        return np.clip((X - X[tr].mean(0)) / (X[tr].std(0) + 1e-9), -6, 6)

    def pca(X, k):
        X = np.where(np.isnan(X), np.nanmean(X[tr], 0), X)
        return PCA(k, svd_solver="randomized", random_state=GRAINE).fit(X[tr]).transform(X)
    A = np.hstack([std(G_["S"]), std(np.hstack([pca(G_["H"], 30), pca(G_["E"], 15)]))])
    O = std(G_["O"])
    M = np.hstack([O, std(np.hstack([pca(G_["RM"], 30), pca(G_["RE"], 15)]))])
    X = dict(zip(JEUX, (A, M, O, np.hstack([A, M]))))
    out = []
    for nom, y in G_["cibles"].items():
        a_, b_ = tr[~np.isnan(y[tr])], te[~np.isnan(y[te])]
        for jeu, x in X.items():
            f = LogisticRegression(C=0.01, max_iter=1000, class_weight="balanced").fit(x[a_], y[a_])
            out.append((nom, dec, jeu, r, b_, f.decision_function(x[b_])))
    return out


def bilan(a):
    nom, dec, y, Zs, plis, s, g, dd, graine = a
    rng = np.random.default_rng(graine)
    K, Gg = s.max() + 1, g.max() + 1
    m = 1 if dec == "separes" else 10
    calc = {j: [[v6.prepare_auc(z, k, n) for k, n in ((pl, 5), (s * m + pl * (m > 1), K * m), (g * m + pl * (m > 1), Gg * m))]
                for z, pl in zip(Z, plis)] for j, Z in Zs.items()}
    sur = lambda c: c[0].sum() / c[1].sum()
    tout = lambda j, y: np.mean([[sur(f(y)) for f in fs] for fs in calc[j]], 0)
    ordre = np.argsort(g, kind="stable")
    nul = {j: np.empty((P9, 3)) for j in Zs}
    for b in range(P9):
        yp = np.empty_like(y)
        yp[ordre] = y[np.lexsort((rng.random(len(y)), g))]
        for j in Zs:
            nul[j][b] = tout(j, yp)
    W = np.random.default_rng(GRAINE).multinomial(K, np.full(K, 1 / K), B9)      # memes tirages pour tous
    sg = np.zeros(Gg, int); sg[g] = s
    i, k, _ = v7.proches(dd, [y])
    e = y[i] - y[k]; ok = e != 0
    L, bo = [], {}
    for j, Z in Zs.items():
        obs = tout(j, y)
        r1 = [c[1](y) for c in calc[j]]; r2 = [c[2](y) for c in calc[j]]
        par = lambda r, n, q: np.mean([[u.reshape(n, m).sum(1) for u in c] for c in r], 0)
        a1, b1 = par(r1, K, 0)
        a2, b2 = par(r2, Gg, 0)
        a2, b2 = np.bincount(sg, a2, K), np.bincount(sg, b2, K)
        sgn = np.mean([np.sign(z[i] - z[k]) for z in Z], 0)
        a3, b3 = np.bincount(s[i][ok], .5 + .5 * (e * sgn)[ok], K), np.bincount(s[i][ok], minlength=K)
        bo[j] = [(W @ a1) / (W @ b1), (W @ a2) / (W @ b2), (W @ a3) / (W @ b3)]
        for q, mes in enumerate(("total", "intra_etudiant", "intra_etudiant_et_video")):
            lo, hi = ic(bo[j][q - 1]) if q else (np.nan, np.nan)
            L.append(dict(note=nom, decoupage=dec, jeu=j, mesure=mes, auroc=obs[q], ic95_bas=lo, ic95_haut=hi,
                          permutation_moyenne=nul[j][:, q].mean(), p=(1 + (nul[j][:, q] >= obs[q]).sum()) / (P9 + 1)))
        if dec == "separes":
            L.append(dict(note=nom, decoupage=dec, jeu=j, mesure="intra_video_30_s_au_plus", auroc=a3.sum() / b3.sum(),
                          ic95_bas=ic(bo[j][2])[0], ic95_haut=ic(bo[j][2])[1]))
    # differences appariees avec les mesures simples
    ref = {r["mesure"]: r["auroc"] for r in L if r["jeu"] == JEUX[0]}
    for j in JEUX[1:]:
        for q, mes in enumerate(("intra_etudiant", "intra_etudiant_et_video")):
            di = bo[j][q] - bo[JEUX[0]][q]
            val = [r["auroc"] for r in L if r["jeu"] == j and r["mesure"] == mes][0] - ref[mes]
            pb = min(1, 2 * (1 + min((di <= 0).sum(), (di >= 0).sum())) / (B9 + 1))
            L.append(dict(note=nom, decoupage=dec, jeu=j + "_moins_simples", mesure=mes, auroc=val,
                          ic95_bas=ic(di)[0], ic95_haut=ic(di)[1], p=pb))
        L.append(dict(note=nom, decoupage=dec, jeu=j + "_moins_simples", mesure="total",
                      auroc=[r["auroc"] for r in L if r["jeu"] == j and r["mesure"] == "total"][0] - ref["total"]))
    return L


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    from sklearn.model_selection import KFold
    t0 = time.time()
    d, S, H, E, _ = v6.charge()
    RM, RE, O = charge_modele(d)
    print(len(d), "extraits ; sans visage pour le modele :", int(np.isnan(O[:, 0]).sum()), flush=True)
    s, g = codes(d.etudiant), codes(d.groupe)
    K = s.max() + 1
    cib = {e: ((d[e] <= 1) if e == "Engagement" else (d[e] >= 2)).astype(float).values for e in ETATS}
    k = lire_khan()
    kk = pd.Series(k["New Engagement State"].values, index=k.ClipID.str.strip().str.replace(r"\.\w+$", "", regex=True))
    cib["Khan_non_engage"] = 1 - kk.reindex(d.base).astype(float).values
    rng = np.random.default_rng(GRAINE)                       # memes plis que 06
    plis = {"separes": np.array([(rng.permutation(K) % 5)[s] for _ in range(REP)]), "communs": np.empty((REP, len(d)), int)}
    for r in range(REP):
        for q, (_, te) in enumerate(KFold(5, shuffle=True, random_state=GRAINE + r).split(d)):
            plis["communs"][r, te] = q
    T = [(dec, r, np.flatnonzero(plis[dec][r] != q), np.flatnonzero(plis[dec][r] == q))
         for dec in plis for r in range(REP) for q in range(5)]
    Z = {}
    par = dict(S=S.values, H=H, E=E, RM=RM, RE=RE, O=O, cibles=cib)
    with ProcessPoolExecutor(3, initializer=init, initargs=(par,)) as ex:
        for res in ex.map(pli, T):
            for nom, dec, jeu, r, te, z in res:
                Z.setdefault((nom, dec), {}).setdefault(jeu, np.full((REP, len(d)), np.nan))[r, te] = z
        print("modeles %.0f s" % (time.time() - t0), flush=True)
        J = []
        for n, ((nom, dec), zs) in enumerate(Z.items()):
            v = ~np.isnan(cib[nom])
            J.append((nom, dec, cib[nom][v], {j: z[:, v] for j, z in zs.items()}, plis[dec][:, v], codes(s[v]), codes(g[v]),
                      d.loc[v, ["groupe", "extrait"]].reset_index(drop=True), GRAINE + n))
        T = pd.DataFrame([l for b in ex.map(bilan, J) for l in b])
    q = T[(T.jeu == "modele_moins_simples") & (T.decoupage == "separes") & (T.mesure == "intra_etudiant") & T.note.isin(ETATS)]
    o = q.sort_values("p").index
    T.loc[o, "p_holm"] = np.minimum(1, np.maximum.accumulate(T.loc[o, "p"].values * np.arange(len(o), 0, -1)))
    T.to_csv(TABLEAUX / "A4_comparaison_modeles.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
    print(T.round(4).to_string(index=False))
    print("%.0f s" % (time.time() - t0))
