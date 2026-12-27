"""Replication sur CMOSE (Wu et al., CVPR-W 2024 ; CC BY-SA 4.0) : le moment ou l'etudiant ?

CHOIX FIXES AVANT DE VOIR LES RESULTATS
- Cible : desengagement = etiquette finale "Disengage" ou "Highly Disengage" (niveaux 0 et 1 sur 0-3).
- Etudiant = seance + numero de personne (une personne presente dans deux seances compte pour deux ;
  le decoupage par seance entiere repond a ce risque).
- Mesure principale : AUROC a l'interieur de l'etudiant, etudiants separes, logistique (C=0,01) sur
  100 composantes des mesures I3D fournies. p principal : decalage circulaire des etiquettes dans le temps
  chez chaque etudiant (conserve leur continuite). Le reste est exploratoire.
- Part de l'etudiant et du moment : covariances entre annotateurs DIFFERENTS (3 annotateurs complets par seance),
  donc sans le bruit propre a chaque annotateur.
- Bases sans image, decoupage officiel : note la plus frequente de l'etudiant ; extrait d'entrainement le plus
  proche dans le temps ; vote pondere exp(-ecart/60 s). Aucun reglage.
Usage : python 10_cmose.py [--controle]   (--controle : donnees fabriquees seulement, n'ecrit aucun tableau)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import importlib, json, sys, time
from commun import *

prepare_auc = importlib.import_module("06_video_moment").prepare_auc
CMOSE = RACINE / "donnees" / "cmose"
NIV = {"Highly Disengage": 0, "Disengage": 1, "Engage": 2, "Highly Engage": 3}
IPS = 25.0
REP, BB, PP = 5, 1000, 2000


def charge():
    F = json.load(open(CMOSE / "final_data_1.json", encoding="utf-8"))
    d = pd.DataFrame([(k, v["split"], NIV[v["label"]], v["agreement"], len(v["embeds"]) == 1024)
                      for k, v in F.items()], columns=["nom", "partie", "y", "accord", "i3d"])
    X = np.full((len(d), 1024), np.nan, np.float32)
    for i, v in enumerate(F.values()):
        if len(v["embeds"]) == 1024:
            X[i] = v["embeds"]
    m = d.nom.str.extract(r"^video(\d+)_(\d+)_person(\d+)$").astype(int)
    d["seance"], d["n"], d["pers"] = m[0], m[1], m[2]
    L, T = [], []
    for f in sorted((CMOSE / "ratings").glob("*.json")):
        v, r = map(int, re.match(r"video_(\d+)-rater(\d+)$", f.stem).groups())
        for x in json.load(open(f, encoding="utf-8")):
            T.append((v, x["clipIdx"], x["startFrame"] / IPS, x["endFrame"] / IPS))
            for q in x["people"]:
                if q["category"] in NIV:
                    L.append((v, x["clipIdx"], int(q["name"][6:]), r, NIV[q["category"]]))
    t = pd.DataFrame(T, columns=["seance", "n", "deb", "fin"]).drop_duplicates()
    assert not t.duplicated(["seance", "n"]).any()
    d = d.merge(t, on=["seance", "n"], how="left", validate="many_to_one")
    r = pd.DataFrame(L, columns=["seance", "n", "pers", "ann", "note"])
    w = d[["seance", "n", "pers"]].merge(r, on=["seance", "n", "pers"])
    # trois annotateurs les plus complets de chaque seance
    N = np.full((len(d), 3), np.nan)
    pos = pd.Series(np.arange(len(d)), index=pd.MultiIndex.from_frame(d[["seance", "n", "pers"]]))
    choisis = {}
    for v, z in w.groupby("seance"):
        c = sorted(z.ann.value_counts().index[:3])
        choisis[v] = c
        for k, a in enumerate(c):
            u = z[z.ann == a]
            N[pos.loc[pd.MultiIndex.from_frame(u[["seance", "n", "pers"]])].values, k] = u.note
    d["etu"] = codes(d.seance.astype(str) + "_" + d.pers.astype(str))
    o = np.lexsort((d.deb, d.etu))
    return d.iloc[o].reset_index(drop=True), X[o], N[o], choisis


# ------------------------------------------------------------------ part de l'etudiant et du moment
def somme_parts(N, s, K):
    """Sommes par etudiant (additives) pour les covariances entre annotateurs differents."""
    n = np.bincount(s, minlength=K).astype(float)
    M = np.column_stack([np.bincount(s, N[:, k], K) for k in range(3)])
    P = np.zeros(K); I = np.zeros(K)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        P += np.bincount(s, N[:, a] * N[:, b], K) / 3
        I += M[:, a] * M[:, b] / np.maximum(n, 1) / 3
    Q = np.bincount(s, (N ** 2).mean(1), K)
    return np.column_stack([n, M.sum(1) / 3, P, P - I, (n > 0).astype(float), Q])


def parts(S):
    n, m, p, intra, k, q = np.atleast_2d(S).T
    mu = m / n
    commun = p / n - mu ** 2
    moment = intra / (n - k)
    total = q / n - mu ** 2
    etu = commun - moment
    return np.column_stack([etu / total, moment / total, 1 - commun / total, etu / commun])


# ------------------------------------------------------------------ outils AUROC
def rapport(c):
    return c[0].sum() / c[1].sum()


def decale(y, deb, lon, rng):
    """Decalage circulaire dans le temps, chez chaque etudiant (lignes triees etudiant puis temps)."""
    k = np.floor(rng.random(len(lon)) * lon).astype(int)
    s = np.repeat(np.arange(len(lon)), lon)
    return y[deb[s] + (np.arange(len(y)) - deb[s] + k[s]) % lon[s]]


def paires_proches(s, t, maxi):
    """Paires (i<j) du meme etudiant dont les debuts sont a `maxi` secondes au plus."""
    I, J = [], []
    for l in range(1, 40):
        i = np.arange(len(s) - l)
        ok = (s[i] == s[i + l]) & (t[i + l] - t[i] <= maxi)
        if not ok.any():
            break
        I.append(i[ok]); J.append(i[ok] + l)
    return np.concatenate(I), np.concatenate(J)


def ajuste(a):
    """Reduction et modele ajustes sur l'entrainement seulement."""
    from sklearn.linear_model import LogisticRegression
    dec, r, q, tr, te, nom = a
    X, y = G_["X"], G_[nom]
    mu = X[tr].mean(0)
    A = (X[tr] - mu).astype(np.float64)
    val, vec = np.linalg.eigh(A.T @ A)
    V = vec[:, -100:]
    Z, W = A @ V, (X[te] - mu).astype(np.float64) @ V
    sd = Z.std(0) + 1e-9
    Z, W = np.clip(Z / sd, -6, 6), np.clip(W / sd, -6, 6)
    f = LogisticRegression(C=0.01, max_iter=1000, class_weight=None if nom == "y4" else "balanced").fit(Z, y[tr])
    return dec, r, q, te, (f.predict(W) if nom == "y4" else f.decision_function(W))


def init(g):
    global G_
    G_ = g


def bilan(a):
    dec, y, Z, plis, s, t, graine = a
    rng = np.random.default_rng(graine)
    K, F = s.max() + 1, plis.max() + 1
    lon = np.bincount(s, minlength=K); deb = np.r_[0, np.cumsum(lon)[:-1]]
    I, J = paires_proches(s, t, 60)
    fs, prox = [], []
    for z, pl in zip(Z, plis):
        fs.append((prepare_auc(z, pl, F), prepare_auc(z, s * F + pl, K * F)))
        m = pl[I] == pl[J]
        prox.append((I[m], J[m], (np.sign(z[I[m]] - z[J[m]]) + 1) / 2))

    def proche(y, w=None):
        r = []
        for i, j, g in prox:
            u = y[i] - y[j]
            ok = np.abs(u) if w is None else np.abs(u) * w[s[i]]
            r.append((ok * np.where(u > 0, g, 1 - g)).sum() / ok.sum())
        return np.mean(r)

    def tout(y):
        return np.r_[np.mean([[rapport(f(y)) for f in q] for q in fs], 0), proche(y)]

    obs = tout(y)
    ent = []
    for z, pl in zip(Z, plis):
        k = s * F + pl
        mz = (np.bincount(k, z, K * F) / np.maximum(np.bincount(k, minlength=K * F), 1))[k]
        ent.append(rapport(prepare_auc(mz, pl, F)(y)))
    mel, dcl = np.empty((PP, 3)), np.empty((PP, 3))
    for i in range(PP):
        mel[i] = tout(y[np.lexsort((rng.random(len(y)), s))])
        dcl[i] = tout(decale(y, deb, lon, rng))
    par = [tuple(c.reshape(K, F).sum(1) for c in q[1](y)) for q in fs]
    bt = np.empty((BB, 3))
    idx = [np.arange(d_, d_ + l_) for d_, l_ in zip(deb, lon)]
    for b in range(BB):
        tir = rng.integers(0, K, K)
        w = np.bincount(tir, minlength=K).astype(float)
        sel, u = np.concatenate([idx[k] for k in tir]), b % len(Z)
        bt[b] = (rapport(prepare_auc(Z[u][sel], plis[u][sel], F)(y[sel])),
                 np.mean([(w @ c) / (w @ e) for c, e in par]), proche(y, w))
    L = []
    for j, m in enumerate(["total", "intra_etudiant", "intra_etudiant_60s"]):
        lo, hi = ic(bt[:, j])
        L.append(dict(decoupage=dec, mesure=m, auroc=obs[j], ic95_bas=lo, ic95_haut=hi,
                      melange_moyenne=mel[:, j].mean(), p_melange=(1 + (mel[:, j] >= obs[j]).sum()) / (PP + 1),
                      decalage_moyenne=dcl[:, j].mean(), p_decalage=(1 + (dcl[:, j] >= obs[j]).sum()) / (PP + 1),
                      extraits=len(y), positifs=int(y.sum()), etudiants=K,
                      etudiants_avec_les_deux_cas=int((par[0][1] > 0).sum())))
    L.append(dict(decoupage=dec, mesure="score_moyen_de_l_etudiant", auroc=np.mean(ent), extraits=len(y),
                  positifs=int(y.sum()), etudiants=K))
    return L


def fait_plis(s, sea, rng, rep):
    from sklearn.model_selection import KFold
    n, K = len(s), s.max() + 1
    P = {"etudiants_separes": np.array([(rng.permutation(K) % 5)[s] for _ in range(rep)]),
         "etudiants_communs": np.empty((rep, n), int), "seances_separees": codes(sea)[None]}
    for r in range(rep):
        for q, (_, te) in enumerate(KFold(5, shuffle=True, random_state=GRAINE + r).split(np.zeros(n))):
            P["etudiants_communs"][r, te] = q
    return P


def predit(ex, plis, nom):
    T = [(dec, r, q, np.flatnonzero(p[r] != q), np.flatnonzero(p[r] == q), nom)
         for dec, p in plis.items() for r in range(len(p)) for q in range(p.max() + 1)]
    Z = {dec: np.full(p.shape, np.nan) for dec, p in plis.items()}
    for dec, r, q, te, z in ex.map(ajuste, T):
        Z[dec][r, te] = z
    assert not any(np.isnan(z).any() for z in Z.values())
    return Z


# ------------------------------------------------------------------ continuite
def a2(d, N, rng):
    s, L = d.etu.values, []
    K = s.max() + 1
    y = d.y.values.astype(float)
    for l in (1, 2, 3, 5, 10, 20):
        i = np.flatnonzero((s[:-l] == s[l:]) & (d.n.values[l:] - d.n.values[:-l] == l)
                           & (d.deb.values[l:] - d.deb.values[:-l] <= 20 * l))
        j = i + l
        g = s[i]
        n = np.maximum(np.bincount(g, minlength=K), 1)

        def c(a, b):
            a = a - (np.bincount(g, a, K) / n)[g]; b = b - (np.bincount(g, b, K) / n)[g]
            return np.array([np.bincount(g, a * b, K), np.bincount(g, a * a, K), np.bincount(g, b * b, K)])

        def cor(S, w=None):
            v = S.sum(1) if w is None else S @ w
            return v[0] / np.sqrt(v[1] * v[2])

        cr = [(a, b) for a in range(3) for b in range(3) if a != b]
        S1, S2 = c(y[i], y[j]), sum(c(N[i, a], N[j, b]) for a, b in cr)
        W = [np.bincount(rng.integers(0, K, K), minlength=K) for _ in range(BB)]
        nul = []
        for _ in range(500):
            p = np.lexsort((rng.random(len(y)), s))
            nul.append((cor(c(y[p][i], y[p][j])), cor(sum(c(N[p][i, a], N[p][j, b]) for a, b in cr))))
        nul = np.array(nul)
        for k, (m, S) in enumerate((("etiquette_finale", S1), ("annotateurs_differents", S2))):
            lo, hi = ic([cor(S, w) for w in W])
            L.append(dict(ecart_extraits=l, ecart_median_s=np.median(d.deb.values[j] - d.deb.values[i]), paires=len(i),
                          mesure=m, correlation_intra_etudiant=cor(S), ic95_bas=lo, ic95_haut=hi,
                          melange_moyenne=nul[:, k].mean(), p_melange=(1 + (nul[:, k] >= cor(S)).sum()) / 501))
    return pd.DataFrame(L)


# ------------------------------------------------------------------ decoupage officiel, sans image
def officiel(d, rng, pred=None):
    tr, te = (d.partie == "train").values, (d.partie == "test").values
    s, y, t = d.etu.values, d.y.values, (d.deb.values + d.fin.values) / 2
    K = s.max() + 1
    C = np.zeros((K, 4)); np.add.at(C, (s[tr], y[tr]), 1)
    glob = np.bincount(y[tr], minlength=4) / tr.sum()
    pr = {"classe_majoritaire": np.full(te.sum(), glob.argmax()),
          "note_la_plus_frequente_de_l_etudiant": (C[s[te]] + 1e-6 * glob).argmax(1)}
    ppv, vote, score = [], [], []
    for i in np.flatnonzero(te):
        k = np.flatnonzero(tr & (s == s[i]))
        e = np.abs(t[k] - t[i])
        w = np.exp(-e / 60)
        v = np.bincount(y[k], w, 4) + 1e-6 * glob
        ppv.append(y[k[e.argmin()]]); vote.append(v.argmax()); score.append(v[:2].sum() / v.sum())
    pr["extrait_d_entrainement_le_plus_proche"], pr["vote_pondere_60s"] = np.array(ppv), np.array(vote)
    b = {"note_la_plus_frequente_de_l_etudiant": (C[s[te], :2].sum(1) / C[s[te]].sum(1)), "vote_pondere_60s": np.array(score)}
    ok = np.ones(te.sum(), bool)
    if pred is not None:
        pr["logistique_I3D"] = pred
    L, yt = [], y[te]
    for m, p in pr.items():
        v = np.isfinite(p)
        juste = (p == yt)
        lo, hi = ic([juste[v][rng.integers(0, v.sum(), v.sum())].mean() for _ in range(2000)])
        L.append(dict(base=m, exactitude=juste[v].mean(), ic95_bas=lo, ic95_haut=hi,
                      exactitude_moyenne_des_classes=np.mean([juste[v & (yt == c)].mean() for c in range(4)]),
                      auroc_desengagement=auroc(yt <= 1, b[m]) if m in b else np.nan, extraits=int(v.sum())))
    return pd.DataFrame(L)


# ------------------------------------------------------------------ plafond humain
def humain(N, Z, s, rng):
    """Un annotateur, puis le modele, contre l'accord des deux autres ; memes extraits, intra-etudiant."""
    K, L, H, M = s.max() + 1, [], [], []
    for k in range(3):
        a, b = [x for x in range(3) if x != k]
        ok = (N[:, a] <= 1) == (N[:, b] <= 1)
        y = (N[ok, a] <= 1).astype(float)
        f = lambda z, g, G: np.array(prepare_auc(z, g, G)(y))
        H.append(f(-N[ok, k], s[ok], K))
        M.append(np.mean([f(z[ok], s[ok], K) for z in Z], 0))
        L.append((ok.mean(), rapport(f(-N[ok, k], np.zeros(ok.sum(), int), 1))))
    val = lambda A, w: np.mean([(w @ c) / (w @ e) for c, e in A])
    un = np.ones(K)
    W = [np.bincount(rng.integers(0, K, K), minlength=K).astype(float) for _ in range(BB)]
    h, m = np.array([val(H, w) for w in W]), np.array([val(M, w) for w in W])
    R = []
    for nom, o, bt in (("un_annotateur", val(H, un), h), ("modele_I3D_etudiants_separes", val(M, un), m),
                       ("ecart", val(H, un) - val(M, un), h - m)):
        R.append(dict(qui=nom, auroc_intra_etudiant=o, ic95_bas=ic(bt)[0], ic95_haut=ic(bt)[1]))
    R.append(dict(qui="un_annotateur_total", auroc_intra_etudiant=np.mean([x[1] for x in L])))
    return pd.DataFrame(R)


def controle(ex_, d, X, s):
    """Donnees fabriquees : parts connues ; etiquettes propres a l'etudiant ; etiquettes portees par le moment."""
    rng = np.random.default_rng(1)
    K = 400
    q = np.repeat(np.arange(K), 60)
    F = rng.normal(0, 3 ** .5, K)[q][:, None] + rng.normal(0, 2 ** .5, len(q))[:, None] + rng.normal(0, 5 ** .5, (len(q), 3))
    print("parts attendues 0,30 0,20 0,50 0,60 ; obtenues", parts(somme_parts(F, q, K).sum(0))[0].round(3))
    taux = rng.beta(.5, 1.5, s.max() + 1)
    A = X - X.mean(0)
    u = A @ rng.normal(size=X.shape[1])
    u = u - (np.bincount(s, u) / np.bincount(s))[s]
    y0 = (rng.random(len(s)) < taux[s]).astype(float)
    y1 = (u / u.std() + rng.normal(size=len(s)) > .8).astype(float)
    plis = {k: v[:1] for k, v in fait_plis(s, d.seance.values, rng, 1).items() if k != "seances_separees"}
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4, initializer=init, initargs=(dict(X=X, y0=y0, y1=y1),)) as ex:
        for nom, y in (("y0", y0), ("y1", y1)):
            Z = predit(ex, plis, nom)
            for dec in plis:
                p = plis[dec][0]
                print({"y0": "etudiant seul (intra attendu 0,5)", "y1": "moment (intra attendu > 0,5)"}[nom], dec,
                      "total %.3f intra %.3f" % (rapport(prepare_auc(Z[dec][0], p, 5)(y)),
                                                 rapport(prepare_auc(Z[dec][0], s * 5 + p, 5 * K)(y))))


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    d, X, N, ch = charge()
    print("extraits", len(d), "; etudiants", d.etu.nunique(), "; sans I3D", int((~d.i3d).sum()),
          "; annotateurs retenus", ch, "; extraits a 3 notes", int((~np.isnan(N).any(1)).sum()), flush=True)
    v = d.i3d.values
    dv, Xv, sv = d[v].reset_index(drop=True), X[v], codes(d.etu.values[v])
    if "--controle" in sys.argv:
        controle(None, dv, Xv, sv)
        print("%.0f s" % (time.time() - t0)); sys.exit()
    rng = np.random.default_rng(GRAINE)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)

    c = ~np.isnan(N).any(1)
    s3 = codes(d.etu.values[c])
    S = somme_parts(N[c], s3, s3.max() + 1)
    est = parts(S.sum(0))[0]
    W = rng.multinomial(len(S), np.full(len(S), 1 / len(S)), size=2000)
    bt = parts(W @ S)
    V = pd.DataFrame([dict(mesure=m, estimation=est[k], ic95_bas=ic(bt[:, k])[0], ic95_haut=ic(bt[:, k])[1])
                      for k, m in enumerate(["part_etudiant", "part_moment_commune_aux_annotateurs",
                                             "part_desaccord_annotateurs", "etudiant_dans_le_signal_commun"])])
    print(V.round(3).to_string(index=False), flush=True)
    C = a2(d[c].reset_index(drop=True), N[c], rng)
    print(C.round(3).to_string(index=False), "\n%.0f s" % (time.time() - t0), flush=True)

    y = (dv.y.values <= 1).astype(float)
    plis = fait_plis(sv, dv.seance.values, rng, REP)
    with ProcessPoolExecutor(4, initializer=init, initargs=(dict(X=Xv, y=y, y4=dv.y.values),)) as ex:
        off = ex.submit(ajuste, ("officiel", 0, 0, np.flatnonzero(dv.partie == "train"), np.flatnonzero(dv.partie == "test"), "y4"))
        off2 = ex.submit(ajuste, ("officiel", 0, 0, np.flatnonzero(dv.partie == "train"), np.flatnonzero(dv.partie == "test"), "y"))
        Z = predit(ex, plis, "y")
        print("modeles %.0f s" % (time.time() - t0), flush=True)
        jobs = [(dec, y, Z[dec], plis[dec], sv, dv.deb.values, GRAINE + k) for k, dec in enumerate(plis)]
        te = off2.result()[3]
        jobs.append(("officiel_etudiants_communs", y[te], off2.result()[4][None], np.zeros((1, len(te)), int),
                     codes(sv[te]), dv.deb.values[te], GRAINE + 9))
        A = pd.DataFrame([l for b in ex.map(bilan, jobs) for l in b])
        p4 = pd.Series(np.nan, index=d.nom)
        p4[dv.nom.values[te]] = off.result()[4]
    print(A.round(4).to_string(index=False), flush=True)
    O = officiel(d, rng, p4[d.nom[d.partie == "test"]].values)
    print(O.round(3).to_string(index=False))
    cv = c[v]
    Hh = humain(N[v][cv], Z["etudiants_separes"][:, cv], sv[cv], rng)
    print(Hh.round(3).to_string(index=False))
    for nom, T in (("CMOSE_parts", V), ("CMOSE_continuite", C), ("CMOSE_auroc", A), ("CMOSE_officiel", O), ("CMOSE_humain", Hh)):
        T.to_csv(TABLEAUX / (nom + ".csv"), index=False, float_format="%.5f")
    print("%.0f s" % (time.time() - t0))
