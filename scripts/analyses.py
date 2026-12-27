"""Fonctions des experiences A1, A2, A3, utilisables pour DAiSEE et pour Khan et Safa."""
from commun import *

B = 2000      # reechantillonnages bootstrap (etudiants)
P = 2000      # permutations


def poids_bootstrap(k, b, rng):
    """b tirages avec remise de k etudiants -> matrice b x k de multiplicites."""
    return rng.multinomial(k, np.full(k, 1.0 / k), size=b).astype(float)


# ---------------------------------------------------------------- A1
def _sommes(y, s, g, s_de_g):
    """Sommes par etudiant ; tout est additif, ce qui rend le bootstrap exact et rapide."""
    K, G = s.max() + 1, g.max() + 1
    n = np.bincount(s, minlength=K).astype(float)
    S = np.bincount(s, y, K)
    T = np.bincount(s, y * y, K)
    ng = np.bincount(g, minlength=G).astype(float)
    Sg = np.bincount(g, y, G)
    B_ = np.bincount(s_de_g, Sg ** 2 / ng, K)
    ng2 = np.bincount(s_de_g, ng ** 2, K)
    b = np.bincount(s_de_g, minlength=K).astype(float)
    return np.column_stack([n, S, T, S ** 2 / n, B_, ng2, ng2 / n, n ** 2, b, np.ones(K)])


def _parts(M):
    """M : ... x 10 sommes totales -> parts brutes (eta2) et composantes de variance (moments)."""
    n, S, T, A, B_, ng2, k1, n2, b, a = np.moveaxis(np.atleast_2d(M), -1, 0)
    c = S ** 2 / n
    sst, ss_s, ss_v, ss_e = T - c, A - c, B_ - A, T - B_
    ve = ss_e / (n - b)
    vv = (ss_v - (b - a) * ve) / (n - k1)
    vs = (ss_s - (a - 1) * ve - vv * (k1 - ng2 / n)) / (n - n2 / n)
    vv0, vs0 = np.maximum(vv, 0), np.maximum(vs, 0)
    tot = ve + vv0 + vs0
    return np.column_stack([ss_s / sst, ss_v / sst, ss_e / sst, vs0 / tot, vv0 / tot, ve / tot])


COLS_A1 = ["eta2_etudiant", "eta2_video_dans_etudiant", "eta2_extrait",
           "var_etudiant", "var_video_dans_etudiant", "var_extrait"]


def a1(y, etu, vid, rng):
    y = np.asarray(y, float)
    s = codes(etu)
    g = codes([f"{a}_{b}" for a, b in zip(etu, vid)])
    s_de_g = np.zeros(g.max() + 1, int)
    s_de_g[g] = s
    M = _sommes(y, s, g, s_de_g)
    est = _parts(M.sum(0))[0]
    boot = _parts(poids_bootstrap(len(M), B, rng) @ M)
    nul = np.array([_parts(_sommes(rng.permutation(y), s, g, s_de_g).sum(0))[0] for _ in range(P)])
    # melange a l'interieur de l'etudiant : nul pour l'effet de la video seule
    nul_v = np.empty(P)
    ordre_s = np.argsort(s, kind="stable")
    for i in range(P):
        p = np.lexsort((rng.random(len(y)), s))
        z = np.empty_like(y)
        z[ordre_s] = y[p]
        nul_v[i] = _parts(_sommes(z, s, g, s_de_g).sum(0))[0][1]
    lignes = []
    for j, c in enumerate(COLS_A1):
        lo, hi = ic(boot[:, j])
        r = dict(mesure=c, estimation=est[j], ic95_bas=lo, ic95_haut=hi,
                 melange_total_moyenne=nul[:, j].mean(), melange_total_p97_5=np.percentile(nul[:, j], 97.5))
        if c not in ("eta2_extrait", "var_extrait"):
            r["p_melange_total"] = (1 + (nul[:, j] >= est[j]).sum()) / (P + 1)
        if c == "eta2_video_dans_etudiant":
            r["melange_dans_etudiant_moyenne"] = nul_v.mean()
            r["p_melange_dans_etudiant"] = (1 + (nul_v >= est[j]).sum()) / (P + 1)
        lignes.append(r)
    # effet commun de la video (2 moins 1), apparie par etudiant
    t = pd.DataFrame({"s": s, "v": np.asarray(vid), "y": y}).groupby(["s", "v"]).y.mean().unstack()
    diff = (t[2] - t[1]).dropna().values
    bd = diff[rng.integers(0, len(diff), (B, len(diff)))].mean(1)
    lo, hi = ic(bd)
    lignes.append(dict(mesure="difference_moyenne_video2_moins_video1", estimation=diff.mean(),
                       ic95_bas=lo, ic95_haut=hi))
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------- A2
def paires(d, lag):
    """Indices (i, j) d'extraits du meme etudiant et de la meme video, ecart exact de `lag` extraits."""
    pos = pd.Series(np.arange(len(d)), index=pd.MultiIndex.from_arrays([d.groupe, d.extrait]))
    but = pd.MultiIndex.from_arrays([d.groupe, d.extrait + lag])
    j = pos.reindex(but).values
    ok = ~np.isnan(j)
    return np.flatnonzero(ok), j[ok].astype(int)


def auc_table(C):
    """AUROC a partir d'une table ... x 2 (faux, vrai) x niveaux de score."""
    neg, pos = C[..., 0, :], C[..., 1, :]
    cn = np.cumsum(neg, -1) - neg
    num = (pos * (cn + neg / 2)).sum(-1)
    den = pos.sum(-1) * neg.sum(-1)
    return num, den


def _stats_a2(y, cible, i, j, gi, si, G, K, L):
    """Correlation centree par groupe, AUROC globale et AUROC a l'interieur des groupes."""
    n = np.bincount(gi, minlength=G)
    mx = np.bincount(gi, y[i], G) / np.maximum(n, 1)
    my = np.bincount(gi, y[j], G) / np.maximum(n, 1)
    a, b = y[i] - mx[gi], y[j] - my[gi]
    r_intra = (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())
    t = cible[j].astype(int)
    e = y[i].astype(int)
    e_bin = cible[i].astype(int)
    Cg = np.bincount(gi * 2 * L + t * L + e, minlength=G * 2 * L).reshape(G, 2, L)
    num, den = auc_table(Cg.sum(0))
    ng, dg = auc_table(Cg)
    Cb = np.bincount(t * 2 + e_bin, minlength=4).reshape(2, 2)
    nb, db = auc_table(Cb)
    return np.array([r_intra, num / den, nb / db, ng.sum() / dg.sum(), (y[i] == y[j]).mean(),
                     np.corrcoef(y[i], y[j])[0, 1]])


COLS_A2 = ["correlation_intra_groupe", "auroc_note_presente", "auroc_etat_binaire_present",
           "auroc_note_presente_intra_groupe", "accord_exact", "correlation_brute"]


def a2(d, y, cible, bas, rng, lags=(1, 2, 3)):
    """`bas`=True si l'etat cible correspond aux notes basses (engagement) : le score est inverse."""
    y = np.asarray(y, float)
    if bas:
        y = y.max() - y
    cible = np.asarray(cible)
    L = int(y.max()) + 1
    g, s = codes(d.groupe), codes(d.etudiant)
    G, K = g.max() + 1, s.max() + 1
    pr = {l: paires(d, l) for l in lags}
    ordre = np.argsort(g, kind="stable")
    nul = {l: np.empty((P, len(COLS_A2))) for l in lags}
    for k in range(P):
        p = np.lexsort((rng.random(len(y)), g))
        q = np.empty(len(y), int)
        q[ordre] = p
        yp, cp = y[q], cible[q]
        for l in lags:
            i, j = pr[l]
            nul[l][k] = _stats_a2(yp, cp, i, j, g[i], s[i], G, K, L)
    lignes = []
    for l in lags:
        i, j = pr[l]
        obs = _stats_a2(y, cible, i, j, g[i], s[i], G, K, L)
        # bootstrap sur les etudiants
        idx = [np.flatnonzero(s[i] == k) for k in range(K)]
        bt = np.empty((500, len(COLS_A2)))
        for b in range(500):
            t = rng.integers(0, K, K)
            sel = np.concatenate([idx[k] for k in t])
            gb = np.concatenate([g[i][idx[k]] + G * m for m, k in enumerate(t)])
            gb = codes(gb)
            bt[b] = _stats_a2(y, cible, i[sel], j[sel], gb, gb, gb.max() + 1, K, L)
        for c, nom in enumerate(COLS_A2):
            z = nul[l][:, c]
            lo, hi = ic(bt[:, c])
            lignes.append(dict(ecart_s=10 * l, paires=len(i), mesure=nom, observe=obs[c],
                               ic95_bas=lo, ic95_haut=hi, permutation_moyenne=z.mean(),
                               permutation_p2_5=np.percentile(z, 2.5), permutation_p97_5=np.percentile(z, 97.5),
                               exces=obs[c] - z.mean(), p=(1 + (z >= obs[c]).sum()) / (P + 1)))
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------- A3
def moyenne_sans_soi(y, s):
    n = np.bincount(s).astype(float)
    S = np.bincount(s, y)
    # un etudiant qui n'a qu'un extrait recoit la moyenne des autres etudiants
    glob = (y.sum() - y) / (len(y) - 1)
    return np.where(n[s] > 1, (S[s] - y) / np.maximum(n[s] - 1, 1), glob)


def mode_sans_soi(y, s, L=4):
    C = np.zeros((s.max() + 1, L))
    np.add.at(C, (s, y.astype(int)), 1)
    D = C[s]
    D[np.arange(len(y)), y.astype(int)] -= 1
    glob = np.bincount(y.astype(int), minlength=L)
    return (D + 1e-6 * glob / glob.sum()).argmax(1)


def auroc_ponderee(cible, score, W):
    o = np.argsort(score, kind="stable")
    sc, t = score[o], cible[o].astype(float)
    deb = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
    W = W[:, o]
    pos = np.add.reduceat(W * t, deb, axis=1)
    neg = np.add.reduceat(W * (1 - t), deb, axis=1)
    cn = np.cumsum(neg, 1) - neg
    return (pos * (cn + neg / 2)).sum(1) / (pos.sum(1) * neg.sum(1))


def a3(d, y, cible, bas, rng, rep=20):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold
    y = np.asarray(y, float)
    signe = -1.0 if bas else 1.0
    t = np.asarray(cible).astype(int)
    s, g = codes(d.etudiant), codes(d.groupe)
    K = s.max() + 1
    lignes = []

    def ajoute(nom, val, lo=np.nan, hi=np.nan, note="", n=len(y)):
        lignes.append(dict(base=nom, auroc=val, ic95_bas=lo, ic95_haut=hi, extraits=n,
                           prevalence=t.mean(), remarque=note))

    W = poids_bootstrap(K, B, rng)
    for nom, z in (("moyenne_etudiant_sans_extrait", y), ("taux_etudiant_sans_extrait", t * signe)):
        sc = signe * moyenne_sans_soi(z, s)
        bt = np.concatenate([auroc_ponderee(t, sc, w[:, s]) for w in np.array_split(W, 10)])
        ajoute(nom, auroc(t, sc), *ic(bt), note="etudiant connu, extrait exclu")
    # moyenne calculee uniquement sur l'AUTRE video du meme etudiant
    n_s, S_s = np.bincount(s).astype(float), np.bincount(s, y)
    n_g, S_g = np.bincount(g).astype(float), np.bincount(g, y)
    ok = n_s[s] > n_g[g]
    sc = signe * (S_s[s] - S_g[g])[ok] / (n_s[s] - n_g[g])[ok]
    bt = np.concatenate([auroc_ponderee(t[ok], sc, w[:, s[ok]]) for w in np.array_split(W, 10)])
    ajoute("moyenne_autre_video_du_meme_etudiant", auroc(t[ok], sc), *ic(bt),
           note="aucun extrait de la meme video", n=int(ok.sum()))
    # nul : notes melangees entre tous les extraits
    nul = []
    for _ in range(500):
        p = rng.permutation(len(y))
        nul.append(auroc(t[p], signe * moyenne_sans_soi(y[p], s)))
    ajoute("nul_notes_melangees", np.mean(nul), *ic(nul), note="moyenne et intervalle 95 % de 500 melanges")

    # decoupages entrainement/test
    X = np.column_stack([d.video == 2, d.extrait / 100.0, (d.extrait / 100.0) ** 2]).astype(float)
    com, com_pos, sep = [], [], []
    for r in range(rep):
        a_, b_, c_ = [], [], []
        for tr, te in KFold(5, shuffle=True, random_state=GRAINE + r).split(y):
            n = np.bincount(s[tr], minlength=K)
            m = np.where(n > 0, np.bincount(s[tr], y[tr], K) / np.maximum(n, 1), y[tr].mean())
            a_.append(auroc(t[te], signe * m[s[te]]))
            f = LogisticRegression(max_iter=1000).fit(X[tr], t[tr])
            b_.append(auroc(t[te], f.decision_function(X[te])))
        # plis tires au hasard parmi les etudiants (GroupKFold suivrait toujours leur taille)
        pli = rng.permutation(K) % 5
        for q in range(5):
            tr, te = np.flatnonzero(pli[s] != q), np.flatnonzero(pli[s] == q)
            f = LogisticRegression(max_iter=1000).fit(X[tr], t[tr])
            c_.append(auroc(t[te], f.decision_function(X[te])))
        com.append(np.mean(a_)); com_pos.append(np.mean(b_)); sep.append(np.mean(c_))
    ajoute("etudiants_communs_moyenne_etudiant", np.mean(com), *ic(com),
           note="decoupage au hasard des extraits, 20 x 5 plis ; intervalle = variation entre repetitions")
    ajoute("etudiants_communs_video_et_position", np.mean(com_pos), *ic(com_pos), note="idem, sans l'etudiant")
    ajoute("etudiants_separes_moyenne_etudiant", 0.5,
           note="par construction : etudiant inconnu, le score est une constante")
    ajoute("etudiants_separes_video_et_position", np.mean(sep), *ic(sep),
           note="decoupage par etudiant, 20 x 5 plis")
    return pd.DataFrame(lignes)


def exactitudes(d, y, L=4):
    """Exactitude sur les L niveaux, sans aucune image."""
    from sklearn.model_selection import KFold
    y = np.asarray(y).astype(int)
    s = codes(d.etudiant)
    K = s.max() + 1
    out = []
    tr, te = (d.partie != "Test").values, (d.partie == "Test").values
    maj = np.bincount(y[tr], minlength=L).argmax()
    out.append(("classe_majoritaire", "test officiel, etudiants separes", (y[te] == maj).mean()))
    mo = mode_sans_soi(y, s, L)
    out.append(("note_la_plus_frequente_de_l_etudiant", "test officiel, autres extraits du meme etudiant connus",
                (y[te] == mo[te]).mean()))
    out.append(("classe_majoritaire", "tous les extraits", np.bincount(y).max() / len(y)))
    out.append(("note_la_plus_frequente_de_l_etudiant", "tous les extraits, extrait exclu", (y == mo).mean()))
    ac = []
    for r in range(20):
        for a, b in KFold(5, shuffle=True, random_state=GRAINE + r).split(y):
            C = np.zeros((K, L))
            np.add.at(C, (s[a], y[a]), 1)
            C += 1e-6 * np.bincount(y[a], minlength=L) / len(a)
            ac.append((C.argmax(1)[s[b]] == y[b]).mean())
    out.append(("note_la_plus_frequente_de_l_etudiant", "decoupage au hasard, etudiants communs", np.mean(ac)))
    return pd.DataFrame(out, columns=["base", "protocole", "exactitude"])
