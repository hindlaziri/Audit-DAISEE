"""Figures a partir des tableaux CSV."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from commun import *

BLEU, ORANGE, VERT, GRIS, ENCRE, ENCRE2 = "#257de0", "#f47230", "#00b894", "#d9d9d6", "#191919", "#666666"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": ENCRE, "axes.labelcolor": ENCRE2,
                     "xtick.color": ENCRE2, "ytick.color": ENCRE, "axes.edgecolor": "#c8c8c8",
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "axes.titleweight": "semibold", "axes.titlesize": 11})
LIB = {"Boredom": "Ennui", "Engagement": "Engagement", "Confusion": "Confusion", "Frustration": "Frustration",
       "engagement_refait_0_1": "Engagement refait\n(Khan et Safa)"}


def fr(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def sauve(f, nom):
    for e in ("png", "pdf"):
        f.savefig(FIGURES / f"{nom}.{e}")
    plt.close(f)


# A1
a = pd.read_csv(TABLEAUX / "A1_variance.csv").set_index(["note", "mesure"]).estimation
f, ax = plt.subplots(figsize=(7.6, 3.4))
for i, n in enumerate(LIB):
    g = 0
    for m, c, t in (("eta2_etudiant", BLEU, "Étudiant"), ("eta2_video_dans_etudiant", ORANGE, "Vidéo, pour un même étudiant"),
                    ("eta2_extrait", GRIS, "Extrait (moment + bruit de notation)")):
        v = 100 * a[n, m]
        ax.barh(i, v, left=g, color=c, height=.55, edgecolor="white", linewidth=1.5, label=t if i == 0 else None)
        ax.text(g + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                color="white" if c == BLEU else ENCRE)
        g += v
ax.axvline(100 * 108 / 8570, color=ENCRE, lw=1, ls=(0, (3, 2)))
ax.text(1.8, -0.62, "hasard : 1,3 % pour l'étudiant", fontsize=8, color=ENCRE2, va="center")
ax.set_yticks(range(len(LIB)), LIB.values()); ax.set_ylim(len(LIB) - .5, -.85); ax.set_xlim(0, 100)
ax.set_xlabel("Part de la variance des notes (%)"); ax.tick_params(length=0)
ax.legend(loc="upper center", bbox_to_anchor=(.45, -.18), ncol=3, frameon=False, fontsize=8.5)
ax.set_title("A1. Part de l'étudiant, de la vidéo et de l'extrait", loc="left")
sauve(f, "A1_variance")

# A2
b = pd.read_csv(TABLEAUX / "A2_temps.csv")
b = b[b.mesure == "correlation_intra_groupe"]
f, axs = plt.subplots(1, 5, figsize=(10.5, 2.9), sharey=True)
for ax, n in zip(axs, LIB):
    t = b[b.note == n]
    ax.fill_between(t.ecart_s, t.permutation_p2_5, t.permutation_p97_5, color=GRIS, lw=0,
                    label="Notes permutées (95 %)")
    ax.errorbar(t.ecart_s, t.observe, [t.observe - t.ic95_bas, t.ic95_haut - t.observe], color=BLEU, lw=2, marker="o",
                ms=6, elinewidth=1.2, label="Observé (IC à 95 %)")
    ax.axhline(0, color="#c8c8c8", lw=.8, zorder=0)
    ax.set_title(LIB[n], fontsize=10); ax.set_xticks([10, 20, 30]); ax.set_xlim(6, 34); ax.tick_params(length=0)
axs[0].set_ylabel("Corrélation entre extraits,\nau sein de l'étudiant et de la vidéo")
axs[0].yaxis.set_major_formatter(lambda v, _: fr(v, 1))
axs[2].set_xlabel("Écart entre extraits (s)")
h, l = axs[0].get_legend_handles_labels()
f.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.14), fontsize=9)
f.suptitle("A2. Lien entre extraits voisins", x=.125, y=1.06, ha="left", fontsize=11, fontweight="semibold")
sauve(f, "A2_temps")

# A3 : AUROC
c = pd.read_csv(TABLEAUX / "A3_bases_sans_video.csv").set_index(["note", "base"])
f, ax = plt.subplots(figsize=(7.6, 3.9))
for i, n in enumerate(LIB):
    for dy, m, col, mk, t in ((-.24, "taux_etudiant_sans_extrait", BLEU, "o", "Taux de l'étudiant, extrait exclu"),
                              (0, "moyenne_autre_video_du_meme_etudiant", ORANGE, "s", "Moyenne de l'étudiant sur l'autre vidéo"),
                              (.24, "etudiants_separes_video_et_position", VERT, "D", "Étudiants séparés : vidéo et position seules")):
        r = c.loc[(n, m)]
        ax.plot([r.ic95_bas, r.ic95_haut], [i + dy] * 2, color=col, lw=1.6)
        ax.plot(r.auroc, i + dy, mk, color=col, ms=7, mec="white", mew=1, label=t if i == 0 else None)
        ax.text(max(r.ic95_haut, r.auroc) + .006, i + dy, fr(r.auroc), va="center", fontsize=8.5, color=ENCRE2,
                bbox=dict(fc="white", ec="none", pad=.8))
ax.axvline(.5, color=ENCRE, lw=1, ls=(0, (3, 2)))
ax.text(.503, -.62, "hasard", fontsize=8, color=ENCRE2, va="center")
ax.set_yticks(range(len(LIB)), LIB.values()); ax.set_ylim(len(LIB) - .5, -.8); ax.set_xlim(.45, .86); ax.tick_params(length=0)
ax.set_xticks([.5, .6, .7, .8], ["0,5", "0,6", "0,7", "0,8"])
ax.set_xlabel("AUROC"); ax.legend(loc="upper center", bbox_to_anchor=(.42, -.15), ncol=1, frameon=False, fontsize=8.5)
ax.set_title("A3. Prédire sans regarder la vidéo", loc="left")
sauve(f, "A3_auroc")

# A3 : scores publies
s = pd.read_csv(TABLEAUX / "A3_scores_publies.csv")
s = s[s.note == "Engagement"]
maj, freq = s.base_classe_majoritaire_pct.iloc[0], s.base_note_frequente_etudiant_pct.iloc[0]
s = s.sort_values("exactitude_pct").reset_index(drop=True)
f, ax = plt.subplots(figsize=(7.8, 6.6))
ax.hlines(s.index, 44, s.exactitude_pct, color="#ececea", lw=1)
ax.plot(s.exactitude_pct, s.index, "o", color=BLEU, ms=7)
for x, col, t in ((maj, ENCRE, "note la plus fréquente\n" + fr(maj, 1) + " %"),
                  (freq, ORANGE, "note la plus fréquente\nde l'étudiant " + fr(freq, 1) + " %")):
    ax.axvline(x, color=col, lw=1.6, ls=(0, (4, 2)))
    ax.text(x, len(s) + .1, t, ha="center", va="bottom", fontsize=8.5, color=ENCRE2)
ax.set_yticks(s.index, s.methode, fontsize=8.5); ax.set_ylim(-.7, len(s) - .3); ax.set_xlim(44, 71)
ax.set_xlabel("Exactitude publiée, engagement à 4 niveaux (%)"); ax.tick_params(length=0)
f.suptitle("Scores publiés sur DAiSEE et bases sans image (lignes)", x=.0, y=.98, ha="left", fontsize=11, fontweight="semibold")
sauve(f, "A3_scores_publies")

# A4 (apres 06 et 07)
if (TABLEAUX / "A4_robustesse.csv").exists():
    v = pd.read_csv(TABLEAUX / "A4_video.csv")
    v = v[v.modele == "logistique_toutes_mesures"].set_index(["note", "decoupage", "mesure"])
    q = pd.read_csv(TABLEAUX / "A4_robustesse.csv").set_index(["note", "mesure"])
    N4 = {**{e: LIB[e] for e in ETATS}, "Khan_non_engage": LIB["engagement_refait_0_1"]}
    N4["Engagement"] = "Engagement faible"
    f, (a1, a2) = plt.subplots(1, 2, figsize=(10.6, 4), sharey=True, gridspec_kw=dict(wspace=.08))
    for i, n in enumerate(N4):
        r1, r2 = v.loc[(n, "separes", "intra_etudiant")], v.loc[(n, "separes", "intra_etudiant_et_video")]
        r3 = q.loc[(n, "intra_video_30_s_au_plus")]
        for dy, r, col, mk, t, h in (
                (-.25, r1, BLEU, "o", "Même étudiant (mesure principale)", r1.permutation_moyenne),
                (0, r2, ORANGE, "s", "Même étudiant, même vidéo", r2.permutation_moyenne),
                (.25, r3, VERT, "D", "Idem, 30 s d'écart au plus", r3.decalage_moyenne)):
            a1.plot([h, h], [i + dy - .1, i + dy + .1], color=ENCRE, lw=1.6,
                    label="Hasard mesuré" if i == 0 and dy == .25 else None)
            a1.plot([r.ic95_bas, r.ic95_haut], [i + dy] * 2, color=col, lw=1.6)
            a1.plot(r.auroc, i + dy, mk, color=col, ms=7, mec="white", mew=1, label=t if i == 0 else None)
            a1.text(r.ic95_haut + .005, i + dy, fr(r.auroc), va="center", fontsize=8.5, color=ENCRE2)
        for dy, dec, col, mk, t in ((-.17, "separes", BLEU, "o", "Étudiants séparés"),
                                    (.17, "communs", ORANGE, "s", "Étudiants communs")):
            r = v.loc[(n, dec, "total")]
            a2.plot([r.permutation_moyenne, r.auroc], [i + dy] * 2, color=col, lw=1.6)
            a2.plot(r.permutation_moyenne, i + dy, mk, color="white", mec=col, mew=1.5, ms=6.5)
            a2.plot(r.auroc, i + dy, mk, color=col, ms=7, label=t if i == 0 else None)
            a2.text(r.auroc + .008, i + dy, fr(r.auroc), va="center", fontsize=8.5, color=ENCRE2)
    a2.plot([], [], "o", color="white", mec=ENCRE2, mew=1.5, ms=6.5,
            label="Notes mélangées dans chaque étudiant et vidéo")
    a1.set_yticks(range(len(N4)), N4.values())
    a1.set_ylim(len(N4) - .5, -.55)
    for a, x in ((a1, (.48, .74)), (a2, (.48, .81))):
        a.set_xlim(*x)
        a.tick_params(length=0)
        a.xaxis.set_major_formatter(lambda z, _: fr(z))
        a.set_xlabel("AUROC")
        a.legend(loc="upper center", bbox_to_anchor=(.5, -.15), frameon=False, fontsize=8.5, ncol=1)
    a1.set_title("Repérer le moment (étudiants séparés)", loc="left")
    a2.set_title("Score global", loc="left")
    f.suptitle("A4. Prédire à partir de la vidéo", x=.125, y=1.02, ha="left", fontsize=11, fontweight="semibold")
    sauve(f, "A4_video")

# A4 bis (apres 09)
if (TABLEAUX / "A4_comparaison_modeles.csv").exists():
    v = pd.read_csv(TABLEAUX / "A4_comparaison_modeles.csv")
    v = v[v.decoupage == "separes"].set_index(["note", "jeu", "mesure"])
    f, axs = plt.subplots(1, 2, figsize=(10.2, 3.6), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, m, t in zip(axs, ("intra_etudiant", "total"), ("Même étudiant (repérer le moment)", "Score global")):
        for i, n in enumerate(N4):
            a, b = v.loc[(n, "simples_06", m)], v.loc[(n, "modele", m)]
            for dy, r, col, mk, nom in ((-.15, a, BLEU, "o", "Mesures simples"), (.15, b, ORANGE, "s", "Modèle de visage")):
                ax.plot([r.permutation_moyenne, r.auroc], [i + dy] * 2, color=col, lw=1.6)
                ax.plot(r.permutation_moyenne, i + dy, mk, color="white", mec=col, mew=1.5, ms=6.5)
                ax.plot(r.auroc, i + dy, mk, color=col, ms=7, label=nom if i == 0 else None)
                ax.text(r.auroc + .007, i + dy, fr(r.auroc), va="center", fontsize=8.5, color=ENCRE2)
        ax.set_title(t, loc="left"); ax.set_xlim(.49, .77); ax.tick_params(length=0)
        ax.xaxis.set_major_formatter(lambda z, _: fr(z)); ax.set_xlabel("AUROC, étudiants séparés")
    axs[0].plot([], [], "o", color="white", mec=ENCRE2, mew=1.5, ms=6.5, label="Notes mélangées dans chaque étudiant et vidéo")
    axs[0].set_yticks(range(len(N4)), N4.values()); axs[0].set_ylim(len(N4) - .5, -.5)
    f.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.12), fontsize=9)
    f.suptitle("A4 bis. Mesures simples ou modèle de visage", x=.125, y=1.03, ha="left", fontsize=11, fontweight="semibold")
    sauve(f, "A4_comparaison_modeles")

# CMOSE (apres 10 et 11)
if (TABLEAUX / "CMOSE_continuite.csv").exists():
    k = pd.read_csv(TABLEAUX / "CMOSE_continuite.csv")
    v = pd.read_csv(TABLEAUX / "CMOSE_auroc.csv").set_index(["decoupage", "mesure"])
    f, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw=dict(wspace=.42))
    x = pd.read_csv(TABLEAUX / "A2_temps.csv")
    x = x[(x.jeu == "DAiSEE") & (x.note == "Engagement") & (x.mesure == "correlation_intra_groupe")]
    z = k[k.mesure == "etiquette_finale"]
    q = k[k.mesure == "annotateurs_differents"]
    a1.axhline(0, color="#c8c8c8", lw=.8, zorder=0)
    for t, val, r, col, mk, nom in ((z.ecart_median_s, z.correlation_intra_etudiant, z, BLEU, "o", "CMOSE, note finale"),
                                    (q.ecart_median_s, q.correlation_intra_etudiant, q, ORANGE, "s", "CMOSE, deux annotateurs différents"),
                                    (x.ecart_s, x.observe, x, VERT, "D", "DAiSEE, engagement")):
        a1.errorbar(t, val, [val - r.ic95_bas, r.ic95_haut - val], color=col, lw=2, marker=mk, ms=6, elinewidth=1.2, label=nom)
    a1.set_xscale("log"); a1.set_xticks([10, 30, 60, 150, 300], ["10 s", "30 s", "1 min", "2 min 30", "5 min"]); a1.minorticks_off()
    a1.set_xlabel("Écart entre les extraits"); a1.set_ylabel("Corrélation, chez un même étudiant")
    a1.yaxis.set_major_formatter(lambda w, _: fr(w, 1)); a1.set_title("Les notes voisines se ressemblent-elles ?", loc="left")
    a1.legend(loc="upper center", bbox_to_anchor=(.5, -.17), frameon=False, fontsize=8.5)
    for i, (m_, nom) in enumerate((("total", "Score global"), ("intra_etudiant", "Même étudiant"))):
        for dy, dec, col, mk, t in ((-.15, "etudiants_separes", BLEU, "o", "Étudiants séparés"),
                                    (.15, "etudiants_communs", ORANGE, "s", "Étudiants communs")):
            r = v.loc[(dec, m_)]
            a2.plot([r.melange_moyenne] * 2, [i + dy - .09, i + dy + .09], color=ENCRE, lw=1.6,
                    label="Notes mélangées chez chaque étudiant" if i == 1 and dy > 0 else None)
            a2.plot([r.ic95_bas, r.ic95_haut], [i + dy] * 2, color=col, lw=1.6)
            a2.plot(r.auroc, i + dy, mk, color=col, ms=7, mec="white", mew=1, label=t if i == 0 else None)
            a2.text(r.ic95_haut + .006, i + dy, fr(r.auroc), va="center", fontsize=8.5, color=ENCRE2)
    a2.set_yticks([0, 1], ["Score global", "Même étudiant"]); a2.set_ylim(1.5, -.5); a2.set_xlim(.48, .84)
    a2.xaxis.set_major_formatter(lambda w, _: fr(w, 1)); a2.set_xticks([.5, .6, .7, .8]); a2.tick_params(length=0)
    a2.set_xlabel("AUROC, désengagement (CMOSE)"); a2.set_title("Effet du découpage", loc="left")
    a2.legend(loc="upper center", bbox_to_anchor=(.5, -.17), frameon=False, fontsize=8.5)
    f.suptitle("CMOSE. Des notes qui suivent le moment", x=.125, y=1.03, ha="left", fontsize=11, fontweight="semibold")
    sauve(f, "CMOSE")