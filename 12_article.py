"""Redige article/Methode_et_Resultats.docx : les chiffres viennent des tableaux CSV (apres 00 a 11).

Demande Pandoc. Usage : python 12_article.py [dossier_temporaire] [--complet]
--complet : ajoute resume, introduction, travaux existants, discussion et conclusion (textes_article.py)
            et ecrit article/Article_complet.docx, sans toucher a Methode_et_Resultats.docx.
"""
import subprocess, sys, tempfile, zipfile
from lxml import etree
from commun import *

ART = RACINE / "article"
FA = ART / "figures"
FA.mkdir(parents=True, exist_ok=True)
COMPLET = "--complet" in sys.argv
sys.argv = [a for a in sys.argv if a != "--complet"]
TMP = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp())
PANDOC = r"C:\Program Files\Pandoc\pandoc.exe"

# ---------------------------------------------------------------- figures sans titre general (la legende le remplace)
import matplotlib
matplotlib.use("Agg")
import matplotlib.figure
_st = matplotlib.figure.Figure.suptitle
matplotlib.figure.Figure.suptitle = lambda self, *a, **k: None
src = (RACINE / "scripts" / "04_figures.py").read_text(encoding="utf-8").replace(
    "from commun import *", "from commun import *\nfrom pathlib import Path\nFIGURES = Path(r'%s')" % FA)
exec(compile(src, "04_figures", "exec"), {"__name__": "figures"})
matplotlib.figure.Figure.suptitle = _st
for p in FA.iterdir():
    if p.stem not in ("A2_temps", "A4_video", "CMOSE"):
        p.unlink()                      # copies creees ci-dessus, non utilisees dans l'article

# ---------------------------------------------------------------- acces aux chiffres
lit = lambda n: pd.read_csv(TABLEAUX / (n + ".csv"))
A1 = lit("A1_variance").set_index(["jeu", "note", "mesure"])
A2 = lit("A2_temps").set_index(["jeu", "note", "mesure", "ecart_s"])
HO = lit("A2_correction_holm").set_index(["note", "ecart_s"])
A3 = lit("A3_bases_sans_video").set_index(["jeu", "note", "base"])
EX = lit("A3_exactitude_4_niveaux").set_index(["note", "base", "protocole"]).exactitude
A4 = lit("A4_video"); A4 = A4[A4.modele == "logistique_toutes_mesures"].set_index(["note", "decoupage", "mesure"])
RO = lit("A4_robustesse").set_index(["note", "mesure"])
CO = lit("A4_comparaison_modeles").set_index(["note", "decoupage", "jeu", "mesure"])
CP = lit("CMOSE_parts").set_index("mesure")
CA = lit("CMOSE_auroc").set_index(["decoupage", "mesure"])
CC = lit("CMOSE_continuite").set_index(["mesure", "ecart_extraits"])
CF = lit("CMOSE_officiel").set_index("base")
CH = lit("CMOSE_humain").set_index("qui")
CX = lit("CMOSE_comparaison").set_index(["jeu", "mesure"])
KH = lit("03_accord_khan_daisee").set_index("mesure")
ACC = lit("A3_scores_publies"); ACC = ACC[ACC.note == "Engagement"]


def f(x, n=3):
    t = f"{x:.{n}f}"
    if float(t) == 0:
        t = t.lstrip("-")
    return t.replace("-", "\u2212").replace(".", ",")


def pc(x, n=1):
    return f(100 * x, n)


def ci(r, n=3, k=1, e=True):
    v = [f(k * r[c], n) for c in ("ic95_bas", "ic95_haut")]
    return "[%s\u00a0;\u00a0%s]" % tuple(v)


def avec(r, c="auroc", n=3, k=1):
    return f(k * r[c], n) + " " + ci(r, n, k)


E4, KS = ETATS, "Khan_non_engage"
KJ = ("Khan_Safa_7142", "engagement_refait_0_1")
TETE = "| | Ennui | Engagement faible | Confusion | Frustration | Khan et Safa |\n|---|---|---|---|---|---|\n"
ligne = lambda nom, v: "| " + nom + " | " + " | ".join(v) + " |\n"
notes = [("DAiSEE", e) for e in E4] + [KJ]

t2 = TETE.replace("Engagement faible", "Engagement")
for nom, m in (("Étudiant", "var_etudiant"), ("Vidéo, pour un même étudiant", "var_video_dans_etudiant"),
               ("Extrait (moment et bruit)", "var_extrait")):
    t2 += ligne(nom, [avec(A1.loc[n + (m,)], "estimation", 1, 100) for n in notes])
t2 += ligne("*Êta carré de l'étudiant (non corrigé)*", ["*" + pc(A1.loc[n + ("eta2_etudiant",)].estimation) + "*" for n in notes])

t3 = TETE
for nom, m in (("Étudiant connu, extrait exclu", "taux_etudiant_sans_extrait"),
               ("Étudiant connu, autre vidéo seulement", "moyenne_autre_video_du_meme_etudiant"),
               ("Étudiants séparés, vidéo et position", "etudiants_separes_video_et_position")):
    t3 += ligne(nom, [avec(A3.loc[n + (m,)]) if "separes" not in m else f(A3.loc[n + (m,)].auroc) for n in notes])

N5 = E4 + [KS]
t4 = TETE
t4 += ligne("**Même étudiant (mesure principale)**", ["**" + f(A4.loc[(n, "separes", "intra_etudiant")].auroc) + "** " +
                                                       ci(A4.loc[(n, "separes", "intra_etudiant")]) for n in N5])
t4 += ligne("*Notes mélangées*", ["*" + f(A4.loc[(n, "separes", "intra_etudiant")].permutation_moyenne) + "*" for n in N5])
t4 += ligne("Même étudiant, même vidéo", [f(A4.loc[(n, "separes", "intra_etudiant_et_video")].auroc) for n in N5])
t4 += ligne("Idem, 30 s d'écart au plus", [f(RO.loc[(n, "intra_video_30_s_au_plus")].auroc) for n in N5])
t4 += ligne("Score global, étudiants séparés", [f(A4.loc[(n, "separes", "total")].auroc) for n in N5])
t4 += ligne("*Notes mélangées*", ["*" + f(A4.loc[(n, "separes", "total")].permutation_moyenne) + "*" for n in N5])
t4 += ligne("Score global, étudiants communs", [f(A4.loc[(n, "communs", "total")].auroc) for n in N5])
t4 += ligne("*Notes mélangées*", ["*" + f(A4.loc[(n, "communs", "total")].permutation_moyenne) + "*" for n in N5])

c = lambda n, j, m: CO.loc[(n, "separes", j, m)]
t5 = TETE
t5 += ligne("Même étudiant : mesures simples", [f(c(n, "simples_06", "intra_etudiant").auroc) for n in N5])
t5 += ligne("Même étudiant : modèle de visage", [f(c(n, "modele", "intra_etudiant").auroc) for n in N5])
t5 += ligne("**Écart (comparaison principale)**", [avec(c(n, "modele_moins_simples", "intra_etudiant")) for n in N5])
t5 += ligne("Score global : mesures simples", [f(c(n, "simples_06", "total").auroc) for n in N5])
t5 += ligne("Score global : modèle de visage", [f(c(n, "modele", "total").auroc) for n in N5])
t5 += ligne("*Idem, notes mélangées*", ["*" + f(c(n, "modele", "total").permutation_moyenne) + "*" for n in N5])

de = A2.loc[("DAiSEE", "Engagement", "correlation_intra_groupe", 10)]
c1, c2 = CC.loc[("etiquette_finale", 1)], CC.loc[("annotateurs_differents", 1)]
pe, ac = "part_etudiant_note_finale_corrigee", "auroc_etudiant_connu_taux_sans_extrait"
t6 = "| | DAiSEE | CMOSE |\n|---|---|---|\n"
t6 += ligne("Part de l'étudiant, note finale (%)", [avec(CX.loc[(j, pe)], "estimation", 1, 100) for j in ("DAiSEE", "CMOSE")])
t6 += ligne("AUROC sans image, étudiant connu", [avec(CX.loc[(j, ac)], "estimation") for j in ("DAiSEE", "CMOSE")])
t6 += ligne("Corrélation avec l'extrait suivant, même étudiant", [avec(de, "observe") + " (10 s)",
                                                                  avec(c1, "correlation_intra_etudiant") + " (13 s)"])
t6 += ligne("Idem, entre deux annotateurs différents", ["non mesurable", avec(c2, "correlation_intra_etudiant") + " (13 s)"])

t7 = "| AUROC, désengagement | Score global | *Notes mélangées* | Même étudiant | Même étudiant, 60 s au plus |\n|---|---|---|---|---|\n"
for nom, d in (("Étudiants séparés", "etudiants_separes"), ("Séances séparées", "seances_separees"),
               ("Étudiants communs", "etudiants_communs"), ("Découpage officiel (étudiants communs)", "officiel_etudiants_communs")):
    t7 += ligne(nom, [avec(CA.loc[(d, "total")]), "*" + f(CA.loc[(d, "total")].melange_moyenne) + "*",
                      avec(CA.loc[(d, "intra_etudiant")]), avec(CA.loc[(d, "intra_etudiant_60s")])])

g = lambda m: CX.loc[("CMOSE", m)]
kh = lambda s: A2.loc[KJ + ("correlation_intra_groupe", s)].observe
base = lambda b: ACC[b].iloc[0]
maj, freq = base("base_classe_majoritaire_pct"), base("base_note_frequente_etudiant_pct")
dk = RO.loc[("Khan_moins_Engagement", "difference_memes_extraits")]
b10 = A2.loc[("DAiSEE", "Confusion", "auroc_note_presente", 10)]
b10i = A2.loc[("DAiSEE", "Confusion", "auroc_note_presente_intra_groupe", 10)]

MD = f"""---
title: "Reconnaître l'étudiant ou le moment ? Un audit des notes d'engagement de DAiSEE et CMOSE"
subtitle: "Méthode et résultats. Version de travail du 25 décembre 2026"
lang: fr-FR
---

# 1. Méthode

## 1.1. Question et principe

Un modèle qui prédit l'engagement à partir d'une vidéo peut réussir de deux façons : en repérant les moments où un étudiant décroche, ou en distinguant les étudiants souvent notés « peu engagés » des autres. Un score global ne sépare pas ces deux capacités. Nous examinons donc d'abord ce que contiennent les notes, sans aucune image, puis ce qu'un modèle vidéo en retrouve chez un même étudiant.

L'analyse comporte quatre étapes : la part de la variance des notes liée à l'étudiant (1.3), la continuité des notes dans le temps (1.4), la prédiction sans image (1.5) et la prédiction à partir de la vidéo (1.6 et 1.7). Elle est menée sur DAiSEE, puis reproduite sur CMOSE (1.8).

## 1.2. Données

**DAiSEE** (Gupta et al., 2016). Chaque extrait de 10 secondes reçoit quatre notes de 0 à 3 : ennui, engagement, confusion et frustration. Nous utilisons les 8 571 extraits des fichiers de notes officiels, qui portent sur 109 étudiants et 210 couples étudiant-vidéo. Aucun étudiant n'est commun aux parties d'entraînement, de validation et de test. L'identifiant de chaque extrait donne l'étudiant, la vidéo et la position. Nous avons vérifié cette lecture sur les vidéos de 10 étudiants : la dernière image d'un extrait ressemble davantage à la première image de l'extrait suivant qu'à celle de tout autre extrait de la même vidéo dans 96,5 % des cas (2,3 % au hasard). Une vidéo est endommagée dans l'archive ; les analyses vidéo portent donc sur 8 570 extraits.

**Notes de Khan et Safa** (2024). Ces auteurs ont noté de nouveau l'engagement de 7 142 extraits de DAiSEE (90 étudiants), avec une note binaire : engagé ou non engagé. Deux personnes ont annoté 100 vidéos, puis une seule a annoté le reste. Les identifiants des 7 142 extraits se retrouvent tous dans DAiSEE.

**CMOSE** (Wu et al., 2024). Ce jeu contient des extraits de cours en ligne consacrés à la présentation orale, de durée variable (13,7 secondes en moyenne selon ses auteurs), dont l'engagement est noté sur quatre niveaux. Les fichiers publics contiennent 12 197 extraits, contre 12 193 annoncés dans l'article, répartis en 9 séances et 103 couples séance-personne. Ils donnent aussi les notes de chaque annotateur, les horaires des extraits et des mesures vidéo I3D (Carreira et Zisserman, 2017). L'accord entre annotateurs indiqué pour chaque extrait est retrouvé à partir des notes individuelles dans tous les cas.

Tableau 1. Données et états à détecter.

| | DAiSEE | Khan et Safa | CMOSE |
|---|---|---|---|
| Extraits | 8 571 | 7 142 | 12 197 |
| Étudiants | 109 | 90 | 103 (séance-personne) |
| Annotation | une note finale par extrait | une note finale par extrait | au moins 3 notes par extrait |
| État à détecter (part des extraits) | ennui ≥ 2 ({pc(A3.loc[('DAiSEE','Boredom','taux_etudiant_sans_extrait')].prevalence)} %), engagement ≤ 1 ({pc(A3.loc[('DAiSEE','Engagement','taux_etudiant_sans_extrait')].prevalence)} %), confusion ≥ 2 ({pc(A3.loc[('DAiSEE','Confusion','taux_etudiant_sans_extrait')].prevalence)} %), frustration ≥ 2 ({pc(A3.loc[('DAiSEE','Frustration','taux_etudiant_sans_extrait')].prevalence)} %) | non engagé ({pc(A3.loc[KJ+('taux_etudiant_sans_extrait',)].prevalence)} %) | désengagé ou très désengagé (21,0 %) |

## 1.3. Part de l'étudiant dans les notes

Pour DAiSEE, la note $y_{{evk}}$ de l'extrait $k$ de la vidéo $v$ de l'étudiant $e$ est décomposée ainsi :

$$y_{{evk}} = \\mu + a_e + b_{{ev}} + \\varepsilon_{{evk}}$$

où $a_e$ est l'écart propre à l'étudiant, $b_{{ev}}$ l'écart propre à la vidéo chez cet étudiant et $\\varepsilon_{{evk}}$ le reste, qui réunit le moment et le bruit de notation. Les trois variances sont estimées par la méthode des moments pour un plan emboîté non équilibré ; une estimation négative est ramenée à zéro. Nous privilégions ces composantes à l'êta carré, que le seul hasard gonfle : avec des notes mélangées au hasard, l'êta carré de l'étudiant vaut encore 1,3 %. Les notes ordinales sont traitées comme des nombres.

## 1.4. Continuité dans le temps

Un état réel devrait souvent se prolonger d'un extrait au suivant. Nous calculons la corrélation entre les notes d'extraits séparés de 10, 20 et 30 secondes, après avoir retiré la moyenne de chaque étudiant dans chaque vidéo. Les différences stables entre étudiants ne peuvent donc pas la créer. Ce centrage rend la valeur attendue par hasard légèrement négative ; la référence est obtenue en mélangeant les notes au sein de chaque étudiant et de chaque vidéo.

## 1.5. Prédiction sans image

Nous mesurons ce qu'on obtient sans regarder la vidéo. Quand l'étudiant est connu, le score d'un extrait est la part de ses autres extraits qui présentent l'état recherché, l'extrait évalué étant exclu. Une variante plus stricte utilise seulement la moyenne des notes de l'autre vidéo du même étudiant. Quand les étudiants de test sont absents de l'entraînement, cette information n'existe pas ; seuls le numéro de la vidéo et la position de l'extrait peuvent servir.

## 1.6. Prédiction à partir de la vidéo

**Mesures simples.** Pour chaque extrait, 27 mesures décrivent la présence, la position et la taille du visage, les yeux, la bouche, le mouvement et la lumière. Elles sont calculées avec OpenCV sur 5 images par seconde, le visage étant cherché sur une image analysée sur trois. S'y ajoutent des descripteurs de l'apparence du visage (histogrammes de gradients orientés), réduits à 45 composantes principales. La mesure de la bouche ne détecte pas le sourire de façon fiable et n'est pas interprétée.

**Modèle de visage.** Nous utilisons aussi `enet_b0_8_va_mtl`, un réseau EfficientNet-B0 de la bibliothèque EmotiEffLib, déjà entraîné sur AffectNet (Mollahosseini et al., 2017) et non réentraîné ici. Il analyse une image par seconde. Nous retenons la moyenne et l'écart-type de ses 10 sorties, ainsi que 45 composantes principales de sa représentation interne.

**Modèle de prédiction.** Une régression logistique régularisée (C = 0,01, classes équilibrées) est ajustée séparément pour chaque état. La standardisation, la réduction de dimension et le modèle sont appris sur l'entraînement seulement.

**Découpages.** Les étudiants sont *séparés* quand tous les extraits d'un étudiant se trouvent dans le même pli, et *communs* quand les extraits sont répartis au hasard. Chaque découpage comporte 5 plis et est répété 5 fois.

## 1.7. AUROC chez un même étudiant

L'AUROC globale compare tous les extraits présentant l'état à tous les autres, y compris ceux d'étudiants différents. Notre mesure principale ne compare que des extraits du même étudiant :

$$A = \\frac{{\\sum_e \\sum_{{i \\in P_e}} \\sum_{{j \\in N_e}} \\left( \\mathbf{{1}}[s_i > s_j] + \\frac{{1}}{{2}}\\mathbf{{1}}[s_i = s_j] \\right)}}{{\\sum_e |P_e| \\, |N_e|}}$$

où $P_e$ et $N_e$ sont les extraits de l'étudiant $e$ avec et sans l'état, et $s_i$ le score du modèle. Une valeur de 0,60 signifie que, pour deux extraits du même étudiant, l'un avec l'état et l'autre sans, le modèle classe correctement la paire 60 fois sur 100. Les étudiants qui offrent plus de paires pèsent davantage ; ceux qui n'ont qu'un seul des deux cas ne contribuent pas. Avec des étudiants communs, seules les paires d'un même pli sont comparées.

Deux variantes limitent les comparaisons à la même vidéo, puis aux extraits distants de 30 secondes au plus. La seconde réduit l'effet d'une dérive lente de la lumière ou de la posture.

## 1.8. Réplication sur CMOSE

L'étudiant est ici un couple séance-personne. Comme chaque personne n'apparaît que dans une séance au sens des identifiants, la vidéo ne peut pas être séparée de l'étudiant ; pour comparer les deux jeux, la part de l'étudiant est donc recalculée sur DAiSEE sans ce niveau.

**Signal partagé entre annotateurs.** Les trois annotateurs les plus complets de chaque séance sont retenus (12 196 extraits). La covariance entre les notes de deux annotateurs *différents* ne contient pas le bruit propre à chacun. Nous la séparons en une part liée à l'étudiant et une part liée au moment. La continuité est aussi calculée entre un annotateur pour un extrait et un autre annotateur pour l'extrait suivant.

**Modèle vidéo.** La même régression est appliquée à 100 composantes principales des mesures I3D fournies (11 902 extraits ; 295 n'ont pas de mesures). Trois découpages sont comparés : étudiants séparés, étudiants communs et séances entières séparées. La limite de 30 secondes est portée à 60 secondes, car les extraits sont plus longs.

**Repère humain.** La référence est l'accord entre deux annotateurs. Nous calculons l'AUROC du troisième annotateur, puis celle du modèle, sur les mêmes extraits.

**Découpage officiel.** Nous évaluons sur ce découpage trois prédictions sans image, fixées sans réglage : la note la plus fréquente de l'étudiant, la note de son extrait d'entraînement le plus proche dans le temps, et un vote de ses extraits d'entraînement pondéré par $\\exp(-\\Delta t / 60)$, avec $\\Delta t$ en secondes.

## 1.9. Analyse statistique

Les intervalles à 95 % sont obtenus par bootstrap sur les étudiants (500 à 2 000 tirages selon l'analyse), sans réentraîner les modèles. Ceux des exactitudes du découpage officiel de CMOSE font exception : ils rééchantillonnent les extraits. Les valeurs p viennent de 1 000 à 2 000 permutations des notes au sein de chaque étudiant et de chaque vidéo pour DAiSEE, et de chaque étudiant pour CMOSE. Pour respecter la continuité des notes, un second test les décale dans le temps de façon circulaire ; c'est le test principal pour CMOSE. La comparaison entre modèles repose sur un bootstrap apparié. La correction de Holm est appliquée aux 12 tests de continuité, aux 4 tests principaux de la prédiction vidéo et aux 4 comparaisons de modèles.

La mesure principale, les modèles et les tests de la prédiction vidéo, de la comparaison des modèles et de la réplication ont été fixés par écrit dans les programmes avant de voir leurs résultats, sans préenregistrement public. Les contrôles par décalage et à 30 secondes sur DAiSEE, ainsi que la comparaison appariée des découpages de CMOSE, ont été ajoutés ensuite. Les autres analyses sont exploratoires.

Les programmes ont été vérifiés sur des données fabriquées. Avec des notes de CMOSE dépendant seulement de l'étudiant, l'AUROC chez un même étudiant reste proche de 0,50, même quand le score global atteint 0,78.

# 2. Résultats

## 2.1. L'étudiant explique une part limitée des notes

Dans DAiSEE, l'étudiant explique de {pc(A1.loc[('DAiSEE','Frustration','var_etudiant')].estimation)} % (frustration) à {pc(A1.loc[('DAiSEE','Boredom','var_etudiant')].estimation)} % (ennui) de la variance (tableau 2). Cet effet dépasse toujours le hasard (p = 0,0005). L'essentiel de la variance se trouve entre les extraits d'une même vidéo, mais cette part mêle le moment et le bruit de notation, que DAiSEE ne permet pas de séparer.

Tableau 2. Part de la variance des notes (%), avec intervalle à 95 %.

{t2}

## 2.2. Dans DAiSEE, les notes voisines se ressemblent très peu

À 10 secondes d'écart, la corrélation chez un même étudiant est de {f(A2.loc[('DAiSEE','Boredom','correlation_intra_groupe',10)].observe)} pour l'ennui, {f(de.observe)} pour l'engagement, {f(A2.loc[('DAiSEE','Confusion','correlation_intra_groupe',10)].observe)} pour la confusion et {f(A2.loc[('DAiSEE','Frustration','correlation_intra_groupe',10)].observe)} pour la frustration (figure 1). Après correction de Holm, elle dépasse le hasard aux trois écarts pour l'ennui (p de {f(HO.loc[('Boredom',10)].p_holm)} à {f(HO.loc[('Boredom',30)].p_holm)}), à 10 secondes pour l'engagement (p = {f(HO.loc[('Engagement',10)].p_holm)}) et à 20 secondes seulement pour la confusion (p = {f(HO.loc[('Confusion',20)].p_holm)}). Aucun effet n'est démontré pour la frustration. Même significatifs, ces liens restent très faibles.

Les notes de Khan et Safa, sur les mêmes vidéos, sont nettement plus continues : {f(kh(10))}, {f(kh(20))} et {f(kh(30))} à 10, 20 et 30 secondes. Elles s'accordent pourtant peu avec DAiSEE (kappa de {f(KH.loc['kappa_original_2_ou_3_contre_refait'].estimation, 2)}). Comme une seule personne a annoté la plupart des extraits, cette continuité peut refléter l'état de l'étudiant, les habitudes de l'annotateur, ou les deux.

![Corrélation entre notes voisines pour les quatre notes de DAiSEE et celles de Khan et Safa](figures/A2_temps.png){{width=16cm}}

Figure 1. Corrélation entre extraits voisins, au sein d'un étudiant et d'une vidéo. Bande grise : 95 % des valeurs obtenues avec des notes mélangées. Barres : intervalle à 95 %.

Une AUROC globale peut masquer cette faiblesse. La note de confusion présente prédit celle de l'extrait suivant avec une AUROC de {f(b10.observe)}, mais des notes mélangées au sein de chaque étudiant et de chaque vidéo donnent déjà {f(b10.permutation_moyenne)}. Chez un même étudiant et dans une même vidéo, l'AUROC tombe à {f(b10i.observe)}.

## 2.3. Connaître l'étudiant suffit pour dépasser 0,70 sans image

Quand l'étudiant est connu, ses autres notes donnent une AUROC de {f(A3.loc[('DAiSEE','Confusion','taux_etudiant_sans_extrait')].auroc)} à {f(A3.loc[('DAiSEE','Boredom','taux_etudiant_sans_extrait')].auroc)} dans DAiSEE, sans aucune image (tableau 3). Quand les étudiants de test sont nouveaux, la vidéo et la position donnent un résultat proche de 0,50.

Tableau 3. AUROC sans image. Khan et Safa : état « non engagé ».

{t3}

Sur le test officiel de DAiSEE, répondre toujours la note d'engagement la plus fréquente donne {f(maj, 1)} % d'exactitude à quatre niveaux. Répondre la note la plus fréquente de chaque étudiant, calculée sur ses autres extraits, donne {f(freq, 1)} %. Parmi les {len(ACC)} scores publiés que nous avons relevés, {int((ACC.exactitude_pct < maj).sum())} sont inférieurs à la première valeur et {int((ACC.exactitude_pct < freq).sum())} à la seconde ; les protocoles varient d'un article à l'autre, et {int(ACC.lecture.str.startswith('deux').sum())} de ces scores n'ont pas pu être relus dans l'article d'origine. Ce second repère utilise des notes dont les modèles publiés ne disposent pas : il situe les scores, mais ne montre pas que ces modèles reconnaissent l'étudiant.

## 2.4. La vidéo permet de repérer le moment, mais faiblement

Chez des étudiants jamais vus, les mesures simples repèrent le moment pour les quatre notes de DAiSEE (tableau 4). L'AUROC chez un même étudiant va de {f(A4.loc[('Frustration','separes','intra_etudiant')].auroc)} à {f(A4.loc[('Engagement','separes','intra_etudiant')].auroc)} (p = 0,002 après correction de Holm). Le signal subsiste entre extraits distants de 30 secondes au plus (p ≤ 0,002) et résiste au décalage circulaire des notes. Une dérive lente de l'image ne suffit donc pas à l'expliquer.

Tableau 4. AUROC à partir des mesures simples. Sauf mention contraire, les étudiants sont séparés.

{t4}

Le score global donne une image plus favorable, surtout avec des étudiants communs (figure 2). Pour l'engagement, il atteint alors {f(A4.loc[('Engagement','communs','total')].auroc)}, mais reste à {f(A4.loc[('Engagement','communs','total')].permutation_moyenne)} quand les notes sont mélangées au sein de chaque étudiant et de chaque vidéo. Pour la frustration, l'écart avec les notes mélangées n'est pas significatif (p = {f(A4.loc[('Frustration','communs','total')].p, 2)}). Même avec des étudiants séparés, le score global dépasse 0,50 après mélange : il récompense donc encore en partie la distinction entre étudiants.

![AUROC chez un même étudiant et score global, à partir de la vidéo](figures/A4_video.png){{width=16cm}}

Figure 2. À gauche : repérer le moment chez un même étudiant. À droite : score global selon le découpage ; symboles vides : notes mélangées.

Sur les mêmes extraits et au sein d'une même vidéo, l'AUROC est de {f(RO.loc[(KS,'memes_extraits_que_Khan')].auroc)} avec les notes de Khan et Safa et de {f(RO.loc[('Engagement','memes_extraits_que_Khan')].auroc)} avec celles de DAiSEE. L'écart ({avec(dk)}) n'est pas démontré.

**Avec un modèle de visage.** Le modèle déjà entraîné repère mieux le moment pour l'ennui, la confusion et la frustration (p = 0,004 après correction de Holm ; tableau 5). Aucun gain n'est démontré pour l'engagement (p = {f(c('Engagement','modele_moins_simples','intra_etudiant').p, 2)}), ni pour les notes de Khan et Safa (p = {f(c(KS,'modele_moins_simples','intra_etudiant').p, 2)}). Dans les cinq cas, le score global augmente davantage que l'AUROC chez un même étudiant. Cette différence entre les deux gains n'a pas été testée, mais elle suggère qu'un meilleur score global ne traduit pas toujours, dans la même mesure, un meilleur repérage du moment.

Tableau 5. AUROC avec les mesures simples et avec le modèle de visage, étudiants séparés.

{t5}

## 2.5. Dans CMOSE, les notes suivent le moment

La part de l'étudiant et la prédiction sans image sont presque identiques dans DAiSEE et CMOSE (tableau 6). La continuité, elle, est très différente : la corrélation avec l'extrait suivant est de {f(c1.correlation_intra_etudiant)} dans CMOSE, contre {f(de.observe)} dans DAiSEE. Elle diminue ensuite jusqu'à {f(CC.loc[('etiquette_finale',5)].correlation_intra_etudiant)} après environ 1 min 15 et n'est plus détectable après 5 minutes (figure 3). Entre deux annotateurs différents, la corrélation avec l'extrait suivant reste de {f(c2.correlation_intra_etudiant)} ; les habitudes propres à un annotateur ne suffisent donc pas à l'expliquer.

Tableau 6. Notes d'engagement de DAiSEE et de CMOSE.

{t6}

Les notes individuelles permettent d'isoler le signal du moment. Dans CMOSE, {pc(CP.loc['part_moment_commune_aux_annotateurs'].estimation)} % de la variance vient du moment et est partagée entre annotateurs, {pc(CP.loc['part_etudiant'].estimation)} % vient de l'étudiant et {pc(CP.loc['part_desaccord_annotateurs'].estimation)} % correspond au désaccord entre annotateurs. L'étudiant représente ainsi {pc(CP.loc['etudiant_dans_le_signal_commun'].estimation)} % {ci(CP.loc['etudiant_dans_le_signal_commun'], 1, 100)} du signal partagé.

![Continuité des notes dans CMOSE et DAiSEE, et effet du découpage dans CMOSE](figures/CMOSE.png){{width=16cm}}

Figure 3. À gauche : corrélation entre extraits d'un même étudiant selon leur écart (échelle logarithmique). À droite : effet du découpage dans CMOSE ; traits noirs : notes mélangées chez chaque étudiant.

Avec des étudiants séparés, le modèle vidéo atteint une AUROC de {avec(CA.loc[('etudiants_separes','intra_etudiant')])} chez un même étudiant (p = 0,0005). Le résultat est voisin quand des séances entières sont séparées (tableau 7). Face à l'accord de deux annotateurs, le troisième atteint {f(CH.loc['un_annotateur'].auroc_intra_etudiant)} et le modèle {f(CH.loc['modele_I3D_etudiants_separes'].auroc_intra_etudiant)} sur les mêmes extraits, soit un écart de {avec(CH.loc['ecart'], 'auroc_intra_etudiant')}.

## 2.6. Mélanger les étudiants augmente surtout le score global

Les 100 étudiants du test officiel de CMOSE figurent tous aussi dans l'entraînement. L'article décrit un partage aléatoire et ne mentionne pas de séparation des étudiants.

Tableau 7. AUROC dans CMOSE selon le découpage.

{t7}

Dans une comparaison appariée, avec un nouveau tirage des étudiants séparés, mélanger les étudiants augmente le score global de {avec(g('gain_communs_moins_separes_total'), 'estimation')}, mais l'AUROC chez un même étudiant de seulement {avec(g('gain_communs_moins_separes_intra'), 'estimation')}. La différence entre ces deux gains est de {avec(g('gain_total_moins_gain_intra'), 'estimation')}.

Sur le test officiel, répondre toujours « engagé » donne {pc(CF.loc['classe_majoritaire'].exactitude)} % d'exactitude à quatre niveaux. La note la plus fréquente de l'étudiant donne {pc(CF.loc['note_la_plus_frequente_de_l_etudiant'].exactitude)} %, et le vote de ses extraits d'entraînement voisins {pc(CF.loc['vote_pondere_60s'].exactitude)} %. Wu et al. (2024) publient jusqu'à 78,1 % avec la vidéo et 78,6 % en ajoutant le son. Leurs modèles dépassent donc ces repères, et rien ici ne montre qu'ils se contentent de reconnaître l'étudiant.

## 2.7. Portée des résultats

- **La cause de l'écart entre DAiSEE et CMOSE n'est pas établie.** Les deux jeux diffèrent par la situation, la durée des extraits et la façon d'annoter. Les annotateurs de CMOSE ont pu voir les extraits dans l'ordre, ce qui pourrait créer une partie de la continuité.
- **« Étudiant » recouvre aussi le contexte.** La caméra, la lumière ou le lieu changent avec la personne. Dans CMOSE, quelqu'un qui participe à deux séances compterait deux fois.
- **Nos modèles sont simples.** Un modèle plus puissant pourrait mieux repérer le moment, l'étudiant, ou les deux. Dans DAiSEE, sans notes individuelles, le meilleur score possible reste inconnu.

# Disponibilité des données

DAiSEE est diffusé par ses auteurs (Gupta et al., 2016). CMOSE est diffusé sous licence CC BY-SA 4.0 (dépôt Hugging Face `cwuau/CMOSE`, version `5e95124`). Le dépôt des notes de Khan et Safa n'indique aucune licence ; leurs fichiers ne sont donc pas redistribués.

# Références

Carreira, J., et Zisserman, A. (2017). *Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset*. arXiv:1705.07750.

Gupta, A., D'Cunha, A., Awasthi, K., et Balasubramanian, V. (2016). *DAiSEE: Towards User Engagement Recognition in the Wild*. arXiv:1609.01885.

Khan, S., et Safa, S. (2024). *Revisiting Annotations in Online Student Engagement*. ICCDE 2024, p. 111-117. doi:10.1145/3641181.3641186.

Mollahosseini, A., Hasani, B., et Mahoor, M. H. (2017). *AffectNet: A Database for Facial Expression, Valence, and Arousal Computing in the Wild*. arXiv:1708.03985.

Wu, C.-H., Liu, S.-Y., Huang, X., Wang, X., Zhang, R., Minciullo, L., Yiu, W. K., Kwan, K., et Cheng, K.-T. (2024). *CMOSE: Comprehensive Multi-Modality Online Student Engagement Dataset with High-Quality Labels*. CVPR Workshops, p. 4636-4645. arXiv:2312.09066.
"""
if COMPLET:
    exec(compile((RACINE / "scripts" / "textes_article.py").read_text(encoding="utf-8"), "textes_article", "exec"))
    MD = assemble(MD)
assert "nan" not in re.sub(r"[A-Za-zÀ-ÿ]*nan[A-Za-zÀ-ÿ]+|[A-Za-zÀ-ÿ]+nan", "", MD), "valeur manquante"
# espaces insecables francaises (hors titres anglais, sans espace avant la ponctuation)
MD = re.sub(r"(?<=\S) (?=[:;?!%»])", "\u00a0", MD)
MD = MD.replace("« ", "«\u00a0")
MD = re.sub(r"(?<=\d) (?=\d{3}\b)", "\u00a0", MD)
MD = re.sub(r"(?m)^((?:Tableau|Figure) \d\.) ", r"**\1** ", MD)
(TMP / "article.md").write_text(MD, encoding="utf-8")

# ---------------------------------------------------------------- modele de style
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_ = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
q = lambda t: "{%s}%s" % (W, t)
ref = TMP / "ref.docx"
ref.write_bytes(subprocess.run([PANDOC, "--print-default-data-file", "reference.docx"], capture_output=True, check=True).stdout)


def refait(src, dst, change, ajout=None):
    with zipfile.ZipFile(src) as z:
        c_ = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    for n, fn in change.items():
        x = etree.fromstring(c_[n]); fn(x)
        c_[n] = etree.tostring(x, xml_declaration=True, encoding="UTF-8", standalone=True)
    c_.update(ajout or {})
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for n in sorted(c_, key=lambda n: n != "[Content_Types].xml"):
            z.writestr(n, c_[n])


ENC, POL = "1F2937", "Calibri"
STY = {  # taille (demi-points), gras, couleur, avant, apres, interligne, solidaire
    "Title": (36, 1, ENC, 0, 80, 252, 1), "Subtitle": (22, 0, "5B6472", 0, 320, 252, 1),
    "Heading1": (30, 1, ENC, 400, 120, 252, 1), "Heading2": (24, 1, ENC, 280, 80, 252, 1),
    "BodyText": (22, 0, None, 0, 140, 276, 0), "FirstParagraph": (22, 0, None, 0, 140, 276, 0),
    "Compact": (22, 0, None, 0, 80, 264, 0)}


def styles(x):
    for s in x.iter(q("style")):
        k = STY.get(s.get(q("styleId")))
        if not k:
            continue
        for t in ("pPr", "rPr"):
            for e in s.findall(q(t)):
                s.remove(e)
        niveau = {"Heading1": 0, "Heading2": 1}.get(s.get(q("styleId")))
        p = etree.SubElement(s, q("pPr"))
        if k[6]:
            etree.SubElement(p, q("keepNext")); etree.SubElement(p, q("keepLines"))
        etree.SubElement(p, q("spacing"), {q("before"): str(k[3]), q("after"): str(k[4]), q("line"): str(k[5]), q("lineRule"): "auto"})
        if niveau is not None:
            etree.SubElement(p, q("outlineLvl"), {q("val"): str(niveau)})
        r = etree.SubElement(s, q("rPr"))
        etree.SubElement(r, q("rFonts"), {q(a): POL for a in ("ascii", "hAnsi", "cs", "eastAsia")})
        if k[1]:
            etree.SubElement(r, q("b"))
        if k[2]:
            etree.SubElement(r, q("color"), {q("val"): k[2]})
        etree.SubElement(r, q("sz"), {q("val"): str(k[0])}); etree.SubElement(r, q("szCs"), {q("val"): str(k[0])})
    for e in x.iter(q("lang")):
        e.set(q("val"), "fr-FR")


refait(ref, TMP / "ref2.docx", {"word/styles.xml": styles})
subprocess.run([PANDOC, str(TMP / "article.md"), "-f", "markdown-implicit_figures", "-o", str(TMP / "brut.docx"),
                "--reference-doc", str(TMP / "ref2.docx"), "--resource-path", str(ART)], check=True)
subprocess.run([PANDOC, str(TMP / "article.md"), "-f", "markdown-implicit_figures", "-s", "--embed-resources", "--mathml",
                "-o", str(TMP / "apercu.html"), "--resource-path", str(ART)], check=True)

LARG = 9070
COLS = {4: [1750, 3320, 1900, 2100], 6: [1570] + [1500] * 5, 3: [3470, 2800, 2800], 5: [2030, 1860, 1300, 1940, 1940]}


def corps(x):
    B = x.find(q("body"))
    for t in B.iter(q("tbl")):
        lignes = t.findall(q("tr"))
        n = len(lignes[0].findall(q("tc")))
        w = COLS[n]
        w[-1] += LARG - sum(w)
        for e in t.findall(q("tblPr")) + t.findall(q("tblGrid")):
            t.remove(e)
        pr, gr = etree.Element(q("tblPr")), etree.Element(q("tblGrid"))
        etree.SubElement(pr, q("tblW"), {q("w"): str(LARG), q("type"): "dxa"})
        b = etree.SubElement(pr, q("tblBorders"))
        for c_, z in (("top", 8), ("bottom", 8), ("insideH", 4)):
            etree.SubElement(b, q(c_), {q("val"): "single", q("sz"): str(z), q("space"): "0",
                                        q("color"): "8A94A3" if z == 8 else "DDE1E6"})
        etree.SubElement(pr, q("tblLayout"), {q("type"): "fixed"})
        m = etree.SubElement(pr, q("tblCellMar"))
        for c_, z in (("top", 50), ("left", 40), ("bottom", 50), ("right", 40)):
            etree.SubElement(m, q(c_), {q("w"): str(z), q("type"): "dxa"})
        for v in w:
            etree.SubElement(gr, q("gridCol"), {q("w"): str(v)})
        t.insert(0, pr); t.insert(1, gr)
        for i, l in enumerate(lignes):
            for e in l.findall(q("trPr")):
                l.remove(e)
            tp = etree.Element(q("trPr")); etree.SubElement(tp, q("cantSplit"))
            if i == 0:
                etree.SubElement(tp, q("tblHeader"))
            l.insert(0, tp)
            for j, cel in enumerate(l.findall(q("tc"))):
                for e in cel.findall(q("tcPr")):
                    cel.remove(e)
                cp = etree.Element(q("tcPr"))
                etree.SubElement(cp, q("tcW"), {q("w"): str(w[j]), q("type"): "dxa"})
                if i == 0:
                    etree.SubElement(cp, q("shd"), {q("val"): "clear", q("color"): "auto", q("fill"): "EEF2F7"})
                etree.SubElement(cp, q("vAlign"), {q("val"): "center"})
                cel.insert(0, cp)
                for p in cel.findall(q("p")):
                    for e in p.findall(q("pPr")):
                        p.remove(e)
                    pp = etree.Element(q("pPr"))
                    etree.SubElement(pp, q("pStyle"), {q("val"): "Compact"})
                    if i < len(lignes) - 1:
                        etree.SubElement(pp, q("keepNext"))
                    etree.SubElement(pp, q("spacing"), {q("before"): "0", q("after"): "0", q("line"): "240", q("lineRule"): "auto"})
                    etree.SubElement(pp, q("jc"), {q("val"): "left" if j == 0 or n == 4 else "center"})
                    p.insert(0, pp)
                    for r in p.iter(q("r")):
                        rp = r.find(q("rPr"))
                        if rp is None:
                            rp = etree.Element(q("rPr")); r.insert(0, rp)
                        if i == 0 and rp.find(q("b")) is None:
                            rp.insert(0, etree.Element(q("b")))
                        etree.SubElement(rp, q("sz"), {q("val"): "18"})
        # un peu d'air apres le tableau
        s = t.getnext()
        if s is not None and s.tag == q("p"):
            pp = s.find(q("pPr"))
            sty = pp.find(q("pStyle")).get(q("val")) if pp is not None and pp.find(q("pStyle")) is not None else ""
            if not sty.startswith("Heading"):
                if pp is None:
                    pp = etree.Element(q("pPr")); s.insert(0, pp)
                e = etree.Element(q("spacing"), {q("before"): "200"})
                k = pp.find(q("pStyle"))
                pp.insert(0 if k is None else 1, e)
    for p in B.findall(q("p")):
        tx = "".join(p.itertext())
        fig = p.find(".//" + q("drawing")) is not None
        if re.match(r"Tableau \d\.", tx) or fig:
            pp = p.find(q("pPr"))
            if pp is None:
                pp = etree.Element(q("pPr")); p.insert(0, pp)
            k = pp.find(q("pStyle"))
            pp.insert(0 if k is None else 1, etree.Element(q("keepNext")))
    sp = B.find(q("sectPr"))
    if sp is None:
        sp = etree.SubElement(B, q("sectPr"))
    for e in list(sp):
        sp.remove(e)
    etree.SubElement(sp, q("footerReference"), {q("type"): "default", "{%s}id" % R_: "rIdPied"})
    etree.SubElement(sp, q("pgSz"), {q("w"): "11906", q("h"): "16838"})
    etree.SubElement(sp, q("pgMar"), {q(a): v for a, v in dict(top="1417", right="1418", bottom="1417", left="1418",
                                                               header="709", footer="709", gutter="0").items()})


def relations(x):
    etree.SubElement(x, "{%s}Relationship" % x.nsmap[None], Id="rIdPied", Target="footer_page.xml", Type=R_ + "/footer")


def types(x):
    etree.SubElement(x, "{%s}Override" % x.nsmap[None], PartName="/word/footer_page.xml",
                     ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml")


PIED = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:ftr xmlns:w="%s"><w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
        '<w:fldSimple w:instr=" PAGE "><w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="18"/></w:rPr>'
        '<w:t>1</w:t></w:r></w:fldSimple></w:p></w:ftr>' % W).encode()
sortie = ART / ("Article_complet.docx" if COMPLET else "Methode_et_Resultats.docx")
refait(TMP / "brut.docx", sortie, {"word/document.xml": corps, "word/_rels/document.xml.rels": relations,
                                   "[Content_Types].xml": types}, {"word/footer_page.xml": PIED})
print(sortie, sortie.stat().st_size // 1024, "Ko")
