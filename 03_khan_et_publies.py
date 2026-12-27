"""Accord entre l'engagement DAiSEE et l'engagement refait ; scores publies avec leur source."""
from commun import *

d = lire_daisee()
k = lire_khan().merge(d, on="ClipID", validate="one_to_one")
neuf, orig = k["New Engagement State"], k["Original Engagement State"]


def kappa(a, b):
    po, pe = (a == b).mean(), a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe)


def centre(v, g):
    return v - v.groupby(g).transform("mean")


def stats(t):
    n, o = t["New Engagement State"], t["Original Engagement State"]
    m = t.groupby("cle")[["New Engagement State", "Original Engagement State"]].mean()
    return [kappa(n, (o >= 2).astype(int)), kappa(n, (o >= 3).astype(int)), auroc(n, o),
            np.corrcoef(n, o)[0, 1], np.corrcoef(centre(n, t.cle_g), centre(o, t.cle_g))[0, 1],
            np.corrcoef(m.T)[0, 1]]


k["cle"], k["cle_g"] = k.etudiant, k.groupe
obs = stats(k)
rng = np.random.default_rng([GRAINE, 9])
par = {e: t for e, t in k.groupby("etudiant")}
noms = list(par)
bt = []
for _ in range(500):
    P = [par[noms[i]].assign(cle=str(m), cle_g=lambda x, m=m: str(m) + "_" + x.groupe)
         for m, i in enumerate(rng.integers(0, len(noms), len(noms)))]
    bt.append(stats(pd.concat(P)))
bt = np.array(bt)
r = pd.DataFrame(dict(mesure=["kappa_original_2_ou_3_contre_refait", "kappa_original_3_contre_refait",
                              "auroc_note_originale_pour_refait", "correlation_extraits",
                              "correlation_dans_etudiant_et_video", "correlation_moyennes_etudiants"],
                      estimation=obs, ic95_bas=[ic(bt[:, j])[0] for j in range(6)],
                      ic95_haut=[ic(bt[:, j])[1] for j in range(6)], extraits=len(k),
                      etudiants=k.etudiant.nunique()))
r.to_csv(TABLEAUX / "03_accord_khan_daisee.csv", index=False, float_format="%.4f")
print(r.round(3).to_string(index=False))

# Scores publies : exactitude sur 4 niveaux
G = "Gupta et al. 2016, arXiv:1609.01885, tableau 3"
PN = "Vedernikov 2026 (PriorNet), arXiv:2605.03615, tableau 2"
AK = "Abedi et Khan 2021, arXiv:2104.10122, texte"
S = []
for m, v in (("InceptionNet image", (36.5, 47.1, 70.3, 78.3)), ("InceptionNet vidéo", (32.3, 46.4, 66.3, 77.3)),
             ("C3D entraîné", (47.2, 48.6, 67.9, 78.3)), ("C3D ajusté", (45.2, 56.1, 66.3, 79.1)),
             ("LRCN", (53.7, 57.9, 72.3, 73.5))):
    S += [(e, m, x, G, "article d'origine") for e, x in zip(ETATS, v)]
S += [("Engagement", "ResNet + LSTM (Abedi et Khan 2021)", 61.15, AK, "article d'origine"),
      ("Engagement", "ResNet + TCN (Abedi et Khan 2021)", 63.9, AK, "article d'origine")]
for m, x in (("I3D (Zhang et al. 2019)", 52.35), ("HRV + forêt aléatoire (Vedernikov et al. 2024)", 54.49),
             ("3D-CNN + LSTM (Abedi et Khan 2021)", 56.61), ("R(2+1)D hybride (Sathisha et al. 2024)", 58.62),
             ("ResNet-50 + LSTM + attention (Liao et al. 2021)", 58.84), ("3D-CNN + TCN (Abedi et Khan 2021)", 59.97),
             ("LSTM + attention, comportement (Huang et al. 2019)", 60.00), ("RefEIP / ModernTCN (Li et al. 2024)", 61.20),
             ("Neural Turing Machine (Ma et al. 2021)", 61.30), ("3D DenseNet + attention (Mehta et al. 2022)", 63.59),
             ("ShuffleNet (Hu et al. 2022)", 63.90), ("PANet + STformer (Su et al. 2024)", 64.00),
             ("EfficientNet + TCN (Selim et al. 2022)", 64.67), ("FMAE (Zhang et al. 2024)", 64.74),
             ("EfficientNet + Bi-LSTM (Selim et al. 2022)", 66.39), ("TCN ordinal contrastif (Safa et al. 2025)", 67.32),
             ("TCN ordinal (Abedi et Khan 2023)", 67.40), ("EfficientNet + LSTM (Selim et al. 2022)", 67.48)):
    S.append(("Engagement", m, x, PN, "cite par PriorNet, article d'origine non relu"))
S.append(("Engagement", "PriorNet (Vedernikov 2026)", 69.06, PN, "article d'origine"))
S = pd.DataFrame(S, columns=["note", "methode", "exactitude_pct", "source", "lecture"])
# Verification des scores repris de PriorNet (25/12/2026). AR : lu dans l'article ; RE : lu dans son resume officiel
SA = "Safa et al. 2025, arXiv:2505.20676, tableau V"
AR, RE, SE = "article d'origine", "resume de l'article d'origine", "deux sources secondaires"
VERIF = {
    "ShuffleNet (Hu": (AR, "doi:10.3390/app12168007 : 63,9 (ShuffleNet v2 optimise)"),
    "TCN ordinal contrastif": (AR, SA + " : 67,32"),
    "TCN ordinal (Abedi": (AR, "arXiv:2106.10882, tableau 4 : 67,4"),
    "3D-CNN + LSTM": (AR, "arXiv:2104.10122, figure 2 : 56,61 (PriorNet indique 56,60)"),
    "3D-CNN + TCN": (AR, "arXiv:2104.10122, figure 2 : 59,97"),
    "Neural Turing": (AR, "doi:10.18178/ijiet.2021.11.3.1497, tableau 1 : 61,3 (test)"),
    "HRV": (AR, "arXiv:2404.04394, tableau 2 : 54,49 ; classes et decoupage non precises"),
    "3D DenseNet": (RE, "doi:10.1007/s10489-022-03200-4 : 63,59"),
    "RefEIP": (RE, "doi:10.32604/cmc.2024.054982 : 61,2 (quatre classes)"),
    "PANet": (RE, "doi:10.1016/j.aej.2024.06.074 : 64 (test)"),
    "R(2+1)D": (RE, "doi:10.1109/INOCON60754.2024.10512101 : 58,62 (troisieme de trois jeux cites dans l'ordre)"),
    "LSTM + attention, comportement": (RE, "doi:10.1109/ICEIEC.2019.8784559 : 60 ; validation croisee a 5 plis"),
    "EfficientNet + TCN": (RE, "doi:10.1109/ACCESS.2022.3206779 : 64,67"),
    "EfficientNet + Bi-LSTM": (RE, "doi:10.1109/ACCESS.2022.3206779 : 66,39"),
    "EfficientNet + LSTM": (RE, "doi:10.1109/ACCESS.2022.3206779 : 67,48"),
    "I3D (Zhang": (SE, AK + " : 52,35 (PriorNet arrondit a 52,40) ; le resume d'origine ne donne qu'un score a 2 classes, 98,82"),
    "ResNet-50 + LSTM": (SE, AK + " : 58,84 ; resume d'origine inaccessible"),
    "FMAE": (SE, SA + " : 64,74 ; aucun chiffre dans le resume d'origine")}
S["verification"] = ""
for m, (l, x) in VERIF.items():
    ok = S.methode.str.startswith(m) & (S.note == "Engagement")
    assert ok.sum() == 1, m
    S.loc[ok, ["lecture", "verification"]] = [l, x]
assert not S.lecture.str.contains("PriorNet").any()
S["reference"] = S.methode.str.extract(r"\(((?:[A-Z][a-z]+)[^()]*\d{4})\)$")[0].fillna("Gupta et al. 2016")
e = pd.read_csv(TABLEAUX / "A3_exactitude_4_niveaux.csv")
e = e[e.protocole.str.startswith("test officiel")].pivot(index="note", columns="base", values="exactitude") * 100
S["base_classe_majoritaire_pct"] = S.note.map(e["classe_majoritaire"])
S["base_note_frequente_etudiant_pct"] = S.note.map(e["note_la_plus_frequente_de_l_etudiant"])
S["ecart_a_classe_majoritaire"] = S.exactitude_pct - S.base_classe_majoritaire_pct
S["ecart_a_note_frequente_etudiant"] = S.exactitude_pct - S.base_note_frequente_etudiant_pct
S.to_csv(TABLEAUX / "A3_scores_publies.csv", index=False, float_format="%.2f")
print(S.drop(columns=["source", "verification"]).round(1).to_string(index=False))

# A2 : correction de Holm sur les 12 tests DAiSEE (4 notes x 3 ecarts), correlation intra-groupe
b = pd.read_csv(TABLEAUX / "A2_temps.csv")
b = b[(b.jeu == "DAiSEE") & (b.mesure == "correlation_intra_groupe")].sort_values("p")
b["p_holm"] = np.minimum(np.maximum.accumulate(b.p.values * np.arange(len(b), 0, -1)), 1)
b = b[["note", "ecart_s", "observe", "permutation_moyenne", "exces", "p", "p_holm"]]
b.to_csv(TABLEAUX / "A2_correction_holm.csv", index=False, float_format="%.5f")
print(b.round(4).to_string(index=False))