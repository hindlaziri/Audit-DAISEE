"""Lecture des notes DAiSEE et des ClipID, fonctions statistiques communes.

Les fichiers de donnees sont ouverts en lecture seule.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.stats import rankdata

RACINE = Path(__file__).resolve().parent.parent
DAISEE = RACINE / "donnees" / "daisee"
KHAN = RACINE / "donnees" / "khan_safa"
TABLEAUX = RACINE / "tableaux"
FIGURES = RACINE / "figures"
for _d in (TABLEAUX, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

GRAINE = 20261225
ETATS = ["Boredom", "Engagement", "Confusion", "Frustration"]
NOMS = {"Boredom": "Ennui", "Engagement": "Engagement",
        "Confusion": "Confusion", "Frustration": "Frustration",
        "Nouveau": "Engagement refait (0/1)",
        "Original": "Engagement DAiSEE (0-3)"}


def lire_identifiants(clip_ids):
    """Decoupe les ClipID en etudiant, video, numero d'extrait."""
    d = pd.DataFrame({"ClipID": pd.Series(clip_ids).astype(str).str.strip()})
    base = d["ClipID"].str.replace(r"\.(avi|mp4)$", "", regex=True, flags=re.I)
    if not base.str.fullmatch(r"\d{8,}").all():
        raise ValueError("ClipID inattendu : %s" % base[~base.str.fullmatch(r"\d{8,}")].tolist()[:5])
    d["base"] = base
    d["etudiant"] = base.str[:6]
    d["reste"] = base.str[6:]
    d["forme"] = ""
    d["video"] = 0
    d["extrait"] = 0
    for etu, idx in d.groupby("etudiant").groups.items():
        r = d.loc[idx, "reste"]
        if etu == "907001":
            forme, video, ext = "une_video", pd.Series(1, index=idx), r.astype(int)
        elif r.str.fullmatch(r"[12]\d{3}").all():
            forme, video, ext = "4_chiffres", r.str[0].astype(int), r.str[1:].astype(int)
        else:
            s = r.where(~r.str.startswith("0"), r.str[1:])
            forme, video, ext = "variable", s.str[0].astype(int), s.str[1:].astype(int)
        if (ext % 10 == 0).all():
            forme, ext = forme + "_x10", ext // 10
        d.loc[idx, "forme"] = forme
        d.loc[idx, "video"] = video
        d.loc[idx, "extrait"] = ext
    return d


def lire_daisee():
    parts = []
    for part, f in (("Train", "TrainLabels.csv"), ("Validation", "ValidationLabels.csv"),
                    ("Test", "TestLabels.csv")):
        t = pd.read_csv(DAISEE / f, dtype={"ClipID": str})
        t.columns = [c.strip() for c in t.columns]
        t["partie"] = part
        parts.append(t)
    d = pd.concat(parts, ignore_index=True)
    ids = lire_identifiants(d["ClipID"])
    for c in ("base", "etudiant", "reste", "forme", "video", "extrait"):
        d[c] = ids[c].values
    d["groupe"] = d["etudiant"] + "_" + d["video"].astype(str)
    return d


def lire_khan():
    parts = []
    for part, f in (("Train", "train_labels_daisee_dataset.csv"),
                    ("Test", "test_labels_daisee_dataset.csv")):
        t = pd.read_csv(KHAN / f, dtype={"ClipID": str})
        t.columns = [c.strip() for c in t.columns]
        t["partie_khan"] = part
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def codes(x):
    return np.unique(np.asarray(x), return_inverse=True)[1]


def auroc(y, s):
    """AUROC avec rangs moyens en cas d'ex aequo."""
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ic(v, a=0.05):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return np.percentile(v, [100 * a / 2, 100 * (1 - a / 2)])
