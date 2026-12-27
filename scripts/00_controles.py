"""Controles : effectifs, forme des identifiants, notes, lien avec Khan et Safa."""
import pandas as pd
from commun import *

d = lire_daisee()
print("extraits", len(d), "etudiants", d.etudiant.nunique(), "groupes etudiant-video", d.groupe.nunique())
print("ClipID en double", d.ClipID.duplicated().sum(), "| manquants", int(d[ETATS].isna().sum().sum()))
print("position (groupe, extrait) en double", d.duplicated(["groupe", "extrait"]).sum())
print("valeurs", {e: sorted(d[e].unique()) for e in ETATS})
print("\nEtudiants communs entre parties :")
s = {p: set(g.etudiant) for p, g in d.groupby("partie")}
for a, b in (("Train", "Validation"), ("Train", "Test"), ("Validation", "Test")):
    print(a, b, len(s[a] & s[b]))
print(d.groupby("partie").agg(extraits=("ClipID", "size"), etudiants=("etudiant", "nunique")))

f = d.groupby("etudiant").agg(partie=("partie", "first"), forme=("forme", "first"), n=("ClipID", "size"),
                              videos=("video", lambda x: "/".join(map(str, sorted(set(x))))),
                              ext_min=("extrait", "min"), ext_max=("extrait", "max"))
print("\n", f.groupby("forme").agg(etudiants=("n", "size"), extraits=("n", "sum"), ext_max=("ext_max", "max")))
print("\nvideos par etudiant\n", f.videos.value_counts())
print("\nnon standard\n", f[(f.forme != "4_chiffres")].to_string())
print("\nextrait max > 65\n", f[f.ext_max > 65].to_string())
f.to_csv(TABLEAUX / "00_identifiants_par_etudiant.csv")

rep = pd.DataFrame({e: d[e].value_counts().reindex(range(4), fill_value=0) for e in ETATS}).T
rep.columns = ["note_%d" % i for i in rep.columns]
rep.to_csv(TABLEAUX / "00_repartition_notes.csv")
print("\n", rep)

a = pd.read_csv(DAISEE / "AllLabels.csv", dtype={"ClipID": str})
a.columns = [c.strip() for c in a.columns]
abs_ = a[~a.ClipID.isin(d.ClipID)]
print("\nAllLabels", len(a), "absents des 3 fichiers", len(abs_), "etudiants", sorted(abs_.ClipID.str[:6].unique()))
m = a.merge(d, on="ClipID", suffixes=("_a", ""))
print("communs", len(m), "notes differentes", {e: int((m[e + "_a"] != m[e]).sum()) for e in ETATS})

k = lire_khan()
print("\nKhan", len(k), k.partie_khan.value_counts().to_dict(), "doubles", k.ClipID.duplicated().sum(),
      "manquants", k.isna().sum().to_dict())
m = k.merge(d, on="ClipID", how="left", indicator=True)
print("ClipID retrouves dans DAiSEE", (m._merge == "both").sum(), "/", len(k))
print("non retrouves", m[m._merge != "both"].ClipID.tolist()[:20])
b = m[m._merge == "both"]
print("parties", pd.crosstab(b.partie_khan, b.partie).to_string())
print("Original == Engagement DAiSEE", (b["Original Engagement State"] == b.Engagement).sum(), "/", len(b))
print(pd.crosstab(b["Original Engagement State"], b["New Engagement State"]))
print(pd.crosstab([b["Behavioral State"], b["Emotional State"]], b["New Engagement State"]))
print("absents chez Khan", pd.crosstab(d[~d.ClipID.isin(k.ClipID)].partie, "n").to_string())
