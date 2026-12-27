"""A1, A2, A3 sur DAiSEE, puis sur l'engagement refait par Khan et Safa.

Chaque couple (experience, note) est independant et a sa propre graine : le resultat ne depend
pas du nombre de processus.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import time
from concurrent.futures import ProcessPoolExecutor
from analyses import *

PROCESSUS = 5


def jeux():
    d = lire_daisee()
    k = lire_khan().merge(d, on="ClipID", how="left", validate="one_to_one")
    neuf, orig = k["New Engagement State"], k["Original Engagement State"]
    # (jeu, note, tableau, valeurs, cible, la cible correspond aux notes basses)
    return [("DAiSEE", e, d, d[e], (d[e] <= 1) if e == "Engagement" else (d[e] >= 2), e == "Engagement")
            for e in ETATS] + [
        ("Khan_Safa_7142", "engagement_refait_0_1", k, neuf, neuf == 0, True),
        ("DAiSEE_memes_7142", "engagement_origine_0_3", k, orig, orig <= 1, True),
        ("DAiSEE_memes_7142", "engagement_origine_0_1", k, (orig >= 2).astype(int), orig <= 1, True)]


def tache(a):
    exp, n = a
    t0 = time.time()
    jeu, nom, t, y, c, bas = jeux()[n]
    rng = np.random.default_rng([GRAINE, exp, n])
    if exp == 1:
        r = a1(y, t.etudiant, t.video, rng)
    elif exp == 2:
        r = a2(t, y, c, bas, rng)
    else:
        r = a3(t, y, c, bas, rng)
    r.insert(0, "note", nom)
    r.insert(0, "jeu", jeu)
    return exp, n, r, time.time() - t0


if __name__ == "__main__":
    t0 = time.time()
    res = {}
    with ProcessPoolExecutor(PROCESSUS) as ex:
        for exp, n, r, dt in ex.map(tache, [(e, n) for e in (2, 1, 3) for n in range(7)]):
            res[exp, n] = r
    print("duree totale %.0f s" % (time.time() - t0))
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 500)
    for exp, f in ((1, "A1_variance"), (2, "A2_temps"), (3, "A3_bases_sans_video")):
        r = pd.concat([res[exp, n] for n in range(7)], ignore_index=True)
        r.to_csv(TABLEAUX / (f + ".csv"), index=False, float_format="%.5f")
        print("\n", f)
        print(r.drop(columns=[c for c in ("melange_total_p97_5", "remarque", "jeu") if c in r])
              .round(4).to_string(index=False))
    d = lire_daisee()
    E = []
    for e in ETATS:
        r = exactitudes(d, d[e])
        r.insert(0, "note", e)
        E.append(r)
    E = pd.concat(E)
    E.to_csv(TABLEAUX / "A3_exactitude_4_niveaux.csv", index=False, float_format="%.4f")
    print(E.round(4).to_string(index=False))
