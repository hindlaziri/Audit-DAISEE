"""Verifie sur quelques etudiants que le numero d'extrait suit le temps.

Si deux extraits numerotes k et k+1 se suivent, la derniere image de k ressemble plus a la
premiere image de k+1 qu'a celle des autres extraits de la meme video.
Les videos sont lues en memoire depuis l'archive : rien n'est ecrit sur le disque.
Usage : python 02_ordre_videos.py chemin/DAiSEE.zip
"""
import io, sys, time, zipfile
import cv2
from commun import *

ETUDIANTS = ["110013", "210051", "400022", "500044",   # forme a 4 chiffres
             "248510", "202614", "334463",               # forme variable
             "337021", "882654",                         # multiples de 10
             "907001"]                                   # une seule video
d = lire_daisee()
z = zipfile.ZipFile(sys.argv[1])
chemins = {n.rsplit("/", 1)[1]: n for n in z.namelist() if n.lower().endswith((".avi", ".mp4"))}


def bouts(nom):
    cap = cv2.VideoCapture(io.BytesIO(z.read(chemins[nom])), cv2.CAP_FFMPEG, [])
    prem = der = None
    n = 0
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if n == 0:
            prem = im
        der = im
        n += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    if n == 0:
        return None
    f = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 48), interpolation=cv2.INTER_AREA).astype(float)
    return f(prem), f(der), n, n / fps if fps else np.nan


def traite(e):
    lignes = []
    for g, t in d[d.etudiant == e].sort_values("extrait").groupby("groupe"):
        r = {x: bouts(c) for x, c in zip(t.extrait, t.ClipID) if c in chemins}
        r = {x: v for x, v in r.items() if v is not None}
        if len(r) < 5:
            continue
        ex = np.array(sorted(r))
        P1 = np.array([r[x][0] for x in ex])
        D1 = np.array([r[x][1] for x in ex])
        M = np.abs(D1[:, None] - P1[None]).mean((2, 3))
        for a, x in enumerate(ex):
            autres = np.flatnonzero(ex != x)
            for lag in (-1, 1, 2, 3):
                j = np.flatnonzero(ex == x + lag)
                if len(j):
                    v = M[a, j[0]]
                    lignes.append(dict(etudiant=e, groupe=g, extrait=x, ecart=lag, difference=v,
                                       rang=(M[a, autres] < v).sum() + 1, candidats=len(autres),
                                       difference_mediane_autres=np.median(M[a, autres]), duree_s=r[x][3]))
    return lignes


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    with ProcessPoolExecutor(3, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        r = pd.DataFrame([l for p in ex.map(traite, ETUDIANTS) for l in p])
    r["premier"] = r["rang"] == 1
    r["hasard"] = 1 / r.candidats
    r["rang_relatif"] = (r["rang"] - 1) / (r.candidats - 1)
    t = r.groupby(["groupe", "ecart"]).agg(
        paires=("premier", "size"), part_premier=("premier", "mean"), hasard=("hasard", "mean"),
        rang_relatif_median=("rang_relatif", "median"), difference_mediane=("difference", "median"),
        difference_mediane_autres=("difference_mediane_autres", "median"),
        duree_mediane_s=("duree_s", "median")).reset_index()
    t.to_csv(TABLEAUX / "02_ordre_extraits_videos.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string(index=False))
    print(r.groupby("ecart")[["premier", "hasard", "rang_relatif", "difference"]].mean().round(3))
    print("%.0f s" % (time.time() - t0))