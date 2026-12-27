"""A4, etape 1 : mesures simples du visage et du mouvement, une ligne par extrait.

Les videos sont lues en memoire depuis l'archive : aucune image n'est ecrite sur le disque.
Un fichier de mesures par etudiant ; un etudiant deja traite est saute (reprise possible).
Usage : python 05_mesures_video.py chemin/DAiSEE.zip [--etudiants a,b,c] [--max N] [--sortie dossier]
"""
import argparse, io, os, time, zipfile, zlib
import cv2
from commun import *

IPS = 5            # images analysees par seconde (mouvement)
PAS_VISAGE = 3     # visage cherche une image analysee sur 3
HOG = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)
SIMPLES = ["images", "duree_s", "visage_part", "visage_x", "visage_y", "visage_taille",
           "visage_x_et", "visage_y_et", "visage_taille_et", "visage_deplacement",
           "visage_deplacement_max", "yeux_moyenne", "yeux_aucun_part", "sourire_part",
           "mouv_total", "mouv_total_et", "mouv_total_max", "mouv_visage", "mouv_visage_et",
           "mouv_visage_max", "mouv_haut_visage", "mouv_bas_visage", "mouv_hors_visage",
           "lumiere", "contraste", "lumiere_visage", "contraste_visage", "lumiere_et"]


def prepare(zip_):
    global Z, CHEMINS, C_VIS, C_YEUX, C_SOUR
    cv2.setNumThreads(1)
    Z = zipfile.ZipFile(zip_)
    CHEMINS = {n.rsplit("/", 1)[1]: n for n in Z.namelist() if n.lower().endswith((".avi", ".mp4"))}
    h = cv2.data.haarcascades
    C_VIS = cv2.CascadeClassifier(h + "haarcascade_frontalface_alt2.xml")
    C_YEUX = cv2.CascadeClassifier(h + "haarcascade_eye_tree_eyeglasses.xml")
    C_SOUR = cv2.CascadeClassifier(h + "haarcascade_smile.xml")


def mesure(nom):
    vide = np.full(len(SIMPLES), np.nan), np.full(HOG.getDescriptorSize(), np.nan), np.full(HOG.getDescriptorSize(), np.nan)
    if nom not in CHEMINS:
        return vide
    try:
        octets = Z.read(CHEMINS[nom])
    except (zipfile.BadZipFile, zlib.error) as err:      # video abimee dans l'archive : extrait exclu
        print("ILLISIBLE", nom, err, flush=True)
        return vide
    cap = cv2.VideoCapture(io.BytesIO(octets), cv2.CAP_FFMPEG, [])
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 < fps < 121 else 30.0
    pas = max(1, round(fps / IPS))
    n, im = 0, []
    while cap.grab():
        if n % pas == 0:
            ok, x = cap.retrieve()
            if ok:
                g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
                im.append(cv2.resize(g, (320, 240), interpolation=cv2.INTER_AREA))
        n += 1
    if len(im) < 5:
        return vide
    boites, yeux, sour, hogs, lv, cv_ = [], [], [], [], [], []
    for k in range(0, len(im), PAS_VISAGE):
        r = C_VIS.detectMultiScale(im[k], 1.15, 4, minSize=(40, 40))
        if len(r) == 0:
            continue
        x, y, w, h = max(r, key=lambda b: b[2] * b[3])
        boites.append((k, x, y, w, h))
        v = cv2.resize(im[k][y:y + h, x:x + w], (96, 96))
        yeux.append(min(2, len(C_YEUX.detectMultiScale(v[:58], 1.1, 3, minSize=(12, 12)))))
        sour.append(len(C_SOUR.detectMultiScale(v[48:], 1.2, 15, minSize=(24, 12))) > 0)
        lv.append(v.mean()); cv_.append(v.std())
        hogs.append(HOG.compute(cv2.equalizeHist(cv2.resize(v, (48, 48)))).ravel())
    pile = np.array(im, np.float32)
    lum = pile.mean((1, 2))
    # difference entre images, corrigee du changement global de lumiere
    D = np.abs(np.diff(pile - lum[:, None, None], axis=0))
    mt = D.mean((1, 2))
    s = dict.fromkeys(SIMPLES, np.nan)
    s.update(images=n, duree_s=n / fps, visage_part=len(boites) / len(range(0, len(im), PAS_VISAGE)),
             mouv_total=mt.mean(), mouv_total_et=mt.std(), mouv_total_max=mt.max(),
             lumiere=lum.mean(), contraste=pile.std((1, 2)).mean(), lumiere_et=lum.std())
    hm = hs = vide[1]
    if boites:
        b = np.array(boites, float)
        cx, cy, t = b[:, 1] + b[:, 3] / 2, b[:, 2] + b[:, 4] / 2, b[:, 3]
        x, y, w, h = np.median(b[:, 1:], 0).astype(int)
        V = D[:, y:y + h, x:x + w]
        mv = V.mean((1, 2))
        s.update(visage_x=cx.mean(), visage_y=cy.mean(), visage_taille=t.mean(),
                 visage_x_et=cx.std(), visage_y_et=cy.std(), visage_taille_et=t.std(),
                 yeux_moyenne=np.mean(yeux), yeux_aucun_part=np.mean(np.array(yeux) == 0),
                 sourire_part=np.mean(sour), mouv_visage=mv.mean(), mouv_visage_et=mv.std(),
                 mouv_visage_max=mv.max(), mouv_haut_visage=V[:, :h // 2].mean(),
                 mouv_bas_visage=V[:, h // 2:].mean(),
                 mouv_hors_visage=(D.sum() - V.sum()) / (D.size - V.size),
                 lumiere_visage=np.mean(lv), contraste_visage=np.mean(cv_))
        if len(b) > 1:
            dep = np.hypot(np.diff(cx), np.diff(cy)) / t.mean()
            s.update(visage_deplacement=dep.mean(), visage_deplacement_max=dep.max())
        H = np.array(hogs)
        hm, hs = H.mean(0), H.std(0)
    return np.array([s[c] for c in SIMPLES], float), hm, hs


def traite(a):
    e, noms, sortie = a
    t0 = time.time()
    r = [mesure(n) for n in noms]
    tmp = os.path.join(sortie, e + ".tmp.npz")
    np.savez_compressed(tmp, ClipID=np.array(noms), simples=np.array([x[0] for x in r]),
                        hog_moy=np.array([x[1] for x in r], np.float32),
                        hog_et=np.array([x[2] for x in r], np.float32), noms=np.array(SIMPLES))
    os.replace(tmp, os.path.join(sortie, e + ".npz"))
    return e, len(noms), time.time() - t0


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed
    p = argparse.ArgumentParser()
    p.add_argument("zip")
    p.add_argument("--etudiants")
    p.add_argument("--max", type=int)
    p.add_argument("--sortie", default=str(RACINE / "donnees" / "mesures_video"))
    p.add_argument("--processus", type=int, default=3)
    o = p.parse_args()
    os.makedirs(o.sortie, exist_ok=True)
    d = lire_daisee().sort_values(["etudiant", "video", "extrait"])
    if o.etudiants:
        d = d[d.etudiant.isin(o.etudiants.split(","))]
    taches = [(e, t.ClipID.tolist()[:o.max], o.sortie) for e, t in d.groupby("etudiant")
              if not os.path.exists(os.path.join(o.sortie, e + ".npz"))]
    taches.sort(key=lambda a: -len(a[1]))
    total, fait, t0 = sum(len(a[1]) for a in taches), 0, time.time()
    print(f"{len(taches)} etudiants, {total} extraits a traiter", flush=True)
    with ProcessPoolExecutor(o.processus, initializer=prepare, initargs=(o.zip,)) as ex:
        for f in as_completed([ex.submit(traite, a) for a in taches]):
            e, n, s = f.result()
            fait += n
            print(f"{e} : {n} extraits, {s / n:.2f} s par extrait ; {fait}/{total} en {time.time() - t0:.0f} s", flush=True)
