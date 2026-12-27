"""A4 bis, etape 1 : mesures d'un modele de visage deja entraine (enet_b0_8_va_mtl, EmotiEffLib, Apache 2.0).

Une image par seconde ; visage detecte comme dans 05 ; moyenne et ecart-type, par extrait, de la
representation interne (1 280 valeurs) et des sorties (8 emotions, valence, activation).
Aucune image n'est ecrite sur le disque ni envoyee ailleurs. Reprise possible, un fichier par etudiant.
Usage : python 08_mesures_modele.py chemin/DAiSEE.zip [--etudiants a,b] [--max N] [--sortie dossier]
"""
import argparse, importlib, io, os, time, zipfile, zlib
import cv2
from commun import *
v5 = importlib.import_module("05_mesures_video")

MODELE = RACINE / "modeles" / "enet_b0_8_va_mtl.onnx"
COUCHE = "onnx_node!Flatten_531"
SORTIES = ["colere", "mepris", "degout", "peur", "joie", "neutre", "tristesse", "surprise", "valence", "activation"]
MU, SD = np.array([.485, .456, .406], "f4"), np.array([.229, .224, .225], "f4")


def prepare(zip_):
    global NET, W, BIAIS
    v5.prepare(zip_)
    NET = cv2.dnn.readNetFromONNX(str(MODELE))
    g = NET.getLayer(NET.getLayerId("onnx_node!Gemm_532")).blobs
    W, BIAIS = g[0], g[1].ravel()
    if W.shape[0] != 10:
        W = W.T


def mesure(nom):
    vide = [np.full(1280, np.nan)] * 2 + [np.full(10, np.nan)] * 2 + [np.nan]
    try:
        octets = v5.Z.read(v5.CHEMINS[nom])
    except (KeyError, zipfile.BadZipFile, zlib.error) as err:
        print("ILLISIBLE", nom, err, flush=True)
        return vide
    cap = cv2.VideoCapture(io.BytesIO(octets), cv2.CAP_FFMPEG, [])
    fps = cap.get(cv2.CAP_PROP_FPS)
    pas = max(1, round(fps if 1 < fps < 121 else 30.0))
    n, vus, F = 0, 0, []
    while cap.grab():
        if n % pas == pas // 2:
            ok, x = cap.retrieve()
            if ok:
                vus += 1
                h, l = x.shape[:2]
                g = cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (320, 240), interpolation=cv2.INTER_AREA)
                r = v5.C_VIS.detectMultiScale(g, 1.15, 4, minSize=(40, 40))
                if len(r):
                    a, b, w, t = max(r, key=lambda q: q[2] * q[3])
                    v = x[b * h // 240:(b + t) * h // 240, a * l // 320:(a + w) * l // 320]
                    v = cv2.cvtColor(cv2.resize(v, (224, 224)), cv2.COLOR_BGR2RGB).astype("f4") / 255
                    NET.setInput(((v - MU) / SD).transpose(2, 0, 1)[None])
                    F.append(NET.forward(COUCHE).ravel().copy())
        n += 1
    if not F:
        return vide[:4] + [0.0 if vus else np.nan]
    F = np.array(F)
    O = F @ W.T + BIAIS
    return [F.mean(0), F.std(0), O.mean(0), O.std(0), len(F) / vus]


def controle():
    """La sortie recalculee depuis la couche interne doit etre celle du modele."""
    x = np.random.default_rng(0).normal(size=(1, 3, 224, 224)).astype("f4")
    NET.setInput(x); f = NET.forward(COUCHE).ravel().copy()
    NET.setInput(x); o = NET.forward().ravel().copy()
    return float(np.abs(f @ W.T + BIAIS - o).max())


def traite(a):
    e, noms, sortie = a
    t0 = time.time()
    r = [mesure(n) for n in noms]
    tmp = os.path.join(sortie, e + ".tmp.npz")
    np.savez_compressed(tmp, ClipID=np.array(noms), rep_moy=np.array([x[0] for x in r], np.float16),
                        rep_et=np.array([x[1] for x in r], np.float16), sorties_moy=np.array([x[2] for x in r], np.float32),
                        sorties_et=np.array([x[3] for x in r], np.float32), visage_part=np.array([x[4] for x in r]),
                        noms=np.array(SORTIES))
    os.replace(tmp, os.path.join(sortie, e + ".npz"))
    return e, len(noms), time.time() - t0


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed
    p = argparse.ArgumentParser()
    p.add_argument("zip"); p.add_argument("--etudiants"); p.add_argument("--max", type=int)
    p.add_argument("--sortie", default=str(RACINE / "donnees" / "mesures_modele"))
    p.add_argument("--processus", type=int, default=4)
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
        ec = ex.submit(controle).result()
        print("ecart de recalcul des sorties : %.1e" % ec, flush=True)
        assert ec < 1e-3
        for f in as_completed([ex.submit(traite, a) for a in taches]):
            e, n, s = f.result()
            fait += n
            print(f"{e} : {n} extraits, {s / n:.2f} s par extrait ; {fait}/{total} en {time.time() - t0:.0f} s", flush=True)
