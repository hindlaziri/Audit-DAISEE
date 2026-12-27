<h1 align="center">The Student or the Moment?</h1>
<p align="center"><strong>An Audit of Engagement Labels in DAiSEE and CMOSE</strong></p>

<p align="center">
  Hind Laziri* · Mohammed Essaid Riffi<br>
  Department of Computer Science, Faculty of Sciences<br>
  Chouaib Doukkali University, El Jadida, Morocco<br>
  <sub>* Corresponding author: <a href="mailto:laziri.h825@ucd.ac.ma">laziri.h825@ucd.ac.ma</a></sub>
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB">
  <img alt="Status: manuscript in preparation" src="https://img.shields.io/badge/status-manuscript%20in%20preparation-lightgrey">
  <img alt="Data: not included" src="https://img.shields.io/badge/data-not%20included-orange">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#key-results">Key results</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#reproducing-the-article">Reproducing the article</a> ·
  <a href="#reproducibility-notes">Reproducibility notes</a> ·
  <a href="#citation">Citation</a>
</p>

---

## Overview

Video-based engagement detectors are usually evaluated with one global score. That score does not tell whether a model detects the **moments** when a learner disengages, or only tells **learners** apart.

This repository holds the analysis code and the result tables of a study that separates the two, in three steps:

1. **Label audit.** How much of the label variance comes from the student, and do neighbouring clips have similar labels?
2. **Baselines without images.** How well can the label be predicted from the student's other labels alone?
3. **Within-student evaluation.** Does a video model rank the clips of one student correctly, on students it has never seen?

The analysis is run on [DAiSEE](https://arxiv.org/abs/1609.01885) (8,571 clips, 109 students) and replicated on CMOSE (12,197 clips, 103 session-person pairs).

## Key results

| Engagement labels | DAiSEE | CMOSE |
|:--|:-:|:-:|
| Label variance explained by the student | 12.5% | 12.2% |
| AUROC without images, student known | 0.729 | 0.728 |
| Correlation with the student's next clip | **0.021** | **0.458** |
| Within-student AUROC of the video model, unseen students | 0.629 | 0.688 |
| Global AUROC of the video model, unseen students | 0.667 | 0.653 |
| Global AUROC of the video model, students shared between splits | 0.742 | 0.770 |

<sub>AUROC targets: low engagement in DAiSEE, disengagement in CMOSE. The 95% intervals are in the article and in <code>tableaux/</code>.</sub>

**The student's share does not reveal label quality.** It is almost the same in both datasets, but labels follow the moment clearly in CMOSE and barely in DAiSEE.

<p align="center"><img src="assets/label-continuity.png" width="680" alt="Within-student correlation of engagement labels by distance between clips. CMOSE starts at 0.46 and falls to about zero after 150 seconds. DAiSEE stays close to zero."></p>
<p align="center"><sub>Within-student correlation of engagement labels, by distance between clips. Bars: 95% bootstrap intervals over students.</sub></p>

**A global score partly rewards recognising the student.** In a paired comparison on CMOSE, sharing students between training and test raises the global AUROC by 0.100, but the within-student AUROC by only 0.030.

<p align="center"><img src="assets/auroc-within-vs-global.png" width="720" alt="Within-student AUROC and global AUROC of the video models for six targets, with real and shuffled labels."></p>
<p align="center"><sub>Within-student and global AUROC of the video models. Open symbols: labels shuffled within each student (and video, for DAiSEE).</sub></p>

## Repository structure

```text
.
├── assets/             Figures shown in this README
├── scripts/            Analysis scripts, numbered 00 to 12
│   ├── commun.py       Data loading, clip identifiers, shared statistics
│   └── analyses.py     Label analyses (variance, continuity, baselines)
├── tableaux/           Result tables (CSV) used in the article
├── figures/            Working figures, in French
├── modeles/            Pretrained face model (EmotiEffLib)
├── donnees/            Datasets, to be created by the user
│   ├── daisee/
│   ├── cmose/
│   └── khan_safa/
├── CITATION.cff
└── requirements.txt
```

> [!NOTE]
> Code comments, console messages and column names are in French. The most common terms are `tableaux` (tables), `donnees` (data), `etudiant` (student), `extrait` (clip), `note` (label) and `melange` (shuffled).

## Getting started

### 1. Install

Python 3.10 or later is required.

```bash
git clone https://github.com/hindlaziri/Audit-DAISEE.git
cd Audit-DAISEE
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get the data

No dataset is included. Each one must be obtained from its owners, under their terms. Create the `donnees/` folders shown above and place the files in them.

| Resource | Source | Location in this repository |
|:--|:--|:--|
| **DAiSEE** | On request from its authors, research use only | The four label files (`TrainLabels.csv`, `ValidationLabels.csv`, `TestLabels.csv`, `AllLabels.csv`) in `donnees/daisee/`. `DAiSEE.zip` can stay anywhere. |
| **CMOSE** | Hugging Face, `cwuau/CMOSE`, revision `5e95124` (CC BY-SA 4.0) | `final_data_1.json` and `ratings/` in `donnees/cmose/` |
| **Khan and Safa relabels** | [Khan and Safa, 2024](https://doi.org/10.1145/3641181.3641186) | `train_labels_daisee_dataset.csv` and `test_labels_daisee_dataset.csv` in `donnees/khan_safa/` |
| **Face model** | [EmotiEffLib](https://github.com/sb-ai-lab/EmotiEffLib), third-party file | Already in `modeles/enet_b0_8_va_mtl.onnx` |

## Reproducing the article

Run the scripts from `scripts/`, in this order. New results overwrite the files in `tableaux/`, so keep a copy of the originals to compare.

```bash
cd scripts

# Labels
python 00_controles.py
python 01_experiences.py
python 02_ordre_videos.py /path/to/DAiSEE.zip
python 03_khan_et_publies.py

# Video models on DAiSEE (several hours)
python 05_mesures_video.py /path/to/DAiSEE.zip
python 06_video_moment.py
python 07_video_robustesse.py
python 08_mesures_modele.py /path/to/DAiSEE.zip
python 09_comparaison_modeles.py

# Replication on CMOSE
python 10_cmose.py
python 11_cmose_comparaison.py

# Working figures
python 04_figures.py
```

### Where each result comes from

| Article | Content | Script | Output in `tableaux/` |
|:--|:--|:--|:--|
| Section 3.2 | Order of the clips | `02_ordre_videos.py` | `02_ordre_extraits_videos.csv` |
| Table 1 | Data | `00_controles.py` | `00_identifiants_par_etudiant.csv` |
| Table 2 | Variance shares | `01_experiences.py` | `A1_variance.csv` |
| Section 4.2, Figure 1 | Label continuity, DAiSEE | `01_experiences.py`, `03_khan_et_publies.py` | `A2_temps.csv`, `A2_correction_holm.csv` |
| Section 4.2 | Agreement with the relabels | `03_khan_et_publies.py` | `03_accord_khan_daisee.csv` |
| Table 3 | AUROC without images | `01_experiences.py` | `A3_bases_sans_video.csv` |
| Section 4.3 | Accuracy baselines | `01_experiences.py` | `A3_exactitude_4_niveaux.csv` |
| Table 4, Figure 2 | Video models, DAiSEE | `05` to `07` | `A4_video.csv`, `A4_robustesse.csv`, `A4_temoins.csv` |
| Table 5 | Face model | `08`, `09` | `A4_comparaison_modeles.csv` |
| Table 6 | DAiSEE against CMOSE | `11_cmose_comparaison.py` | `CMOSE_comparaison.csv` |
| Section 4.5, Figure 3 | Continuity, shared signal and human reference, CMOSE | `10_cmose.py` | `CMOSE_continuite.csv`, `CMOSE_parts.csv`, `CMOSE_humain.csv` |
| Table 7, Figure 2 | Splits, CMOSE | `10_cmose.py`, `11_cmose_comparaison.py` | `CMOSE_auroc.csv`, `CMOSE_officiel.csv`, `CMOSE_comparaison.csv` |
| Table 8 | Published scores on DAiSEE | `03_khan_et_publies.py` | `A3_scores_publies.csv` |

`04_figures.py` draws the figures of the French working draft. The figures of the article were drawn from the same tables with a separate script. `12_article.py` and `textes_article.py` build that French draft; they need [Pandoc](https://pandoc.org) and are not required to reproduce the results.

## Reproducibility notes

- **Result tables.** The files in `tableaux/` come from the original runs, and the numbers in the article were checked against them. The main label-only results on DAiSEE were also recomputed independently and agree to within 0.003.
- **Scripts.** These are the scripts of the original runs (December 2026).
- **Statistics.** Intervals are bootstrap intervals over students. P-values come from permutations within each student, with Holm's correction for the main families of tests. See Section 3 of the article.

## Data and ethics

DAiSEE and CMOSE show identifiable people. This repository contains no video, image or clip-level label from any dataset. `tableaux/` holds summary statistics and per-student clip counts, under the numeric identifiers of DAiSEE. The Khan and Safa files are not redistributed because their repository states no licence.

## Citation

If you use this code, please cite:

```bibtex
@unpublished{laziri2026student,
  author = {Laziri, Hind and Riffi, Mohammed Essaid},
  title  = {The Student or the Moment? {An} Audit of Engagement Labels in {DAiSEE} and {CMOSE}},
  year   = {2026},
  note   = {Manuscript in preparation. Code: https://github.com/hindlaziri/Audit-DAISEE}
}
```

Please also cite the datasets you use:

- **DAiSEE:** Gupta et al., *DAiSEE: Towards User Engagement Recognition in the Wild*, [arXiv:1609.01885](https://arxiv.org/abs/1609.01885).
- **CMOSE:** Wu et al., *CMOSE: Comprehensive Multi-Modality Online Student Engagement Dataset with High-Quality Labels*, CVPR Workshops, 2024.
- **Relabels:** Khan and Safa, *Revisiting Annotations in Online Student Engagement*, ICCDE, 2024, [doi:10.1145/3641181.3641186](https://doi.org/10.1145/3641181.3641186).

## License

The license will be added by the authors in a `LICENSE` file. The datasets and the face model keep their own licenses.

## Contact

Questions about the study or the code: **Hind Laziri**, [laziri.h825@ucd.ac.ma](mailto:laziri.h825@ucd.ac.ma).
