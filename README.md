The Student or the Moment? An Audit of Engagement Labels in DAiSEE and CMOSE

Analysis code for the article of the same name by Hind Laziri (corresponding author, laziri.h825@ucd.ac.ma) and Mohammed Essaid Riffi, Department of Computer Science, Faculty of Sciences, Chouaib Doukkali University, El Jadida, Morocco.

The article is being prepared for submission to the Journal of Educational Data Mining (JEDM). It has not been peer reviewed and has no DOI yet.

Language note. The code comments, the messages the scripts print, the names of output files and some column names are in French (for example tableaux/ = tables, etudiant = student, extrait = clip, note = label).

What the study asks

Video-based engagement detectors are usually scored with a single global number. That number does not tell whether a model detects the moments when a learner disengages, or only tells learners apart. We look at this question in two places: in the labels of two public datasets, before any model is trained, and in the predictions of video models.

Main findings

The numbers below are the ones reported in the article.

The student explains a limited share of the labels. In DAiSEE (8,571 clips, 109 students), the student explains 7.5% to 15.4% of the label variance. Once the variance between a student's videos is left out, the student's share of the engagement labels is almost the same in DAiSEE (12.5%) and CMOSE (12.2%).
The labels follow the moment in CMOSE, but barely in DAiSEE. The correlation between successive clips of the same student is 0.02 in DAiSEE and 0.46 in CMOSE. Between two different CMOSE annotators it is still 0.33.
Knowing the student alone gives an AUROC of about 0.73. A student's other labels, with no image at all, predict the target state in both datasets with an AUROC of about 0.73.
Video detects the moment, but weakly. On students never seen in training, the AUROC computed within each student is 0.63 for low engagement in DAiSEE and 0.69 for disengagement in CMOSE.
Sharing students between splits mostly inflates the global score. In CMOSE, putting the same students in training and test raises the global AUROC by 0.10, but the within-student AUROC by only 0.03.
Getting the data

No dataset is included in this repository. Each one must be obtained from its owners, under their own terms.

Dataset	Where to get it	Where to put it
DAiSEE (Gupta et al.)	Request it from its authors through the DAiSEE website (research use only).	Label files TrainLabels.csv, ValidationLabels.csv, TestLabels.csv and AllLabels.csv in donnees/daisee/. Keep DAiSEE.zip anywhere and pass its path to scripts 02, 05 and 08.
CMOSE (Wu et al., 2024)	Hugging Face repository cwuau/CMOSE, revision 5e95124 (CC BY-SA 4.0).	final_data_1.json and the ratings/ folder in donnees/cmose/.
Khan and Safa (2024) relabels of DAiSEE	Request them from the authors of Revisiting Annotations in Online Student Engagement (ICCDE 2024).	train_labels_daisee_dataset.csv and test_labels_daisee_dataset.csv in donnees/khan_safa/.
Face model enet_b0_8_va_mtl (EmotiEffLib, Savchenko et al., 2022)	ONNX file from https://github.com/sb-ai-lab/EmotiEffLib	modeles/enet_b0_8_va_mtl.onnx
Folder layout
scripts/     analysis scripts (run from this folder)
tableaux/    result tables (CSV) produced by the scripts, as used in the article
donnees/     datasets, to be added by you (empty in this repository)
modeles/     face model, to be added by you
figures/     created by 04_figures.py
Install

Python 3.10 or later.

pip install -r requirements.txt

Script 12_article.py also needs Pandoc. Its path is set for Windows on line 17 of that script, so change it on other systems.

Run order

Run the scripts from the scripts/ folder, in this order:

python 00_controles.py                      # reads the clip IDs, runs checks
python 01_experiences.py                    # A1 variance, A2 continuity, A3 baselines without images
python 02_ordre_videos.py path/to/DAiSEE.zip   # checks the order of clips within a video
python 03_khan_et_publies.py                # Khan-Safa agreement, published scores, Holm correction
python 05_mesures_video.py path/to/DAiSEE.zip  # simple video features (long)
python 06_video_moment.py                   # A4 video models
python 07_video_robustesse.py               # A4 robustness checks
python 08_mesures_modele.py path/to/DAiSEE.zip # face-model features (long)
python 09_comparaison_modeles.py            # simple features against the face model
python 10_cmose.py                          # CMOSE replication (--controle: synthetic data only)
python 11_cmose_comparaison.py              # DAiSEE and CMOSE side by side
python 04_figures.py                        # figures
python 12_article.py --complet [tmp_dir]    # optional: builds the French Word draft of the article

commun.py (data reading, clip IDs, common statistics) and analyses.py (analyses A1 to A3) are libraries used by the other scripts. textes_article.py holds the French text that 12_article.py uses.

Which script gives which result

Section, table and figure numbers refer to the English article.

Result in the article	Script	Table (in tableaux/)
Section 3.2, check of the clip order (96.5%)	02_ordre_videos.py	02_ordre_extraits_videos.csv
Table 1 (data)	00_controles.py	00_identifiants_par_etudiant.csv
Table 2 (variance shares)	01_experiences.py	A1_variance.csv
Section 4.2 and Figure 1 (continuity)	01_experiences.py, 03_khan_et_publies.py	A2_temps.csv, A2_correction_holm.csv
Section 4.2, Khan-Safa agreement (kappa)	03_khan_et_publies.py	03_accord_khan_daisee.csv
Table 3 (AUROC without images)	01_experiences.py	A3_bases_sans_video.csv
Section 4.3, accuracy baselines (49.4%, 60.5%)	01_experiences.py	A3_exactitude_4_niveaux.csv
Table 8 (published scores on DAiSEE)	03_khan_et_publies.py	A3_scores_publies.csv
Table 4 and Figure 2 (video models, DAiSEE)	05, 06, 07	A4_video.csv, A4_robustesse.csv, A4_temoins.csv
Table 5 (face model)	08, 09	A4_comparaison_modeles.csv
Table 6 (DAiSEE against CMOSE)	11_cmose_comparaison.py	CMOSE_comparaison.csv
Section 4.5 and Figure 3 (CMOSE continuity, shared signal, human reference)	10_cmose.py	CMOSE_continuite.csv, CMOSE_parts.csv, CMOSE_humain.csv
Table 7 and Figure 2 (CMOSE splits), official split	10_cmose.py, 11_cmose_comparaison.py	CMOSE_auroc.csv, CMOSE_officiel.csv, CMOSE_comparaison.csv

The three figures of the English article were drawn from these tables with a separate plotting script. 04_figures.py draws the figures of the French working draft.

What is not redistributed, and why
DAiSEE videos, images and label files are not included. Their terms allow research use only and forbid sharing the images.
The Khan and Safa label files are not included. Their repository states no licence.
CMOSE files are not included. Download them from their source (CC BY-SA 4.0).
The face model is not included. Download it from EmotiEffLib.
The tables in tableaux/ hold only summary results: estimates, intervals, p-values and per-student counts with the anonymous numeric IDs of DAiSEE. They hold no image, no video and no per-clip label.
Known limits of this repository
The scripts were rebuilt. They were reconstructed from the record of the working session in which they were written (25 December 2026). Every recorded edit was applied in order, and none failed. The rebuilt files were checked for valid Python syntax, but they have not been run again since they were rebuilt.
The tables are the originals. The CSV files in tableaux/ come from the original runs. Every number in the article was checked against them. The label-only results (Tables 1 to 3, the continuity in DAiSEE, the accuracy baselines) were also recomputed independently from the DAiSEE label files and agree to within 0.003.
Video results need the long runs. These results (scripts 05 to 09) take several hours on a laptop. Their tables were not regenerated for this repository.
One table file is missing. 00_repartition_notes.csv (label distribution) was empty in the original output and is left out. The distribution it was meant to hold is given in Table 1 of the article.
Line endings. The files use LF line endings. Some originals may have used CRLF (Windows), which makes no difference to the code.
