# Textes ajoutes par "12_article.py --complet". Execute dans l'espace de noms de 12 : f, pc, avec, ci et les tableaux y existent.
_v = lambda n: f(A4.loc[(n, "separes", "intra_etudiant")].auroc, 2)
_commun = 1 - CP.loc["part_desaccord_annotateurs"].estimation
_sep, _com = CA.loc[("etudiants_separes", "total")].auroc, CA.loc[("etudiants_communs", "total")].auroc
_gt, _gi = CX.loc[("CMOSE", "gain_communs_moins_separes_total")], CX.loc[("CMOSE", "gain_communs_moins_separes_intra")]

RESUME_TXT = f"""# Résumé

Les systèmes de détection de l'engagement sont évalués par un score global, qui ne dit pas s'ils repèrent les moments de décrochage ou s'ils distinguent seulement les étudiants entre eux. Nous examinons cette question dans les notes de deux jeux publics, DAiSEE (8 571 extraits, 109 étudiants) et CMOSE (12 197 extraits, 103 couples séance-personne), puis dans les prédictions de modèles vidéo. L'étudiant explique une part semblable des notes d'engagement dans les deux jeux ({pc(CX.loc[('DAiSEE','part_etudiant_note_finale_corrigee')].estimation)} % et {pc(CX.loc[('CMOSE','part_etudiant_note_finale_corrigee')].estimation)} %). Pourtant, la corrélation entre extraits successifs d'un même étudiant est de {f(A2.loc[('DAiSEE','Engagement','correlation_intra_groupe',10)].observe, 2)} dans DAiSEE et de {f(CC.loc[('etiquette_finale',1)].correlation_intra_etudiant, 2)} dans CMOSE. Chez des étudiants jamais vus, un modèle vidéo repère le moment mieux que le hasard dans les deux jeux, mais modestement : l'AUROC calculée chez un même étudiant est de {_v('Engagement')} pour l'engagement dans DAiSEE et de {f(CA.loc[('etudiants_separes','intra_etudiant')].auroc, 2)} dans CMOSE. Dans CMOSE, placer les mêmes étudiants dans l'entraînement et le test augmente l'AUROC globale de {f(_gt.estimation, 2)}, mais l'AUROC chez un même étudiant de seulement {f(_gi.estimation, 2)}. Nous recommandons de séparer les étudiants, de publier aussi une mesure par étudiant et de vérifier que les notes suivent le moment.

**Mots-clés :** engagement des étudiants, apprentissage en ligne, qualité des annotations, évaluation, AUROC, DAiSEE, CMOSE.

"""

INTRO = """# 1. Introduction

Dans un cours en ligne, un enseignant voit mal quand un étudiant décroche. De nombreux travaux cherchent donc à estimer l'engagement à partir de la webcam. L'usage le plus souvent envisagé est lié au moment : signaler une baisse d'attention, adapter le contenu ou proposer une pause.

Or les modèles sont généralement évalués par un score global, calculé sur les extraits de tous les étudiants réunis. Un tel score peut être bon pour deux raisons très différentes. Le modèle peut repérer les moments où un étudiant décroche. Il peut aussi reconnaître que certains étudiants sont plus souvent notés « peu engagés » que d'autres, à cause de leur attitude habituelle, de leur visage, de leur caméra ou de leur éclairage. Dans le second cas, il ne peut pas dire *quand* intervenir.

La même question se pose pour les notes qui servent de référence. Si elles varient surtout d'un étudiant à l'autre, ou si elles contiennent beaucoup de bruit, un modèle entraîné sur elles aura du mal à apprendre le moment. Nous posons donc deux questions :

1. Les notes d'engagement mesurent-elles le moment, ou surtout l'étudiant ?
2. Que mesure le score d'un modèle entraîné sur ces notes ?

Nous y répondons sur DAiSEE (Gupta et al., 2016), l'un des jeux publics de référence, sur une nouvelle annotation de ses vidéos (Khan et Safa, 2024) et sur CMOSE (Wu et al., 2024). Nos contributions sont les suivantes :

- **Un audit des notes sans image.** Nous mesurons la part de l'étudiant, la continuité dans le temps et ce qu'on peut prédire en connaissant seulement l'étudiant.
- **Une évaluation chez un même étudiant.** Nous appliquons à l'engagement une mesure qui ne compare que des extraits d'une même personne, avec une référence obtenue en mélangeant les notes.
- **Une comparaison entre deux jeux.** La part de l'étudiant y est presque la même, mais le signal du moment y est très différent. La première ne suffit donc pas à juger la qualité des notes.
- **Une mesure de l'effet du découpage.** Mélanger les étudiants entre entraînement et test augmente surtout le score global, et peu le repérage du moment.

# 2. Travaux existants

## 2.1. Jeux de données et qualité des notes

L'engagement est une notion à plusieurs dimensions : comportementale, émotionnelle et cognitive (Fredricks et al., 2004). Sa reconnaissance automatique à partir du visage a été étudiée notamment par Whitehill et al. (2014). Plusieurs jeux de vidéos ont ensuite été publiés, dont DAiSEE, annoté par production participative (*crowdsourcing*), EngageNet (Singh et al., 2023) et CMOSE.

La qualité de ces notes est discutée. Une revue de 30 jeux de données relève des définitions et des protocoles d'annotation très divers, souvent éloignés de ceux de la psychologie de l'éducation (Khan et al., 2022). Khan et Safa (2024) ont annoté de nouveau DAiSEE avec un autre protocole et obtenu des notes différentes. Wu et al. (2024) ont créé CMOSE en réponse, entre autres, à la mauvaise qualité des notes existantes. Vedernikov (2026a) propose de retirer après coup l'influence d'étudiants jugés problématiques dans DAiSEE et EngageNet. Kantarci et al. (2026) signalent de fortes différences entre personnes dans un autre jeu, CASED, où toutes les méthodes comparées restent proches du hasard.

Ces travaux portent sur la définition des notes, leur accord ou leur nettoyage. Dans ceux que nous avons consultés, nous n'avons trouvé ni la part de l'étudiant dans les notes de DAiSEE, ni une mesure de leur continuité dans le temps.

## 2.2. Reconnaître la personne ou son état

Le risque de confondre une personne et son état est bien connu en santé numérique. Saeb et al. (2017) montrent que répartir au hasard les enregistrements d'une même personne entre entraînement et test conduit souvent à surestimer fortement les performances. Chaibub Neto et al. (2019) étudient ce problème, appelé confusion par l'identité, avec des tests de permutation. Plus largement, Kapoor et Narayanan (2023) décrivent les fuites de données comme une cause importante de résultats non reproductibles.

Séparer les personnes ne règle pas tout. Un modèle peut encore classer correctement des personnes nouvelles sans suivre leurs changements. Dans une simulation de Langener et Jacobson (2026), une AUC de 0,82 au niveau du groupe correspond à une AUC moyenne de 0,54 chez une même personne. Ganesan et al. (2026) recommandent de même, pour des textes suivis dans le temps, de séparer les différences entre personnes et les changements de chacune.

**L'évaluation chez une même personne n'est donc pas une idée nouvelle.** Notre apport est de l'appliquer à la détection de l'engagement et de la relier à un audit des notes elles-mêmes.

## 2.3. Bases simples et plafond humain

Le travail le plus proche du nôtre est celui de Bodonhelyi et al. (2026). Ces auteurs montrent que le score F1 utilisé pour détecter la distraction mentale dépasse à peine celui d'un classifieur qui répond toujours la même chose. Deux personnes jugeant les mêmes extraits restent elles aussi proches du hasard (AUROC de 0,540 et 0,504). Sur DAiSEE, avec des étudiants séparés, ils obtiennent une AUROC globale de 0,701 à 0,794 selon les mesures utilisées. Leur question est complémentaire : ils comparent les modèles à une base simple commune à tous, alors que nous séparons ce qui vient de l'étudiant et ce qui vient du moment. Nous n'avons trouvé dans leur article ni mesure chez un même participant, ni analyse de la continuité des notes.

"""

DISCUSSION = f"""# 5. Discussion

## 5.1. La part de l'étudiant ne suffit pas à juger des notes

On pourrait penser que des notes sont mauvaises quand elles dépendent beaucoup de l'étudiant. Nos résultats invitent à plus de prudence. Dans DAiSEE et CMOSE, l'étudiant explique environ 12 % de la variance des notes d'engagement, et connaître ses autres notes donne la même AUROC, 0,73. Ce qui distingue les deux jeux est le reste de la variance. Dans CMOSE, une grande partie est partagée entre annotateurs et se prolonge d'un extrait au suivant. Dans DAiSEE, presque rien ne se prolonge.

Cette faible continuité peut avoir plusieurs causes : du bruit de notation, des extraits jugés hors de leur contexte ou des changements réels et très rapides. Nos données ne permettent pas de trancher. Les notes de DAiSEE ne sont pas pour autant du bruit pur, puisqu'un modèle vidéo y repère le moment chez des étudiants jamais vus.

Une forte continuité n'est pas non plus une preuve de qualité. Un annotateur qui regarde les extraits à la suite peut reconduire son jugement précédent. C'est pourquoi la comparaison entre annotateurs différents est utile. Elle écarte les habitudes propres à chacun, mais pas une influence commune du contexte.

## 5.2. Un bon score global ne dit pas quand un étudiant décroche

Un score global mêle deux capacités. Dans DAiSEE, avec des étudiants communs, l'AUROC globale de l'engagement atteint {f(A4.loc[('Engagement','communs','total')].auroc, 2)}, mais reste à {f(A4.loc[('Engagement','communs','total')].permutation_moyenne, 2)} quand les notes sont mélangées au sein de chaque étudiant et de chaque vidéo. Dans CMOSE, elle passe de {f(_sep, 2)} à {f(_com, 2)} quand on mélange les étudiants, alors que le repérage du moment progresse peu.

Séparer les étudiants est donc nécessaire, mais insuffisant. Même dans ce cas, un modèle peut tirer parti de traits stables pour classer des étudiants nouveaux. Le modèle de visage illustre ce point sur DAiSEE : pour l'engagement, son score global est plus élevé que celui des mesures simples, sans gain démontré chez un même étudiant.

La conséquence est pratique. Un outil qui doit alerter un enseignant au bon moment a besoin d'une bonne mesure chez un même étudiant. Sinon, il risque de désigner toujours les mêmes personnes, à cause de leur attitude ou de leur matériel, plutôt que de signaler un changement.

## 5.3. Recommandations

1. **Séparer les étudiants** entre entraînement et test, et le dire explicitement. Quand un jeu est publié avec un découpage, fournir une version par étudiant.
2. **Publier aussi l'AUROC chez un même étudiant,** avec la valeur obtenue en mélangeant les notes au sein de chaque étudiant.
3. **Comparer le modèle à une base sans image,** comme la note habituelle de l'étudiant, en précisant l'information qu'elle utilise.
4. **Vérifier que les notes suivent le moment :** continuité entre extraits voisins, si possible entre annotateurs différents.
5. **Publier les notes individuelles, les horaires et des identifiants de participants anonymes.** CMOSE montre leur intérêt : sans eux, le moment et le bruit ne peuvent pas être séparés.

## 5.4. Limites

- **La comparaison entre DAiSEE et CMOSE n'établit pas de cause.** Les deux jeux diffèrent par la situation, la durée des extraits et la façon d'annoter. Les annotateurs de CMOSE ont pu voir les extraits dans l'ordre, ce qui pourrait créer une partie de la continuité.
- **« Étudiant » recouvre aussi le contexte.** La caméra, la lumière ou le lieu changent avec la personne. Dans CMOSE, quelqu'un qui participe à deux séances compterait deux fois.
- **Nos modèles sont simples.** Notre meilleure AUROC globale pour l'engagement dans DAiSEE, avec des étudiants séparés et un seul jeu de mesures, est de {f(CO.loc[('Engagement','separes','modele','total')].auroc, 2)}, sous les valeurs de Bodonhelyi et al. (2026), obtenues avec un autre protocole. Un modèle plus puissant pourrait mieux repérer le moment, l'étudiant, ou les deux.
- **L'accord entre annotateurs de CMOSE reste à éclaircir.** Nos composantes donnent, pour une note individuelle, une part partagée de {f(_commun, 2)}, alors que l'article indique un coefficient intraclasse de 0,84. Le calcul de ce dernier n'y est pas assez détaillé pour expliquer l'écart.
- **Deux jeux seulement ont été étudiés.** Les notes ordinales sont traitées comme des nombres, et certains états sont rares dans DAiSEE. D'autres jeux, comme EngageNet, permettraient de vérifier la portée de ces résultats.

# 6. Conclusion

Les notes d'engagement mesurent à la fois l'étudiant et le moment, dans des proportions qui dépendent du jeu de données. Dans CMOSE, elles suivent nettement le moment ; dans DAiSEE, ce signal existe, mais il est faible. La part de l'étudiant, presque identique dans les deux jeux, ne révèle pas cette différence. Du côté des modèles, le score global récompense aussi la distinction entre étudiants. Évaluer chaque modèle chez un même étudiant est simple, ne demande aucune donnée nouvelle et répond à la question que pose l'usage : l'étudiant est-il en train de décrocher *maintenant* ?

"""

_tab8 = "| Méthode | Exactitude (%) | Référence |\n|---|---|---|\n"
for _, _r in ACC.sort_values("exactitude_pct", kind="stable").iterrows():
    _ref = re.sub(r" (\d{4})$", r", \1", _r.reference).replace("Vedernikov, 2026", "Vedernikov, 2026b")
    _marque = {"deux": " †", "resu": " *"}.get(_r.lecture[:4], "").replace("*", "\\*")
    _tab8 += ligne(re.sub(r" \([^()]*\d{4}\)$", "", _r.methode), [f(_r.exactitude_pct, 2 if round(_r.exactitude_pct * 10, 6) % 1 else 1) + _marque, _ref])
ANNEXE = f"""# Annexe. Scores publiés sur DAiSEE

Tableau 8. Exactitude publiée pour l'engagement dans DAiSEE.

{_tab8}

Sans marque : valeur lue dans l'article d'origine. \\* Valeur lue dans le résumé de l'article d'origine. † Valeur reprise de deux articles qui la citent.

Ces scores ne forment pas un classement : les protocoles ne sont pas toujours décrits et diffèrent parfois. Ainsi, Huang et al. (2019) mentionnent une validation croisée à cinq plis. À titre de repère, répondre toujours la note la plus fréquente donne {f(maj, 1)} % sur le test officiel.

"""

REFS_PLUS = """Abedi, A., et Khan, S. S. (2021). *Improving state-of-the-art in Detecting Student Engagement with Resnet and TCN Hybrid Network*. Conference on Robots and Vision (CRV), p. 151-157. doi:10.1109/CRV52889.2021.00028.

Abedi, A., et Khan, S. S. (2023). *Affect-driven ordinal engagement measurement from video*. Multimedia Tools and Applications, 83(8), 24899-24918. doi:10.1007/s11042-023-16345-2.

Hu, Y., Jiang, Z., et Zhu, K. (2022). *An Optimized CNN Model for Engagement Recognition in an E-Learning Environment*. Applied Sciences, 12(16), 8007. doi:10.3390/app12168007.

Huang, T., Mei, Y., Zhang, H., Liu, S., et Yang, H. (2019). *Fine-grained Engagement Recognition in Online Learning Environment*. IEEE ICEIEC, p. 338-341. doi:10.1109/ICEIEC.2019.8784559.

Li, X., Zhu, W., Li, Q., Hou, C., et Zhang, Y. (2024). *Re-Distributing Facial Features for Engagement Prediction with ModernTCN*. Computers, Materials & Continua, 81(1), 369-391. doi:10.32604/cmc.2024.054982.

Liao, J., Liang, Y., et Pan, J. (2021). *Deep facial spatiotemporal network for engagement prediction in online learning*. Applied Intelligence, 51(10), 6609-6621. doi:10.1007/s10489-020-02139-8.

Ma, X., Xu, M., Dong, Y., et Sun, Z. (2021). *Automatic Student Engagement in Online Learning Environment Based on Neural Turing Machine*. International Journal of Information and Education Technology, 11(3), 107-111. doi:10.18178/ijiet.2021.11.3.1497.

Mehta, N. K., Prasad, S. S., Saurav, S., Saini, R., et Singh, S. (2022). *Three-dimensional DenseNet self-attention neural network for automatic detection of student's engagement*. Applied Intelligence, 52(12), 13803-13823. doi:10.1007/s10489-022-03200-4.

Safa, S., Abedi, A., et Khan, S. S. (2025). *Supervised Contrastive Learning for Ordinal Engagement Measurement*. arXiv:2505.20676.

Sathisha, G., Subbaraya, C. K., et Ravikumar, G. K. (2024). *Facial Expression Recognition in Video Using 3D-CNN Deep Features Discrimination*. INOCON, p. 1-6. doi:10.1109/INOCON60754.2024.10512101.

Selim, T., Elkabani, I., et Abdou, M. A. (2022). *Students Engagement Level Detection in Online e-Learning Using Hybrid EfficientNetB7 Together With TCN, LSTM, and Bi-LSTM*. IEEE Access, 10, 99573-99583. doi:10.1109/ACCESS.2022.3206779.

Su, R., He, L., et Luo, M. (2024). *Leveraging part-and-sensitive attention network and transformer for learner engagement detection*. Alexandria Engineering Journal, 107, 198-204. doi:10.1016/j.aej.2024.06.074.

Vedernikov, A. (2026b). *PriorNet: Prior-Guided Engagement Estimation from Face Video*. arXiv:2605.03615.

Vedernikov, A., Sun, Z., Kykyri, V.-L., Pohjola, M., Nokia, M., et Li, X. (2024). *Analyzing Participants' Engagement during Online Meetings Using Unsupervised Remote Photoplethysmography with Behavioral Features*. CVPR Workshops, p. 389-399. doi:10.1109/CVPRW63382.2024.00044.

Zhang, H., Xiao, X., Huang, T., Liu, S., Xia, Y., et Li, J. (2019). *An Novel End-to-end Network for Automatic Student Engagement Recognition*. IEEE ICEIEC, p. 342-345. doi:10.1109/ICEIEC.2019.8784507.

Zhang, W.-L., Jia, R.-S., Wang, H., Che, C.-Y., et Sun, H.-M. (2024). *A Self-Supervised Learning Network for Student Engagement Recognition From Facial Expressions*. IEEE Transactions on Circuits and Systems for Video Technology, 34(12), 12399-12410. doi:10.1109/TCSVT.2024.3436029.

Bodonhelyi, A., Bahadır, M. A., Wang, M., et Kasneci, E. (2026). *What Are We Measuring? Trivial Baselines and the Observability Ceiling in Video-Based Mind Wandering Detection*. arXiv:2612.24386.

Bradski, G. (2000). *The OpenCV Library*. Dr. Dobb's Journal of Software Tools.

Chaibub Neto, E., Pratap, A., Perumal, T. M., Tummalacherla, M., Snyder, P., Bot, B. M., Trister, A. D., Friend, S. H., Mangravite, L., et Omberg, L. (2019). *Detecting the impact of subject characteristics on machine learning-based diagnostic applications*. npj Digital Medicine, 2. doi:10.1038/s41746-019-0178-x.

EmotiEffLib. Bibliothèque logicielle, modèle `enet_b0_8_va_mtl`. https://github.com/sb-ai-lab/EmotiEffLib.

Fredricks, J. A., Blumenfeld, P. C., et Paris, A. H. (2004). *School Engagement: Potential of the Concept, State of the Evidence*. Review of Educational Research, 74(1), 59-109. doi:10.3102/00346543074001059.

Ganesan, A. V., Varadarajan, V., Kjell, O. N. E., Ringwald, W. R., Feltman, S., Luft, B. J., Kotov, R., Boyd, R. L., et Schwartz, H. A. (2026). *From Word Sequences to Behavioral Sequences: Adapting Modeling and Evaluation Paradigms for Longitudinal NLP*. arXiv:2601.07988.

Kantarci, A., Ramesh, V., et Roig, G. (2026). *Mind the Student: Behavioral and Contextual Cues for Automated Engagement Prediction in Online Learning*. arXiv:2608.24340.

Kapoor, S., et Narayanan, A. (2023). *Leakage and the reproducibility crisis in machine-learning-based science*. Patterns, 4(9), 100804. doi:10.1016/j.patter.2023.100804.

Khan, S. S., Abedi, A., et Colella, T. (2022). *Inconsistencies in the Definition and Annotation of Student Engagement in Virtual Learning Datasets: A Critical Review*. arXiv:2208.04548.

Langener, A. M., et Jacobson, N. C. (2026). *Just in Time or Just a Guess? Addressing Challenges in Validating Prediction Models Based on Longitudinal Data*. Advances in Methods and Practices in Psychological Science, 9(2). doi:10.1177/25152459261418960.

Saeb, S., Lonini, L., Jayaraman, A., Mohr, D. C., et Kording, K. P. (2017). *The need to approximate the use-case in clinical machine learning*. GigaScience, 6(5), gix019. doi:10.1093/gigascience/gix019.

Singh, M., Hoque, X., Zeng, D., Wang, Y., Ikeda, K., et Dhall, A. (2023). *Do I Have Your Attention: A Large Scale Engagement Prediction Dataset and Baselines*. arXiv:2302.00431.

Vedernikov, A. (2026a). *Not Every Subject Should Stay: Machine Unlearning for Noisy Engagement Recognition*. arXiv:2605.04713.

Whitehill, J., Serpell, Z., Lin, Y.-C., Foster, A., et Movellan, J. R. (2014). *The Faces of Engagement: Automatic Recognition of Student Engagement from Facial Expressions*. IEEE Transactions on Affective Computing, 5(1), 86-98. doi:10.1109/taffc.2014.2316163."""


def assemble(md):
    """Insere les nouvelles parties et renumerote : Methode 1 -> 3, Resultats 2 -> 4."""
    global RESUME_TXT
    un = lambda s, a, b: (s.replace(a, b) if s.count(a) == 1 else (_ for _ in ()).throw(ValueError(a)))
    md = un(md, "Méthode et résultats. Version de travail du 25 décembre 2026", "Version de travail du 25 décembre 2026")
    deb, fin = md.index("## 2.7. Portée des résultats"), md.index("# Disponibilité des données")
    md = md[:deb] + "@@DISC@@" + md[fin:]
    md = re.sub(r"(?m)^(#{1,2}) 2\.", r"\1 4.", md)
    md = re.sub(r"(?m)^(#{1,2}) 1\.", r"\1 3.", md)
    md = re.sub(r"\((1\.\d(?: et 1\.\d)?)\)", lambda m: "(" + m[1].replace("1.", "3.") + ")", md)
    md = un(md, "@@DISC@@", DISCUSSION)
    md = un(md, "# 3. Méthode\n", RESUME_TXT + INTRO + "# 3. Méthode\n")
    md = un(md, "Elles sont calculées avec OpenCV sur", "Elles sont calculées avec OpenCV (Bradski, 2000) sur")
    md = un(md, "publient jusqu'à 78,1 % avec la vidéo", "publient jusqu'à 78,1 % avec les mesures vidéo")
    md = un(md, "scores publiés que nous avons relevés", "scores publiés que nous avons relevés (tableau 8, en annexe)")
    tete, refs = md.split("# Références\n")
    tete += ANNEXE
    L = [x.strip() for x in (refs + "\n\n" + REFS_PLUS).split("\n\n") if x.strip()]
    L.sort(key=lambda x: x.lower())
    return tete + "# Références\n\n" + "\n\n".join(L) + "\n"
