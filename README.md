<div align="center">

# Détection d'anomalies sur un réseau mobile

**Repérer automatiquement les pannes, saturations et dégradations d'antennes 4G à partir de leurs indicateurs horaires, et proposer une cause probable.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Isolation Forest](https://img.shields.io/badge/Isolation%20Forest-anomalies-A78BFA)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Secteur](https://img.shields.io/badge/Secteur-T%C3%A9l%C3%A9coms-0F766E)

</div>

> **EN:** Anomaly detection on the hourly KPIs of a simulated 4G network (50 cell sites, 90 days, 150 injected incidents:
> outages, congestion, sleeping cells, slow degradation). Fixed NOC thresholds, robust z-score and Isolation Forest are
> compared at incident level, with a 2-hour persistence filter and a rule-based root-cause hint. Final detector:
> **all 45 test incidents detected, 95 % alert precision, 3 false alerts in 30 days**.

---

## <img src="docs/icons/target.svg" width="24" align="top"/> Problème

Un opérateur mobile exploite des centaines d'antennes. Chacune remonte toutes les heures des **KPI**
(*Key Performance Indicators*, indicateurs de performance) : utilisateurs connectés, trafic, charge radio, latence,
taux de coupure d'appels, disponibilité. Dans le centre de supervision (**NOC**, *Network Operations Center*),
les techniciens ne peuvent pas surveiller ces milliers de courbes à la main.

Les règles classiques (« alerte si le taux de coupure dépasse 2 % ») ratent deux types de problèmes :
- la **cellule dormante** (*sleeping cell*) : l'antenne se déclare disponible mais ne sert plus personne ;
- la **dégradation lente** : les coupures augmentent un peu chaque jour, sans jamais franchir le seuil.

**Objectif :** détecter tous les incidents rapidement, avec très peu de fausses alertes, et indiquer au technicien une cause probable.

## <img src="docs/icons/chart-column.svg" width="24" align="top"/> Résultats clés (30 jours de test, 45 incidents jamais vus)

| Indicateur | Détecteur retenu (z-score robuste + persistance 2 h) |
|---|---|
| **Incidents détectés** (rappel) | **45 / 45** |
| **Précision des alertes** : part des alertes qui sont de vrais incidents | **95 %** (53 sur 56) |
| Fausses alertes | **3 en 30 jours** pour 50 antennes (0,1 par jour) |
| Délai de détection médian | **1 h** (panne, saturation, cellule dormante) · **26 h** (dégradation lente) |
| Cause probable correcte | **52 alertes sur 53** |

Les règles fixes d'un NOC ne détectent que **62 %** des incidents et **aucune cellule dormante**.

> Ces scores sont obtenus sur des données **simulées**, où les anomalies sont nettes. Sur un vrai réseau, ils seraient
> plus bas : voir la section [Limites](#-limites-et-pistes-damélioration).

## <img src="docs/icons/workflow.svg" width="24" align="top"/> Pipeline

<img src="reports/figures/architecture.png" alt="Pipeline du projet" width="100%"/>

## <img src="docs/icons/radio-tower.svg" width="24" align="top"/> Les données : un réseau simulé

Les données d'un opérateur sont confidentielles. J'ai donc écrit un **simulateur** (`src/simulate.py`) qui reproduit
le comportement d'un réseau 4G réaliste :

- **50 antennes** réparties en 4 types de zones (urbain dense, urbain, périurbain, rural), placées sur une carte du Sénégal ;
- **90 jours de mesures horaires**, soit 108 000 lignes et 6 KPI ;
- un **rythme naturel** : creux vers 4 h, pics à midi et en soirée, journées différentes le week-end, légère croissance du trafic ;
- une **physique simple de la congestion** : quand la charge radio approche 100 %, la latence et les coupures grimpent ;
- **655 valeurs manquantes** (compteurs perdus), comme sur un vrai réseau.

<img src="reports/figures/profil_journalier.png" width="100%"/>

J'ai ensuite **injecté 150 incidents** dont je connais la position exacte. C'est ce qui permet de mesurer
objectivement la qualité des détecteurs.

| Type | Ce qui se passe | Durée | KPI qui le révèle |
|---|---|---|---|
| **Panne** | coupure électrique ou perte de transmission | 1 à 6 h | disponibilité, trafic |
| **Saturation** | marché, match, événement : trop d'utilisateurs | 2 à 5 h | charge radio, latence |
| **Cellule dormante** | l'antenne est « disponible » mais sans trafic | 4 à 12 h | utilisateurs, trafic |
| **Dégradation** | matériel défaillant, interférences : hausse progressive | 1 à 4 jours | taux de coupure, latence |

<img src="reports/figures/exemples_anomalies.png" width="100%"/>

## <img src="docs/icons/brain.svg" width="24" align="top"/> Méthode

1. **Nettoyage :** les trous de 3 h maximum sont comblés par interpolation, antenne par antenne.
2. **Découpage temporel :** les **60 premiers jours** servent à apprendre le comportement normal et à régler les seuils, les **30 derniers jours** servent uniquement au test.
3. **Profil normal de chaque antenne :** pour chaque antenne, chaque heure et chaque type de jour (semaine ou week-end), on calcule la **médiane** et la **dispersion** (MAD, *Median Absolute Deviation*) de chaque KPI. La médiane n'est pas faussée par les quelques incidents présents dans la période d'apprentissage.
4. **Écart au profil (z-score robuste) :** pour chaque mesure, on calcule de combien de « dispersions » elle s'éloigne de son profil. 20 utilisateurs à 4 h du matin, c'est normal. À 20 h dans une antenne de Dakar, c'est une alerte.
5. **Tendance sur 24 h :** la **médiane glissante** des écarts de coupure et de latence. Elle ignore un pic court mais monte quand une dégradation dure.
6. **Seuil d'alerte :** réglé sur la période d'apprentissage pour maximiser le F1 au niveau des incidents. En pratique, on le réglerait avec l'historique des tickets d'incidents du NOC.
7. **Persistance :** une alerte n'est levée que si l'anomalie dure **au moins 2 heures de suite**.
8. **Diagnostic :** des règles simples proposent une cause probable (disponibilité effondrée → panne, charge > 90 % → saturation, etc.).

**Comment j'évalue :** je mesure au niveau des **incidents** et non heure par heure, parce que c'est ce qui compte pour un NOC :
- **précision** = part des alertes qui correspondent à un vrai incident ;
- **rappel** = part des incidents qui ont déclenché au moins une alerte ;
- **délai** = nombre d'heures entre le début de l'incident et la première alerte.

## <img src="docs/icons/scale-3d.svg" width="24" align="top"/> Comparaison des détecteurs

<img src="reports/figures/comparaison_methodes.png" width="100%"/>

| Détecteur | Précision | Rappel | F1 | Fausses alertes (30 j) | Cellules dormantes | Dégradations |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Seuils fixes (règles NOC) | 94 % | 62 % | 0,75 | 2 | 0 % | 33 % |
| Isolation Forest sur les KPI bruts | 96 % | 51 % | 0,67 | 1 | 0 % | 0 % |
| **Z-score robuste** (retenu) | **95 %** | **100 %** | **0,97** | **3** | **100 %** | **100 %** |
| Isolation Forest sur les écarts au profil | 95 % | 100 % | 0,98 | 3 | 100 % | 100 % |

**Ce que j'en retiens :**
- **L'Isolation Forest sur les KPI bruts échoue.** Il ne sait pas qu'un trafic faible est normal à 4 h du matin : les heures creuses lui paraissent aussi « bizarres » qu'une panne. Il ne voit que les incidents extrêmes.
- **Le même algorithme devient excellent avec les écarts au profil.** C'est la préparation des variables qui fait la différence, pas l'algorithme.
- **Le z-score et l'Isolation Forest font jeu égal** (F1 0,97 contre 0,98). Je garde le **z-score** parce qu'il est **explicable** : on peut dire au technicien « le taux de coupure est à 8 dispersions au-dessus de sa valeur habituelle à cette heure ». Une boîte noire est plus difficile à faire accepter dans un NOC.

### Effet du filtre de persistance (z-score)

| Persistance | Précision | Rappel | Fausses alertes par jour | Délai médian |
|:---:|:---:|:---:|:---:|:---:|
| aucune (1 h) | 62 % | 98 % | 1,3 | 0 h |
| **2 h** | **95 %** | **100 %** | **0,1** | **1 h** |
| 3 h | 84 % | 84 % | 0,3 | 2 h |

Sans persistance, les pics isolés d'une heure déclenchent **13 fois plus de fausses alertes**. Avec 3 h, on rate les
pannes et saturations courtes. **2 h** est le bon compromis.

## <img src="docs/icons/activity.svg" width="24" align="top"/> Exemple de détection

<img src="reports/figures/detection_exemple.png" width="100%"/>

La panne est signalée dès la 2e heure. La dégradation n'est repérée qu'au bout d'environ 2 jours, quand la hausse
devient nette : c'est le type d'incident le plus difficile. On voit aussi que l'alerte continue quelques heures
après la fin de la dégradation, à cause de la fenêtre glissante de 24 h.

## <img src="docs/icons/play.svg" width="24" align="top"/> Démo interactive

L'application Streamlit simule un tableau de bord de NOC :
- **indicateurs du mois** : alertes, précision, incidents détectés ;
- **carte des antennes** : celles en alerte apparaissent en rouge pour la journée choisie ;
- **liste des alertes du jour** avec la **cause probable** ;
- **courbes d'une antenne** avec les heures en alerte et, en option, les vraies anomalies (connues car les données sont simulées).

<img src="docs/demo_vue_ensemble.png" alt="Vue d'ensemble : indicateurs, carte des antennes et alertes du jour" width="100%"/>

<img src="docs/demo_detail_antenne.png" alt="Détail d'une antenne : courbes des KPI, heures en alerte et anomalie réelle" width="100%"/>

*Ci-dessus : une dégradation progressive sur l'antenne PU-031. Le taux de coupure et la latence montent pendant deux jours ; les points rouges sont les heures en alerte, la zone rouge est l'anomalie réellement injectée.*

```bash
streamlit run app/app.py
```

La démo n'a besoin d'aucun téléchargement : si le dossier `data/` est vide, elle simule le réseau au démarrage.

## <img src="docs/icons/rocket.svg" width="24" align="top"/> Installation

```bash
# Environnement virtuel (recommandé : isole les dépendances de ce projet)
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux / macOS : source .venv/bin/activate)
pip install -r requirements.txt

# 1) Générer les données simulées dans data/
python -m src.simulate

# 2) Régler les détecteurs, les comparer et regénérer tous les graphiques
python -m src.train

# 3) Lancer la démo
streamlit run app/app.py
```

## <img src="docs/icons/folder-tree.svg" width="24" align="top"/> Structure du projet

```
telecom-network-anomaly-detection/
├── app/app.py              # démo Streamlit (carte, alertes, courbes, diagnostic)
├── src/simulate.py         # simulateur du réseau et injection des anomalies
├── src/detect.py           # nettoyage, profils, écarts, détecteurs, évaluation (partagés)
├── src/train.py            # réglage des seuils, comparaison, graphiques
├── models/metadata.json    # seuils retenus et paramètres
├── reports/figures/        # graphiques générés
├── reports/resultats.json  # tous les résultats chiffrés
└── data/                   # données simulées (non versionnées, voir LISEZMOI.md)
```

## <img src="docs/icons/layers.svg" width="24" align="top"/> Stack technique

| | Rôle | Outil |
|:---:|---|---|
| <img src="docs/icons/python.svg" width="20"/> | Langage | **Python** |
| <img src="docs/icons/pandas.svg" width="20"/> | Simulation et manipulation des séries temporelles | **pandas**, NumPy |
| <img src="docs/icons/scikitlearn.svg" width="20"/> | Isolation Forest, métriques | **scikit-learn** |
| <img src="docs/icons/chart-column.svg" width="20"/> | Graphiques du rapport | **Matplotlib** |
| <img src="docs/icons/streamlit.svg" width="20"/> | Tableau de bord interactif | **Streamlit**, Altair |
| <img src="docs/icons/map-pin.svg" width="20"/> | Carte des antennes | **Streamlit** (`st.map`) |

## <img src="docs/icons/lightbulb.svg" width="24" align="top"/> Limites et pistes d'amélioration

- **Les données sont simulées** et les anomalies ont une forme connue. Sur un vrai réseau, les incidents sont plus variés et souvent liés entre eux : les scores seraient plus bas et le seuil serait à régler avec les tickets du NOC.
- **Le jeu de test est petit** (45 incidents en 30 jours) : un incident de plus ou de moins change les pourcentages de quelques points.
- **Les dégradations lentes sont détectées tard** (26 h en médiane). Une méthode de détection de changement (CUSUM) pourrait les repérer plus tôt.
- Une alerte peut **se prolonger après la fin** d'une dégradation, à cause de la fenêtre de 24 h.
- **Corréler les antennes voisines** : si plusieurs sites d'une même ville tombent ensemble, la cause est sans doute commune (coupure électrique, fibre). Une seule alerte groupée suffirait.
- Le **profil normal** est appris une fois pour toutes. Sur la durée, il faudrait le recalculer régulièrement pour suivre la croissance du trafic.

## <img src="docs/icons/mail.svg" width="24" align="top"/> Auteur

**Galyam Boubacar Georges OUEDRAOGO**, élève ingénieur en Data & IA (ESMT Dakar) · GitHub : [@georgesoued](https://github.com/georgesoued)

---

<sub>Données entièrement simulées, aucune donnée d'opérateur réel. Icônes : [Lucide](https://lucide.dev) (ISC) et [Simple Icons](https://simpleicons.org) (CC0).</sub>
