# Données

Ce dossier reçoit les données **simulées** du réseau. Elles ne sont pas versionnées : on les regénère en une commande.

```bash
python -m src.simulate
```

Fichiers produits :

| Fichier | Contenu |
|---|---|
| `kpi_reseau.csv` | 108 000 mesures horaires (50 antennes × 90 jours) : 6 KPI + étiquette d'anomalie |
| `sites.csv` | liste des antennes : zone, ville, coordonnées, capacité |
| `evenements.csv` | les 150 anomalies injectées : site, type, début, durée |

La graine aléatoire est fixée (`SEED = 42` dans `src/simulate.py`) : tout le monde obtient les mêmes données.
Si ce dossier est vide, la démo Streamlit simule les données toute seule au démarrage.
