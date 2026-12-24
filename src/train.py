"""
Entraînement, évaluation et graphiques du projet.

Usage :
    python -m src.simulate     # 1) génère les données dans data/
    python -m src.train        # 2) détecteurs, comparaison, graphiques, résultats
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.dates
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.detect import (NOMS_METHODES, PERSISTANCE, alertes, calculer_scores, evaluer,
                        persistance, preparer, regler_seuil)
from src.simulate import DATA_DIR

RACINE = Path(__file__).resolve().parents[1]
FIG = RACINE / "reports" / "figures"

# Palette (catégorielle validée daltonisme) et couleur « alerte »
BLEU, ORANGE, VERT_EAU, JAUNE = "#257de0", "#f47230", "#00b894", "#f2a600"
ROUGE, GRIS, ENCRE, ENCRE2 = "#dc3c3d", "#9c9c9c", "#191919", "#666666"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "savefig.bbox": "tight", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#cccccc",
    "axes.labelcolor": ENCRE2, "xtick.color": ENCRE2, "ytick.color": ENCRE2,
    "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlecolor": ENCRE,
    "legend.frameon": False,
})

LIBELLES = {"utilisateurs": "Utilisateurs connectés", "trafic_go": "Trafic (Go/h)",
            "charge_radio": "Charge radio (%)", "latence_ms": "Latence (ms)",
            "taux_coupure": "Taux de coupure (%)", "disponibilite": "Disponibilité (%)"}


def fig_profils(train, sites):
    d = train[train["anomalie"] == 0].merge(sites[["site", "zone"]], on="site")
    zones = ["urbain dense", "urbain", "périurbain", "rural"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), sharey=True)
    for ax, z in zip(axes, zones):
        g = d[d["zone"] == z].groupby(["weekend", "heure"])["utilisateurs"].median().unstack(0)
        ax.plot(g.index, g[0], color=BLEU, lw=2)
        ax.plot(g.index, g[1], color=ORANGE, lw=2)
        ax.set_title(z.capitalize())
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xlabel("Heure")
        if z == zones[0]:
            ax.set_ylabel("Utilisateurs (médiane par site)")
            ax.text(21.5, g[1].max() * 1.02, "week-end", color=ENCRE2, ha="right", va="bottom", fontsize=9)
            ax.text(12, g[0].loc[12] * 1.06, "semaine", color=ENCRE2, ha="center", va="bottom", fontsize=9)
    fig.suptitle("Profil journalier du nombre d'utilisateurs par type de zone", fontweight="bold", y=1.03)
    fig.savefig(FIG / "profil_journalier.png")
    plt.close(fig)


def fig_exemples(df, evenements):
    """Un exemple de chaque type d'anomalie, avec le KPI qui la révèle le mieux."""
    choix = {"panne": "disponibilite", "saturation": "charge_radio",
             "cellule dormante": "trafic_go", "dégradation": "taux_coupure"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.2))
    for ax, (typ, kpi) in zip(axes.ravel(), choix.items()):
        ev = evenements[(evenements["type"] == typ)].sort_values("duree_h", ascending=False).iloc[len(evenements[evenements["type"] == typ]) // 2]
        debut = pd.Timestamp(ev["debut"])
        fen = df[(df["site"] == ev["site"]) & (df["horodatage"] >= debut - pd.Timedelta(days=2))
                 & (df["horodatage"] <= debut + pd.Timedelta(hours=int(ev["duree_h"])) + pd.Timedelta(days=1))]
        ax.axvspan(debut, debut + pd.Timedelta(hours=int(ev["duree_h"])), color=ROUGE, alpha=0.12, lw=0)
        ax.plot(fen["horodatage"], fen[kpi], color=BLEU, lw=1.6)
        ax.set_title(f"{typ.capitalize()} : site {ev['site']}")
        ax.set_ylabel(LIBELLES[kpi])
        ax.xaxis.set_major_locator(matplotlib.dates.DayLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d/%m"))
        ax.text(debut, ax.get_ylim()[1], " anomalie injectée", color=ROUGE, va="top", fontsize=9)
    fig.suptitle("Les 4 types d'anomalies injectées dans le réseau simulé", fontweight="bold", y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "exemples_anomalies.png")
    plt.close(fig)


def fig_comparaison(res):
    methodes = list(NOMS_METHODES)
    mesures = [("precision", "Précision", BLEU), ("rappel", "Rappel", ORANGE), ("f1", "F1", VERT_EAU)]
    x = np.arange(len(methodes))
    l = 0.26
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for i, (cle, nom, c) in enumerate(mesures):
        vals = [res[m][cle] for m in methodes]
        barres = ax.bar(x + (i - 1) * l, vals, l - 0.02, color=c, label=nom)
        if cle == "f1":
            for b, v in zip(barres, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=9, color=ENCRE)
    ax.set_xticks(x, [NOMS_METHODES[m].replace(" (", "\n(") for m in methodes])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (jeu de test, 30 jours)")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.12))
    ax.set_title("Comparaison des détecteurs (au niveau des incidents, persistance 2 h)", pad=28)
    fig.savefig(FIG / "comparaison_methodes.png")
    plt.close(fig)


def fig_detection(test, alerte, sites):
    """Deux semaines d'un site du jeu de test : vraies anomalies et alertes levées."""
    d = test.assign(alerte=alerte)
    # site du test qui a vécu le plus de types d'incidents différents
    site = d[d["anomalie"] == 1].groupby("site")["type_anomalie"].nunique().idxmax()
    s = d[d["site"] == site]
    inc = s[s["anomalie"] == 1]
    centre = inc["horodatage"].iloc[0]
    s = s[(s["horodatage"] >= centre - pd.Timedelta(days=4)) & (s["horodatage"] <= centre + pd.Timedelta(days=10))]
    kpis = ["utilisateurs", "taux_coupure", "latence_ms"]
    fig, axes = plt.subplots(len(kpis), 1, figsize=(12, 6.5), sharex=True)
    for ax, k in zip(axes, kpis):
        for _, g in s[s["anomalie"] == 1].groupby("id_evenement"):
            ax.axvspan(g["horodatage"].min(), g["horodatage"].max() + pd.Timedelta(hours=1), color=ROUGE, alpha=0.12, lw=0)
        ax.plot(s["horodatage"], s[k], color=BLEU, lw=1.3)
        a = s[s["alerte"]]
        ax.scatter(a["horodatage"], a[k], s=22, color=ROUGE, edgecolor="white", linewidth=1, zorder=3)
        ax.set_ylabel(LIBELLES[k])
    for _, g in s[s["anomalie"] == 1].groupby("id_evenement"):
        axes[0].text(g["horodatage"].min(), axes[0].get_ylim()[1], " " + g["type_anomalie"].iloc[0],
                     color=ROUGE, va="top", fontsize=9)
    axes[-1].xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=2))
    axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d/%m"))
    zone = sites.set_index("site").loc[site, "zone"]
    fig.suptitle(f"Site {site} ({zone}) : zones rouges = anomalies réelles, points rouges = alertes du détecteur",
                 fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(FIG / "detection_exemple.png")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    (RACINE / "models").mkdir(exist_ok=True)
    df_brut = pd.read_csv(DATA_DIR / "kpi_reseau.csv", parse_dates=["horodatage"])
    sites = pd.read_csv(DATA_DIR / "sites.csv")
    evenements = pd.read_csv(DATA_DIR / "evenements.csv")
    print(f"{len(df_brut):,} mesures chargées, {df_brut[['latence_ms','taux_coupure','trafic_go']].isna().sum().sum()} valeurs manquantes")

    train, test, profils, modeles, seuils = preparer(df_brut)
    print(f"Apprentissage : {len(train):,} mesures (60 jours) | Test : {len(test):,} mesures (30 jours)")

    scores_test = calculer_scores(test, modeles)
    resultats = {}
    for m in NOMS_METHODES:
        resultats[m] = evaluer(test, alertes(test, scores_test, seuils, m))
        r = resultats[m]
        print(f"{NOMS_METHODES[m]:38s} précision {r['precision']:.2f}  rappel {r['rappel']:.2f}  "
              f"F1 {r['f1']:.2f}  fausses alertes/jour {r['fausses_alertes_par_jour']:.2f}")

    # effet du filtre de persistance sur le z-score (seuil re-réglé à chaque fois)
    scores_train = calculer_scores(train, modeles)
    effet = {}
    for k in [1, 2, 3]:
        t = regler_seuil(train, scores_train["zscore"], k)
        r = evaluer(test, persistance(test, scores_test["zscore"] >= t, k))
        effet[k] = {c: r[c] for c in ["precision", "rappel", "f1", "fausses_alertes_par_jour", "delai_median_h"]}
        print(f"Persistance {k} h : précision {r['precision']:.2f}  rappel {r['rappel']:.2f}  "
              f"fausses alertes/jour {r['fausses_alertes_par_jour']:.2f}")

    fig_profils(train, sites)
    fig_exemples(pd.concat([train, test]), evenements)
    fig_comparaison(resultats)
    fig_detection(test, alertes(test, scores_test, seuils, "zscore"), sites)

    with open(RACINE / "reports" / "resultats.json", "w", encoding="utf-8") as f:
        json.dump({"methodes": resultats, "persistance_zscore": effet}, f, ensure_ascii=False, indent=2, default=str)
    with open(RACINE / "models" / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"seuils": seuils, "persistance_h": PERSISTANCE, "methode_retenue": "zscore"}, f, indent=2)
    print("Graphiques enregistrés dans reports/figures/")


if __name__ == "__main__":
    main()
