"""
Démo Streamlit : tableau de bord de supervision d'un réseau mobile.
Lancement : streamlit run app/app.py
"""
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src.detect import alertes, calculer_scores, diagnostiquer, evaluer, preparer, regrouper_alertes  # noqa: E402
from src.simulate import DATA_DIR, simuler  # noqa: E402

st.set_page_config(page_title="Supervision réseau mobile", page_icon=":material/cell_tower:", layout="wide")

LIBELLES = {"utilisateurs": "Utilisateurs connectés", "trafic_go": "Trafic (Go/h)",
            "charge_radio": "Charge radio (%)", "latence_ms": "Latence (ms)",
            "taux_coupure": "Taux de coupure (%)", "disponibilite": "Disponibilité (%)"}


@st.cache_resource(show_spinner="Chargement du réseau et des détecteurs…")
def charger():
    if (DATA_DIR / "kpi_reseau.csv").exists():
        df = pd.read_csv(DATA_DIR / "kpi_reseau.csv", parse_dates=["horodatage"])
        sites = pd.read_csv(DATA_DIR / "sites.csv")
    else:  # pas de données : on les simule (mêmes paramètres, même graine)
        df, sites, _ = simuler()
    meta = json.loads((RACINE / "models" / "metadata.json").read_text())
    _, test, _, modeles, seuils = preparer(df, seuils=meta["seuils"])
    scores = calculer_scores(test, modeles)
    test = test.assign(score=scores["zscore"], alerte=alertes(test, scores, seuils, "zscore"))
    groupes = regrouper_alertes(test, test["alerte"])
    # diagnostic : on regarde l'heure la plus anormale de chaque alerte
    diag = []
    for g in groupes.itertuples():
        fen = test[(test["site"] == g.site) & test["horodatage"].between(g.debut, g.fin)]
        diag.append(diagnostiquer(fen.loc[fen["score"].idxmax()]))
    groupes["diagnostic"] = diag
    groupes = groupes.merge(sites[["site", "zone", "ville"]], on="site")
    perf = evaluer(test, test["alerte"])
    return test, sites, groupes, perf


test, sites, groupes, perf = charger()

st.title("Supervision du réseau mobile")
st.caption("Détection automatique d'anomalies sur 50 antennes 4G (réseau simulé) · "
           "z-score robuste par rapport au profil habituel de chaque antenne, avec persistance de 2 h")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Antennes supervisées", len(sites))
c2.metric("Alertes sur 30 jours", len(groupes))
c3.metric("Précision des alertes", f"{perf['precision']:.0%}", help="Part des alertes qui correspondent à un vrai incident")
c4.metric("Incidents détectés", f"{perf['incidents_detectes']} / {perf['incidents']}")

st.divider()

# ------------------------------------------------------------------ vue du jour
jours = sorted(test["horodatage"].dt.date.unique())
# par défaut : la journée la plus chargée en alertes
nb_par_jour = {j: ((groupes["debut"].dt.date <= j) & (groupes["fin"].dt.date >= j)).sum() for j in jours}
jour = st.select_slider("Journée observée", options=jours, value=max(nb_par_jour, key=nb_par_jour.get),
                        format_func=lambda d: d.strftime("%d/%m/%Y"))

du_jour = groupes[(groupes["debut"].dt.date <= jour) & (groupes["fin"].dt.date >= jour)]
gauche, droite = st.columns([1, 1.3])

with gauche:
    st.subheader("Carte des antennes")
    carte = sites[["site", "lat", "lon"]].copy()
    en_alerte = carte["site"].isin(du_jour["site"])
    carte["couleur"] = np.where(en_alerte, "#dc3c3d", "#257de0")
    carte["taille"] = np.where(en_alerte, 9000, 3500)
    st.map(carte, latitude="lat", longitude="lon", color="couleur", size="taille", zoom=5)
    st.caption("Rouge : antenne en alerte ce jour-là · Bleu : fonctionnement normal")

with droite:
    st.subheader(f"Alertes du {jour.strftime('%d/%m/%Y')}")
    if du_jour.empty:
        st.success("Aucune alerte ce jour-là.", icon=":material/check_circle:")
    else:
        tableau = du_jour[["site", "ville", "zone", "debut", "duree_h", "diagnostic"]].rename(columns={
            "site": "Antenne", "ville": "Ville", "zone": "Zone", "debut": "Début",
            "duree_h": "Durée (h)", "diagnostic": "Cause probable"})
        st.dataframe(tableau, hide_index=True, width="stretch",
                     column_config={"Début": st.column_config.DatetimeColumn(format="DD/MM HH:mm")})

st.divider()

# ------------------------------------------------------------------ détail d'une antenne
st.subheader("Détail d'une antenne")
liste = sorted(sites["site"])
defaut = du_jour["site"].iloc[0] if not du_jour.empty else liste[0]
col_a, col_b, col_c = st.columns([1, 1.4, 1])
site = col_a.selectbox("Antenne", liste, index=liste.index(defaut))
kpis = col_b.multiselect("Indicateurs", list(LIBELLES), default=["utilisateurs", "taux_coupure", "latence_ms"],
                         format_func=LIBELLES.get)
voir_vrai = col_c.toggle("Montrer les vraies anomalies", value=True,
                         help="Possible uniquement parce que les données sont simulées : on sait où les anomalies ont été injectées.")

debut = pd.Timestamp(jour) - pd.Timedelta(days=3)
fin = pd.Timestamp(jour) + pd.Timedelta(days=4)
s = test[(test["site"] == site) & test["horodatage"].between(debut, fin)]

for k in kpis:
    base = alt.Chart(s).encode(x=alt.X("horodatage:T", title=None, axis=alt.Axis(format="%d/%m %Hh")))
    couches = []
    if voir_vrai and (s["anomalie"] == 1).any():
        vrai = s[s["anomalie"] == 1].groupby("id_evenement").agg(
            debut=("horodatage", "min"), fin=("horodatage", "max"), type=("type_anomalie", "first")).reset_index()
        vrai["fin"] = vrai["fin"] + pd.Timedelta(hours=1)
        couches.append(alt.Chart(vrai).mark_rect(color="#dc3c3d", opacity=0.12).encode(
            x="debut:T", x2="fin:T", tooltip=[alt.Tooltip("type:N", title="Anomalie réelle")]))
    couches.append(base.mark_line(color="#257de0", strokeWidth=2).encode(
        y=alt.Y(f"{k}:Q", title=LIBELLES[k]),
        tooltip=[alt.Tooltip("horodatage:T", format="%d/%m %Hh", title="Heure"), alt.Tooltip(f"{k}:Q", format=".2f", title=LIBELLES[k])]))
    couches.append(base.transform_filter(alt.datum.alerte).mark_circle(color="#dc3c3d", size=70, opacity=1,
                                                                       stroke="white", strokeWidth=1.5).encode(
        y=f"{k}:Q", tooltip=[alt.Tooltip("horodatage:T", format="%d/%m %Hh", title="Alerte"),
                             alt.Tooltip(f"{k}:Q", format=".2f", title=LIBELLES[k])]))
    st.altair_chart(alt.layer(*couches).properties(height=190), width="stretch")

st.caption("Ligne bleue : mesure horaire · Points rouges : heures en alerte · Zones rouges : anomalies réellement injectées")
