"""
Simulation des KPI horaires d'un réseau mobile 4G (opérateur fictif).

Les vraies données d'un opérateur sont confidentielles : on fabrique donc un réseau
réaliste (rythme jour/nuit, semaine/week-end, différences entre zones) puis on y
injecte des anomalies connues. Comme on sait où sont les anomalies, on peut mesurer
objectivement la qualité des détecteurs.

Usage :  python -m src.simulate
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_JOURS = 90
DEBUT = "2025-09-01"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

KPIS = ["utilisateurs", "trafic_go", "charge_radio", "latence_ms", "taux_coupure", "disponibilite"]

# Caractéristiques moyennes par type de zone
ZONES = {
    #                 nb sites, utilisateurs max, capacité (Go/h), latence de base
    "urbain dense":  (12, 420, 95.0, 22),
    "urbain":        (16, 260, 70.0, 26),
    "périurbain":    (12, 150, 45.0, 30),
    "rural":         (10,  60, 25.0, 38),
}

# Villes fictives (coordonnées approximatives au Sénégal) pour la carte de la démo
VILLES = {
    "urbain dense": [("Dakar", 14.69, -17.45)],
    "urbain": [("Dakar", 14.74, -17.40), ("Thiès", 14.79, -16.93), ("Saint-Louis", 16.02, -16.49)],
    "périurbain": [("Rufisque", 14.72, -17.27), ("Mbour", 14.42, -16.97), ("Kaolack", 14.15, -16.07)],
    "rural": [("Fatick", 14.34, -16.41), ("Tambacounda", 13.77, -13.67), ("Kolda", 12.89, -14.94),
              ("Louga", 15.62, -16.22)],
}

CODES = {"urbain dense": "UD", "urbain": "UR", "périurbain": "PU", "rural": "RU"}

TYPES_ANOMALIE = ["panne", "saturation", "cellule dormante", "dégradation"]


def profil_journalier(heure, weekend):
    """Part de la charge maximale selon l'heure (creux vers 4h, pics midi et 20-21h)."""
    h = np.asarray(heure, dtype=float)
    base = 0.12 + 0.45 * np.exp(-((h - 12.5) ** 2) / 10) + 0.60 * np.exp(-((h - 20.5) ** 2) / 6)
    base += 0.25 * np.exp(-((h - 9) ** 2) / 4)
    # le week-end : réveil plus tard, soirée plus chargée
    base_we = 0.12 + 0.50 * np.exp(-((h - 14) ** 2) / 14) + 0.70 * np.exp(-((h - 21) ** 2) / 7)
    p = np.where(weekend, base_we, base)
    return p / 1.05


def creer_sites(rng):
    lignes = []
    for zone, (n, users_max, capa, lat) in ZONES.items():
        for i in range(n):
            ville, la, lo = VILLES[zone][i % len(VILLES[zone])]
            lignes.append({
                "site": f"{CODES[zone]}-{len(lignes) + 1:03d}",
                "zone": zone,
                "ville": ville,
                "lat": la + rng.normal(0, 0.04),
                "lon": lo + rng.normal(0, 0.04),
                "users_max": users_max * rng.uniform(0.7, 1.3),
                "capacite": capa * rng.uniform(0.85, 1.15),
                "latence_base": lat + rng.normal(0, 2),
            })
    return pd.DataFrame(lignes)


def kpi_normaux(sites, rng):
    heures = pd.date_range(DEBUT, periods=N_JOURS * 24, freq="h")
    blocs = []
    for s in sites.itertuples():
        h = heures.hour.values
        we = heures.dayofweek.values >= 5
        charge = profil_journalier(h, we)
        # légère croissance du trafic sur la période (+5 % en 3 mois) et bruit journalier
        tendance = 1 + 0.05 * np.arange(len(heures)) / len(heures)
        jour = rng.normal(1, 0.05, N_JOURS).repeat(24)
        users = s.users_max * charge * tendance * jour * rng.lognormal(0, 0.10, len(heures))
        trafic = users * 0.19 * rng.lognormal(0, 0.12, len(heures))
        charge_radio = np.clip(100 * trafic / s.capacite, 1, 100)
        # la latence et les coupures augmentent fortement quand la cellule approche de la saturation
        congestion = np.clip((charge_radio - 70) / 30, 0, None) ** 2
        latence = s.latence_base + 4 * charge + 45 * congestion + rng.gamma(2, 1.5, len(heures))
        coupure = 0.15 + s.latence_base / 120 + 0.25 * charge + 2.0 * congestion + rng.gamma(1.5, 0.08, len(heures))
        dispo = 100 - rng.exponential(0.03, len(heures))
        blocs.append(pd.DataFrame({
            "horodatage": heures, "site": s.site,
            "utilisateurs": users, "trafic_go": trafic, "charge_radio": charge_radio,
            "latence_ms": latence, "taux_coupure": coupure, "disponibilite": dispo,
        }))
    df = pd.concat(blocs, ignore_index=True)
    df["anomalie"] = 0
    df["type_anomalie"] = ""
    df["id_evenement"] = -1
    return df


def injecter_anomalies(df, sites, rng, n_evenements=150):
    """Injecte des anomalies réalistes et renvoie la liste des événements."""
    n_h = N_JOURS * 24
    index_site = {s: i for i, s in enumerate(sites["site"])}
    capa = dict(zip(sites["site"], sites["capacite"]))
    evenements = []
    occupe = np.zeros((len(sites), n_h), dtype=bool)
    poids = [0.30, 0.25, 0.20, 0.25]
    tentatives = 0
    while len(evenements) < n_evenements and tentatives < 10_000:
        tentatives += 1
        site = rng.choice(sites["site"])
        typ = rng.choice(TYPES_ANOMALIE, p=poids)
        duree = {"panne": rng.integers(1, 7), "saturation": rng.integers(2, 6),
                 "cellule dormante": rng.integers(3, 13), "dégradation": rng.integers(24, 97)}[typ]
        if typ == "saturation":
            # une saturation arrive aux heures chargées (marché, match, événement)
            jour = rng.integers(0, N_JOURS)
            debut = jour * 24 + rng.integers(10, 21)
        else:
            debut = rng.integers(0, n_h - duree)
        fin = min(debut + duree, n_h)
        i_site = index_site[site]
        if occupe[i_site, max(debut - 24, 0):fin + 24].any():
            continue
        occupe[i_site, debut:fin] = True
        lignes = df.index[(df["site"] == site)][debut:fin]
        n = len(lignes)
        eid = len(evenements)

        if typ == "panne":
            # coupure électrique, transmission perdue : l'antenne tombe totalement ou partiellement
            dispo = rng.uniform(0, 60)
            f = dispo / 100
            df.loc[lignes, "disponibilite"] = dispo + rng.normal(0, 2, n).clip(-dispo, 5)
            for k in ["utilisateurs", "trafic_go", "charge_radio"]:
                df.loc[lignes, k] *= f
            df.loc[lignes, "taux_coupure"] = rng.uniform(3, 25, n)
            df.loc[lignes, "latence_ms"] *= rng.uniform(1.5, 3, n)
        elif typ == "saturation":
            mult = rng.uniform(1.3, 1.8)
            df.loc[lignes, "utilisateurs"] *= mult
            df.loc[lignes, "trafic_go"] = np.minimum(df.loc[lignes, "trafic_go"] * mult, capa[site] * rng.uniform(0.92, 1.0, n))
            df.loc[lignes, "charge_radio"] = rng.uniform(94, 100, n)
            df.loc[lignes, "latence_ms"] += rng.uniform(30, 120, n)
            df.loc[lignes, "taux_coupure"] += rng.uniform(0.8, 4, n)
        elif typ == "cellule dormante":
            # « sleeping cell » : l'antenne se déclare disponible mais plus personne n'y est servi
            f = rng.uniform(0.0, 0.25) * rng.uniform(0.7, 1.0, n)
            for k in ["utilisateurs", "trafic_go", "charge_radio"]:
                df.loc[lignes, k] *= f
        else:  # dégradation progressive (matériel défaillant, interférences)
            rampe = np.linspace(0, 1, n)
            df.loc[lignes, "taux_coupure"] += rampe * rng.uniform(0.5, 2.0)
            df.loc[lignes, "latence_ms"] += rampe * rng.uniform(5, 25)
            df.loc[lignes, "trafic_go"] *= 1 - 0.25 * rampe

        df.loc[lignes, ["anomalie", "type_anomalie", "id_evenement"]] = [1, typ, eid]
        evenements.append({"id_evenement": eid, "site": site, "type": typ,
                           "debut": df.loc[lignes[0], "horodatage"], "duree_h": n})
    return pd.DataFrame(evenements)


def ajouter_trous(df, rng, part=0.002):
    """Valeurs manquantes : remontées de compteurs perdues, comme sur un vrai réseau."""
    for k in ["latence_ms", "taux_coupure", "trafic_go"]:
        masque = rng.random(len(df)) < part
        df.loc[masque, k] = np.nan
    return df


def simuler(seed=SEED):
    rng = np.random.default_rng(seed)
    sites = creer_sites(rng)
    df = kpi_normaux(sites, rng)
    evenements = injecter_anomalies(df, sites, rng)
    df = ajouter_trous(df, rng)
    df[KPIS] = df[KPIS].round(3)
    return df, sites, evenements


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    df, sites, ev = simuler()
    df.to_csv(DATA_DIR / "kpi_reseau.csv", index=False)
    sites.round(4).to_csv(DATA_DIR / "sites.csv", index=False)
    ev.to_csv(DATA_DIR / "evenements.csv", index=False)
    print(f"{len(df):,} mesures, {df['site'].nunique()} sites, {len(ev)} anomalies injectées "
          f"({df['anomalie'].mean():.1%} des heures)")
    print(ev["type"].value_counts().to_string())
