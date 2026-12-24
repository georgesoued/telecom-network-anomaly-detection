"""
Préparation des données et détecteurs d'anomalies (partagés par l'entraînement et la démo).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.simulate import KPIS

JOURS_APPRENTISSAGE = 60   # les 60 premiers jours servent à apprendre le comportement normal
PERSISTANCE = 2            # une alerte n'est levée que si l'anomalie dure au moins 2 heures de suite

# Plancher de l'échelle de chaque KPI : évite qu'une variation minuscule donne un écart énorme
# quand un indicateur est presque constant (la disponibilité est à 99,9x % quasiment tout le temps).
PLANCHER = {"utilisateurs": 2.0, "trafic_go": 0.3, "charge_radio": 2.0,
            "latence_ms": 2.0, "taux_coupure": 0.08, "disponibilite": 0.5}

Z_COLS = [f"z_{k}" for k in KPIS]
TENDANCE_COLS = ["z_taux_coupure_24h", "z_latence_ms_24h"]
FEATURES_IF_BRUT = KPIS + ["heure"]
FEATURES_IF_ECARTS = Z_COLS + TENDANCE_COLS

NOMS_METHODES = {
    "seuils": "Seuils fixes (règles NOC)",
    "zscore": "Z-score robuste",
    "if_brut": "Isolation Forest (KPI bruts)",
    "if_ecarts": "Isolation Forest (écarts au profil)",
}


def nettoyer(df):
    """Trie les mesures et comble les petits trous (≤ 3 h) par interpolation, site par site."""
    df = df.sort_values(["site", "horodatage"]).reset_index(drop=True)
    df["horodatage"] = pd.to_datetime(df["horodatage"])
    df[KPIS] = df.groupby("site")[KPIS].transform(lambda s: s.interpolate(limit=3).ffill().bfill())
    df["heure"] = df["horodatage"].dt.hour
    df["weekend"] = (df["horodatage"].dt.dayofweek >= 5).astype(int)
    return df


def separer(df):
    """Découpage temporel : on apprend sur le passé, on évalue sur le futur."""
    limite = df["horodatage"].min() + pd.Timedelta(days=JOURS_APPRENTISSAGE)
    return df[df["horodatage"] < limite].copy(), df[df["horodatage"] >= limite].copy()


def apprendre_profils(train):
    """Profil normal de chaque site : médiane et dispersion (MAD) par heure et type de jour."""
    g = train.groupby(["site", "heure", "weekend"])[KPIS]
    med = g.median()
    mad = g.agg(lambda s: (s - s.median()).abs().median())
    profils = med.add_suffix("_med").join(mad.add_suffix("_mad")).reset_index()
    return profils


def ajouter_ecarts(df, profils):
    """Écart de chaque KPI à son profil normal, en nombre de « dispersions » (z-score robuste)."""
    df = df.merge(profils, on=["site", "heure", "weekend"], how="left")
    for k in KPIS:
        echelle = np.maximum.reduce([1.4826 * df[f"{k}_mad"], 0.05 * df[f"{k}_med"].abs(),
                                     np.full(len(df), PLANCHER[k])])
        df[f"z_{k}"] = ((df[k] - df[f"{k}_med"]) / echelle).clip(-30, 30)
    df = df.drop(columns=[c for c in df.columns if c.endswith(("_med", "_mad"))])
    # tendance sur 24 h : une dégradation lente reste faible heure par heure mais s'accumule.
    # On prend la médiane glissante (et pas la moyenne) : un pic court comme une panne de 3 h
    # ne la fait pas bouger, alors qu'une hausse qui dure la fait monter.
    for k in ["taux_coupure", "latence_ms"]:
        df[f"z_{k}_24h"] = df.groupby("site")[f"z_{k}"].transform(
            lambda s: s.rolling(24, min_periods=6).median()).fillna(0)
    return df


# ---------------------------------------------------------------- détecteurs

def score_seuils(df):
    """Règles fixes typiques d'un centre de supervision (NOC) : 1 = alerte, 0 = normal."""
    return ((df["disponibilite"] < 95) | (df["taux_coupure"] > 2.0)
            | (df["latence_ms"] > 100) | (df["charge_radio"] > 90)).astype(float)


def score_zscore(df):
    """Plus grand écart absolu parmi les KPI (instantané) ou leur tendance sur 24 h."""
    return np.maximum(df[Z_COLS].abs().max(axis=1), df[TENDANCE_COLS].max(axis=1) * 1.5)


def entrainer_if(train, colonnes):
    modele = IsolationForest(n_estimators=200, max_samples=4096, contamination="auto", random_state=0)
    modele.fit(train[colonnes])
    return modele


def score_if(modele, df, colonnes):
    return -modele.score_samples(df[colonnes])   # plus c'est grand, plus c'est anormal


def calculer_scores(df, modeles):
    return {
        "seuils": score_seuils(df).values,
        "zscore": score_zscore(df).values,
        "if_brut": score_if(modeles["if_brut"], df, FEATURES_IF_BRUT),
        "if_ecarts": score_if(modeles["if_ecarts"], df, FEATURES_IF_ECARTS),
    }


def persistance(df, brut, k=PERSISTANCE):
    """Garde une alerte seulement si le score dépasse le seuil k heures de suite sur le même site.
    Cela supprime les fausses alertes isolées (un pic d'une heure) au prix d'une heure de retard."""
    if k <= 1:
        return np.asarray(brut, dtype=bool)
    s = pd.Series(np.asarray(brut, dtype=int), index=df.index)
    cumul = s.groupby(df["site"].values).transform(lambda x: x.rolling(k, min_periods=1).sum())
    return (cumul >= k).values


def regrouper_alertes(df, alerte):
    """Transforme les heures en alerte en « alertes » : une suite d'heures consécutives sur un site."""
    d = df[["site", "horodatage", "id_evenement"]].reset_index(drop=True).assign(alerte=np.asarray(alerte))
    nouveau = (d["alerte"] != d["alerte"].shift()) | (d["site"] != d["site"].shift())
    d["groupe"] = nouveau.cumsum()
    d = d[d["alerte"]]
    return d.groupby("groupe").agg(site=("site", "first"), debut=("horodatage", "first"),
                                   fin=("horodatage", "last"), duree_h=("alerte", "size"),
                                   vraie=("id_evenement", lambda s: bool((s >= 0).any())))


def evaluer(df, alerte):
    """Évaluation « métier », au niveau des incidents et des alertes (et non heure par heure) :
    - précision = part des alertes qui correspondent à un vrai incident ;
    - rappel = part des incidents qui ont déclenché au moins une alerte ;
    - délai = heures entre le début de l'incident et la première alerte."""
    alerte = np.asarray(alerte, dtype=bool)
    groupes = regrouper_alertes(df, alerte)
    d = df.assign(alerte=alerte)
    inc = d[d["id_evenement"] >= 0].groupby("id_evenement")
    detecte = inc["alerte"].any()
    delai = inc.apply(lambda g: int(np.argmax(g["alerte"].values)) if g["alerte"].any() else np.nan,
                      include_groups=False)
    p = groupes["vraie"].mean() if len(groupes) else 0.0
    r = detecte.mean()
    jours = df["horodatage"].dt.normalize().nunique()
    return {
        "precision": float(p), "rappel": float(r), "f1": float(2 * p * r / max(p + r, 1e-9)),
        "nb_alertes": int(len(groupes)), "fausses_alertes_par_jour": float((~groupes["vraie"]).sum() / jours),
        "incidents": int(len(detecte)), "incidents_detectes": int(detecte.sum()),
        "delai_median_h": float(np.nanmedian(delai)) if detecte.any() else None,
        "rappel_par_type": inc["type_anomalie"].first().to_frame().assign(d=detecte)
                              .groupby("type_anomalie")["d"].mean().round(3).to_dict(),
        "delai_par_type": {t: (None if pd.isna(v) else float(v)) for t, v in
                           inc["type_anomalie"].first().to_frame().assign(d=delai)
                              .groupby("type_anomalie")["d"].median().items()},
    }


def regler_seuil(df, score, k=PERSISTANCE):
    """Cherche le seuil d'alerte qui maximise le F1 « incidents » sur la période d'apprentissage.
    En pratique, ce réglage se ferait avec l'historique des incidents connus (tickets du NOC)."""
    meilleur = (-1, None)
    for q in np.linspace(0.90, 0.999, 40):
        t = float(np.quantile(score, q))
        f1 = evaluer(df, persistance(df, score >= t, k))["f1"]
        if f1 > meilleur[0]:
            meilleur = (f1, t)
    return meilleur[1]


def preparer(df_brut, seuils=None):
    """Pipeline complet : nettoyage, découpage, profils, écarts, modèles et seuils.
    Si les seuils sont fournis (models/metadata.json), on saute l'étape de réglage."""
    df = nettoyer(df_brut)
    train, test = separer(df)
    profils = apprendre_profils(train)
    train = ajouter_ecarts(train, profils)
    test = ajouter_ecarts(test, profils)
    modeles = {"if_brut": entrainer_if(train, FEATURES_IF_BRUT),
               "if_ecarts": entrainer_if(train, FEATURES_IF_ECARTS)}
    if seuils is None:
        scores_train = calculer_scores(train, modeles)
        seuils = {m: (0.5 if m == "seuils" else regler_seuil(train, s)) for m, s in scores_train.items()}
    return train, test, profils, modeles, seuils


def alertes(df, scores, seuils, methode="zscore", k=PERSISTANCE):
    return persistance(df, scores[methode] >= seuils[methode], k)


# ---------------------------------------------------------------- diagnostic

def diagnostiquer(ligne):
    """Cause probable d'une alerte, à partir des KPI (aide au technicien, pas un modèle)."""
    if ligne["disponibilite"] < 90:
        return "Panne probable (antenne indisponible)"
    if ligne["charge_radio"] > 90:
        return "Saturation (trop d'utilisateurs)"
    if ligne["z_utilisateurs"] < -4 and ligne["z_trafic_go"] < -4:
        return "Cellule dormante (disponible mais sans trafic)"
    if ligne["z_taux_coupure_24h"] > 2 or ligne["z_latence_ms_24h"] > 2:
        return "Dégradation progressive (coupures ou latence en hausse)"
    return "Comportement inhabituel à vérifier"
