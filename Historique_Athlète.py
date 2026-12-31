import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DUREES_PPR = {
    "1s": 1,
    "5s": 5,
    "15s": 15,
    "30s": 30,
    "1min": 60,
    "2min": 120,
    "5min": 300,
    "10min": 600,
    "20min": 1200,
    "60min": 3600,
}


def extraire_date_fichier(nom_fichier):
    """Extrait la date/heure depuis un nom de fichier Golden Cheetah (YYYY_MM_DD_HH_MM_SS.csv)."""
    stem = Path(nom_fichier).stem
    return pd.to_datetime(stem, format="%Y_%m_%d_%H_%M_%S", errors="coerce")


def calculer_puissance_normalisee(serie_power):
    """Calcule la Puissance Normalisée (NP, méthode Coggan sur fenêtre glissante 30s)."""
    if len(serie_power) < 30:
        return None
    moyenne_30s = serie_power.rolling(window=30).mean().dropna()
    if moyenne_30s.empty:
        return None
    return float((moyenne_30s ** 4).mean() ** 0.25)


def calculer_denivele_positif(serie_alt):
    """Estime le dénivelé positif (D+) en lissant légèrement l'altitude pour filtrer le bruit."""
    if serie_alt.notna().sum() < 2:
        return None
    alt_lissee = serie_alt.interpolate(method="linear").rolling(window=5, min_periods=1).mean()
    diffs = alt_lissee.diff()
    return float(diffs[diffs > 0].sum())


def analyser_physiologie_complete(chemin_fichier, poids_kg=80.0):
    """Analyse un fichier CSV Golden Cheetah pour extraire PPR, FC, VO2max et métriques de sortie."""
    df = pd.read_csv(chemin_fichier)

    if df.empty or not {"secs", "power", "hr"}.issubset(df.columns):
        return None

    df["timestamp"] = pd.to_datetime(df["secs"], unit="s")
    df = df.set_index("timestamp").sort_index()
    df_clean = df.resample("1s").mean()

    # Nettoyage puissance : valeurs négatives ou manquantes mises à 0
    df_clean["power"] = df_clean["power"].fillna(0).clip(lower=0)

    # Nettoyage FC : suppression des valeurs aberrantes AVANT interpolation
    df_clean.loc[(df_clean["hr"] < 30) | (df_clean["hr"] > 220), "hr"] = np.nan
    df_clean["hr"] = df_clean["hr"].interpolate(method="linear")

    resultats = {}
    resultats["Duree_sec"] = int(len(df_clean))

    if "km" in df.columns and df["km"].notna().any():
        resultats["Distance_km"] = float(df["km"].max() - df["km"].min())
    else:
        resultats["Distance_km"] = None

    if "alt" in df_clean.columns:
        resultats["Denivele_D_plus_m"] = calculer_denivele_positif(df_clean["alt"])
    else:
        resultats["Denivele_D_plus_m"] = None

    if "cad" in df_clean.columns and (df_clean["cad"] > 0).any():
        resultats["Cadence_Moyenne_rpm"] = float(df_clean.loc[df_clean["cad"] > 0, "cad"].mean())
    else:
        resultats["Cadence_Moyenne_rpm"] = None

    resultats["Puissance_Moyenne_W"] = float(df_clean["power"].mean())
    np_watts = calculer_puissance_normalisee(df_clean["power"])
    resultats["Puissance_Normalisee_NP"] = np_watts

    fc_max = df_clean["hr"].max()
    fc_moy = df_clean["hr"].mean()
    resultats["FC_Max_Absolue"] = float(fc_max) if pd.notna(fc_max) else None
    resultats["FC_Moyenne_Globale"] = float(fc_moy) if pd.notna(fc_moy) else None

    if np_watts is not None and pd.notna(fc_moy) and fc_moy > 0:
        resultats["Efficience_Aerobie_EF"] = float(np_watts / fc_moy)
    else:
        resultats["Efficience_Aerobie_EF"] = None

    for label, secondes in DUREES_PPR.items():
        if len(df_clean) >= secondes:
            puissance_glissante = df_clean["power"].rolling(window=secondes).mean()
            puissance_max = puissance_glissante.max()
            resultats[f"PPR_{label}_Watts"] = float(puissance_max)

            fin_effort_idx = puissance_glissante.idxmax()
            if pd.notna(fin_effort_idx):
                debut_effort_idx = fin_effort_idx - pd.Timedelta(seconds=secondes - 1)
                fenetre_effort = df_clean.loc[debut_effort_idx:fin_effort_idx]
                fc_effort_moy = fenetre_effort["hr"].mean()
                fc_effort_max = fenetre_effort["hr"].max()
                resultats[f"FC_Moyenne_{label}"] = float(fc_effort_moy) if pd.notna(fc_effort_moy) else None
                resultats[f"FC_Max_{label}"] = float(fc_effort_max) if pd.notna(fc_effort_max) else None
            else:
                resultats[f"FC_Moyenne_{label}"] = None
                resultats[f"FC_Max_{label}"] = None
        else:
            resultats[f"PPR_{label}_Watts"] = None
            resultats[f"FC_Moyenne_{label}"] = None
            resultats[f"FC_Max_{label}"] = None

    pma_5min = resultats.get("PPR_5min_Watts")
    if pma_5min is not None and pma_5min > 0:
        resultats["VO2max_Estimee_ml_kg_min"] = (10.8 * pma_5min / poids_kg) + 7
    else:
        resultats["VO2max_Estimee_ml_kg_min"] = None

    pma_20min = resultats.get("PPR_20min_Watts")
    if pma_20min is not None and pma_20min > 0:
        resultats["FTP_Estimee"] = pma_20min * 0.95
        resultats["Niveau"] = resultats["FTP_Estimee"] / poids_kg
    else:
        resultats["FTP_Estimee"] = None
        resultats["Niveau"] = None

    return resultats


def supprimer_doublons_proches(df, seuil_secondes=60):
    """Supprime les doublons temporels proches en conservant la sortie la plus longue."""
    if df["Date"].isna().all() or len(df) < 2:
        return df, 0

    df_avec_date = df[df["Date"].notna()].sort_values(["Date", "Duree_sec"], ascending=[True, False]).copy()
    df_sans_date = df[df["Date"].isna()].copy()

    indices_a_garder = []
    derniere_date = None
    for idx, row in df_avec_date.iterrows():
        if derniere_date is None or (row["Date"] - derniere_date).total_seconds() > seuil_secondes:
            indices_a_garder.append(idx)
            derniere_date = row["Date"]

    nb_supprimes = len(df_avec_date) - len(indices_a_garder)
    df_propre = pd.concat([df_avec_date.loc[indices_a_garder], df_sans_date], ignore_index=True)
    return df_propre, nb_supprimes


def ajouter_ppr_glissant(df, fenetre_jours=90, poids_kg=80.0):
    """Calcule le Profil de Puissance Record glissant sur N jours pour suivre la forme réelle."""
    if df["Date"].isna().all():
        return df

    df_valide = df[df["Date"].notna()].sort_values("Date").copy()
    df_sans_date = df[df["Date"].isna()].copy()

    # Un index temporel unique est nécessaire pour rolling('90D')
    df_idx = df_valide.set_index("Date")
    labels_cles = ["5s", "1min", "5min", "20min", "60min"]
    for label in labels_cles:
        col_src = f"PPR_{label}_Watts"
        if col_src in df_idx.columns:
            df_idx[f"PPR_{fenetre_jours}j_{label}_Watts"] = (
                df_idx[col_src].rolling(f"{fenetre_jours}D", min_periods=1).max()
            )

    col_20m = f"PPR_{fenetre_jours}j_20min_Watts"
    if col_20m in df_idx.columns:
        df_idx[f"FTP_{fenetre_jours}j_Estimee"] = df_idx[col_20m] * 0.95
        df_idx[f"Niveau_{fenetre_jours}j"] = df_idx[f"FTP_{fenetre_jours}j_Estimee"] / poids_kg

    df_out = df_idx.reset_index()
    if not df_sans_date.empty:
        df_out = pd.concat([df_out, df_sans_date], ignore_index=True)
    return df_out


def traiter_dossier_athlete(
    chemin_dossier,
    poids_athlete=80.0,
    nom_export="historique_complet_athlete.csv",
    dedoublonner_sec=60,
    fenetre_ppr_jours=90,
):
    """Parcourt tous les CSV Golden Cheetah d'un dossier et génère le profil global enrichi."""
    dossier = Path(chemin_dossier)
    fichiers = sorted(dossier.glob("*.csv"))
    historique_sorties = []
    ignores = 0
    erreurs = 0

    print(f"Scan du dossier : {dossier.resolve()} ({len(fichiers)} fichiers)")

    for i, fichier in enumerate(fichiers, start=1):
        try:
            donnees = analyser_physiologie_complete(fichier, poids_kg=poids_athlete)
            if donnees:
                donnees["Fichier"] = fichier.name
                donnees["Date"] = extraire_date_fichier(fichier.name)
                historique_sorties.append(donnees)
            else:
                ignores += 1
        except Exception as e:
            erreurs += 1
            print(f"Erreur sur {fichier.name} : {e}")

        if i % 1000 == 0 or i == len(fichiers):
            print(f"Progression : {i}/{len(fichiers)} fichiers traités...")

    if not historique_sorties:
        print("Aucun fichier valide n'a pu être traité.")
        return None

    df_historique = pd.DataFrame(historique_sorties)
    df_historique, nb_doublons = supprimer_doublons_proches(df_historique, seuil_secondes=dedoublonner_sec)
    df_historique = ajouter_ppr_glissant(df_historique, fenetre_jours=fenetre_ppr_jours, poids_kg=poids_athlete)

    colonnes_debut = ["Date", "Fichier", "Duree_sec", "Distance_km", "Denivele_D_plus_m"]
    autres_colonnes = [col for col in df_historique.columns if col not in colonnes_debut]
    df_historique = df_historique[colonnes_debut + autres_colonnes]

    print("\n" + "=" * 55)
    print("PROFIL GLOBAL DE L'ATHLETE (RECORDS ABSOLUS)")
    print("=" * 55)
    print(f"Sorties valides : {len(df_historique)} (doublons retirés : {nb_doublons}, ignorés : {ignores}, erreurs : {erreurs})")

    if df_historique["Date"].notna().any():
        print(f"Période couverte : {df_historique['Date'].min().date()} -> {df_historique['Date'].max().date()}")

    print(f"Distance cumulée : {df_historique['Distance_km'].sum():.0f} km")
    print(f"D+ cumulé        : {df_historique['Denivele_D_plus_m'].sum():.0f} m")
    print(f"FC Max Absolue   : {df_historique['FC_Max_Absolue'].max():.0f} bpm")
    print(f"Meilleure VO2max : {df_historique['VO2max_Estimee_ml_kg_min'].max():.1f} ml/kg/min")
    print(f"Meilleure FTP    : {df_historique['FTP_Estimee'].max():.1f} W ({df_historique['Niveau'].max():.2f} W/kg)")

    print("\n--- PROFIL DE PUISSANCE RECORD (PPR) ABSOLU ---")
    for label in DUREES_PPR:
        col = f"PPR_{label}_Watts"
        if col in df_historique.columns and df_historique[col].notna().any():
            print(f"Record {label.ljust(5)} : {df_historique[col].max():.1f} W")

    df_historique.to_csv(nom_export, index=False, encoding="utf-8")
    print(f"\nBase de données exportée : {nom_export}")

    return df_historique


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyse d'un historique Golden Cheetah")
    parser.add_argument(
        "--dossier",
        default="./Data/029abbce-69c2-42fc-ad44-a85541cd98b4",
        help="Dossier contenant les exports CSV Golden Cheetah",
    )
    parser.add_argument("--poids", type=float, default=80.0, help="Poids du cycliste en kg")
    parser.add_argument("--output", default="historique_complet_athlete.csv", help="Fichier CSV de sortie")
    args = parser.parse_args()

    traiter_dossier_athlete(args.dossier, poids_athlete=args.poids, nom_export=args.output)
