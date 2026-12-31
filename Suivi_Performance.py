import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def charger_historique(chemin_csv):
    """Charge l'historique enrichi des sorties et prépare les colonnes temporelles."""
    df = pd.read_csv(chemin_csv)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df[df["Date"].notna()].sort_values("Date").copy()
    df["Jour"] = df["Date"].dt.floor("D")
    df["Annee"] = df["Date"].dt.year
    return df


def calculer_tss_sorties(df):
    """Calcule le facteur d'intensité (IF) et le TSS de chaque sortie."""
    df = df.copy()

    # FTP de référence : on utilise la FTP glissante sur 90j, avec un plancher réaliste
    # pour éviter les distorsions sur les tout premiers jours d'historique.
    ftp_ref = df["FTP_90j_Estimee"].ffill().bfill()
    ftp_ref = ftp_ref.clip(lower=150.0)

    np_valide = df["Puissance_Normalisee_NP"].fillna(df["Puissance_Moyenne_W"]).fillna(0.0)
    duree_sec = df["Duree_sec"].fillna(0.0)

    df["IF"] = (np_valide / ftp_ref).clip(upper=1.5)
    df["TSS"] = (duree_sec * np_valide * df["IF"]) / (ftp_ref * 3600.0) * 100.0
    df.loc[(duree_sec <= 0) | (np_valide <= 0), "TSS"] = 0.0
    return df


def calculer_pmc_quotidien(df, ctl_tau=42, atl_tau=7):
    """Agrège le TSS par jour calendaire et calcule CTL (forme), ATL (fatigue) et TSB (fraîcheur)."""
    tss_jour = df.groupby("Jour")["TSS"].sum()
    ftp_jour = df.groupby("Jour")["FTP_90j_Estimee"].last()
    ef_jour = df.groupby("Jour")["Efficience_Aerobie_EF"].mean()

    calendrier = pd.date_range(df["Jour"].min(), df["Jour"].max(), freq="D")
    pmc = pd.DataFrame(index=calendrier)
    pmc.index.name = "Date"
    pmc["TSS"] = tss_jour.reindex(calendrier, fill_value=0.0)
    pmc["FTP_90j"] = ftp_jour.reindex(calendrier).ffill()
    pmc["EF_moy"] = ef_jour.reindex(calendrier)
    pmc["EF_30j"] = pmc["EF_moy"].rolling(window=30, min_periods=3).mean()

    ctl = np.zeros(len(pmc))
    atl = np.zeros(len(pmc))
    tsb = np.zeros(len(pmc))
    tss_vals = pmc["TSS"].values

    for i in range(len(pmc)):
        prev_ctl = ctl[i - 1] if i > 0 else 0.0
        prev_atl = atl[i - 1] if i > 0 else 0.0
        tsb[i] = prev_ctl - prev_atl
        ctl[i] = prev_ctl + (tss_vals[i] - prev_ctl) / ctl_tau
        atl[i] = prev_atl + (tss_vals[i] - prev_atl) / atl_tau

    pmc["CTL"] = ctl
    pmc["ATL"] = atl
    pmc["TSB"] = tsb
    return pmc.reset_index()


def afficher_bilan_annuel(df, pmc):
    """Affiche un tableau récapitulatif des métriques clés par saison."""
    pmc_annuel = pmc.copy()
    pmc_annuel["Annee"] = pmc_annuel["Date"].dt.year

    bilan_sorties = df.groupby("Annee").agg(
        Sorties=("Fichier", "count"),
        Heures=("Duree_sec", lambda s: s.sum() / 3600.0),
        Distance_km=("Distance_km", "sum"),
        D_plus_m=("Denivele_D_plus_m", "sum"),
        TSS_total=("TSS", "sum"),
        FTP_max_90j=("FTP_90j_Estimee", "max"),
        PPR_5min=("PPR_5min_Watts", "max"),
        PPR_20min=("PPR_20min_Watts", "max"),
        EF_moy=("Efficience_Aerobie_EF", "mean"),
    )
    bilan_pmc = pmc_annuel.groupby("Annee").agg(CTL_max=("CTL", "max"), CTL_moy=("CTL", "mean"))
    bilan = bilan_sorties.join(bilan_pmc)

    print("\n" + "=" * 95)
    print("BILAN ANNUEL DE PERFORMANCE ET DE CHARGE")
    print("=" * 95)
    bilan_affichage = bilan.copy()
    bilan_affichage["Heures"] = bilan_affichage["Heures"].round(0).astype(int)
    bilan_affichage["Distance_km"] = bilan_affichage["Distance_km"].round(0).astype(int)
    bilan_affichage["D_plus_m"] = bilan_affichage["D_plus_m"].round(0).astype(int)
    bilan_affichage["TSS_total"] = bilan_affichage["TSS_total"].round(0).astype(int)
    bilan_affichage["FTP_max_90j"] = bilan_affichage["FTP_max_90j"].round(1)
    bilan_affichage["PPR_5min"] = bilan_affichage["PPR_5min"].round(0)
    bilan_affichage["PPR_20min"] = bilan_affichage["PPR_20min"].round(0)
    bilan_affichage["EF_moy"] = bilan_affichage["EF_moy"].round(2)
    bilan_affichage["CTL_max"] = bilan_affichage["CTL_max"].round(1)
    bilan_affichage["CTL_moy"] = bilan_affichage["CTL_moy"].round(1)
    print(bilan_affichage.to_string())
    return bilan


def tracer_tableaux_de_bord(df, pmc, save_dir=None):
    """Génère les graphiques de suivi de charge (PMC), forme et progression PPR par saison."""
    sns.set_theme(style="whitegrid")

    # Figure 1 : PMC (CTL/ATL/TSB) + Progression FTP & Efficience Aérobie
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    axes[0].plot(pmc["Date"], pmc["CTL"], label="CTL (Forme chronique 42j)", color="#2980b9", linewidth=2)
    axes[0].plot(pmc["Date"], pmc["ATL"], label="ATL (Fatigue aiguë 7j)", color="#e67e22", linewidth=1.2, alpha=0.8)
    axes[0].fill_between(
        pmc["Date"], 0, pmc["TSB"], where=(pmc["TSB"] >= 0), color="#2ecc71", alpha=0.3, label="TSB >= 0 (Fraîcheur)"
    )
    axes[0].fill_between(
        pmc["Date"], 0, pmc["TSB"], where=(pmc["TSB"] < 0), color="#e74c3c", alpha=0.25, label="TSB < 0 (Surcharge)"
    )
    axes[0].axhline(0, color="black", linewidth=0.8, alpha=0.5)
    axes[0].set_title("Suivi de Charge d'Entraînement (Performance Management Chart)", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("Charge (TSS / jour)")
    axes[0].legend(loc="upper left", ncol=2)

    ax_ef = axes[1].twinx()
    l1 = axes[1].plot(pmc["Date"], pmc["FTP_90j"], label="FTP estimée (PPR 90j)", color="#8e44ad", linewidth=2)
    l2 = ax_ef.plot(pmc["Date"], pmc["EF_30j"], label="Efficience Aérobie (EF moy 30j)", color="#16a085", linewidth=1.8)
    axes[1].set_title("Évolution Physiologique : FTP (90j) & Efficience Aérobie (NP / FC)", fontsize=14, fontweight="bold")
    axes[1].set_ylabel("FTP estimée (Watts)", color="#8e44ad")
    ax_ef.set_ylabel("Efficience Aérobie (W / bpm)", color="#16a085")
    axes[1].set_xlabel("Date")

    lignes = l1 + l2
    labels = [l.get_label() for l in lignes]
    axes[1].legend(lignes, labels, loc="upper left")

    plt.tight_layout()

    # Figure 2 : Volume annuel & PPR par saison
    fig2, axes2 = plt.subplots(1, 2, figsize=(15, 6))

    vol_annuel = df.groupby("Annee")["Distance_km"].sum().reset_index()
    sns.barplot(data=vol_annuel, x="Annee", y="Distance_km", hue="Annee", palette="Blues_d", legend=False, ax=axes2[0])
    axes2[0].set_title("Distance Totale par Saison", fontsize=13, fontweight="bold")
    axes2[0].set_ylabel("Distance (km)")
    axes2[0].set_xlabel("Saison")

    durees_sec = [5, 60, 300, 1200, 3600]
    cols_ppr = ["PPR_5s_Watts", "PPR_1min_Watts", "PPR_5min_Watts", "PPR_20min_Watts", "PPR_60min_Watts"]
    labels_ppr = ["5s", "1m", "5m", "20m", "60m"]
    ppr_annuel = df.groupby("Annee")[cols_ppr].max()

    for annee, row in ppr_annuel.iterrows():
        if row.notna().all():
            axes2[1].plot(durees_sec, row.values, marker="o", linewidth=2, label=str(annee))

    axes2[1].set_xscale("log")
    axes2[1].set_xticks(durees_sec, labels_ppr)
    axes2[1].set_title("Profil de Puissance Record (PPR) par Saison", fontsize=13, fontweight="bold")
    axes2[1].set_xlabel("Durée de l'effort (échelle log)")
    axes2[1].set_ylabel("Puissance Record (Watts)")
    axes2[1].legend(title="Saison")
    axes2[1].grid(True, which="both", ls="--", alpha=0.5)

    plt.tight_layout()

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        fig.savefig(os.path.join(save_dir, "pmc_suivi.png"), dpi=150, bbox_inches="tight")
        fig2.savefig(os.path.join(save_dir, "ppr_saisons.png"), dpi=150, bbox_inches="tight")
        print(f"Graphiques sauvegardés dans : {save_dir}/")

    if os.environ.get("MPLBACKEND", "").lower() != "agg" and not save_dir:
        plt.show()
    else:
        plt.close("all")


def main():
    parser = argparse.ArgumentParser(description="Analyse et suivi de performance cycliste (PMC + PPR)")
    parser.add_argument("--input", default="historique_complet_athlete.csv", help="CSV historique enrichi")
    parser.add_argument("--export-pmc", default="suivi_quotidien_pmc.csv", help="CSV quotidien CTL/ATL/TSB")
    parser.add_argument("--save-dir", default=None, help="Dossier où sauvegarder les graphiques PNG")
    args = parser.parse_args()

    df = charger_historique(args.input)
    df = calculer_tss_sorties(df)
    pmc = calculer_pmc_quotidien(df)

    afficher_bilan_annuel(df, pmc)

    pmc.to_csv(args.export_pmc, index=False, encoding="utf-8")
    print(f"\nSuivi quotidien exporté : {args.export_pmc} ({len(pmc)} jours)")

    tracer_tableaux_de_bord(df, pmc, save_dir=args.save_dir)


if __name__ == "__main__":
    main()
