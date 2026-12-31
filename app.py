import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import streamlit as st

from Suivi_Performance import calculer_pmc_quotidien, calculer_tss_sorties
from VirtualCohort import generer_cohorte_et_ppr

st.set_page_config(page_title="CyclIA — Performance & Profilage", page_icon="🚴", layout="wide")


@st.cache_data
def charger_donnees_athlete(chemin="historique_complet_athlete.csv"):
    df = pd.read_csv(chemin)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df[df["Date"].notna()].sort_values("Date").copy()
    df["Jour"] = df["Date"].dt.floor("D")
    df["Annee"] = df["Date"].dt.year
    df = calculer_tss_sorties(df)
    pmc = calculer_pmc_quotidien(df)
    return df, pmc


@st.cache_resource
def entrainer_modele_kmeans():
    if os.path.exists("cohorte_cyclistes_synthetiques_100k.csv"):
        df_coh = pd.read_csv("cohorte_cyclistes_synthetiques_100k.csv")
    else:
        df_coh = generer_cohorte_et_ppr(10000)

    df_coh["Ratio_Sprint_5s"] = df_coh["PPR_5s"] / df_coh["PPR_20min"]
    df_coh["Ratio_Lactique_1m"] = df_coh["PPR_1min"] / df_coh["PPR_20min"]
    df_coh["Ratio_PMA_5m"] = df_coh["PPR_5min"] / df_coh["PPR_20min"]
    df_coh["Ratio_Endurance_60m"] = df_coh["PPR_60min"] / df_coh["PPR_20min"]

    features = ["Ratio_Sprint_5s", "Ratio_Lactique_1m", "Ratio_PMA_5m", "Ratio_Endurance_60m", "Poids_kg"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_coh[features])

    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    df_coh["Cluster"] = kmeans.fit_predict(X_scaled)

    profils = df_coh.groupby("Cluster")[features].mean()
    tries = profils.sort_values(by="Ratio_Sprint_5s")
    noms = {}

    e1, e2 = tries.index[0], tries.index[1]
    if profils.loc[e1, "Poids_kg"] > profils.loc[e2, "Poids_kg"]:
        noms[e1], noms[e2] = "Rouleur / Diésel", "Grimpeur"
    else:
        noms[e2], noms[e1] = "Rouleur / Diésel", "Grimpeur"

    noms[tries.index[-1]] = "Sprinteur"

    m1, m2 = tries.index[2], tries.index[3]
    if profils.loc[m1, "Ratio_Lactique_1m"] > profils.loc[m2, "Ratio_Lactique_1m"]:
        noms[m1], noms[m2] = "Puncheur", "Polyvalent"
    else:
        noms[m2], noms[m1] = "Puncheur", "Polyvalent"

    df_coh["Specialite_IA"] = df_coh["Cluster"].map(noms)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    df_coh["PCA_1"] = X_pca[:, 0]
    df_coh["PCA_2"] = X_pca[:, 1]

    return df_coh.sample(n=min(3000, len(df_coh)), random_state=42), scaler, kmeans, pca, noms, features


st.title("🚴 CyclIA — Analyse de Performance & Profilage Cycliste")
st.caption("Suivi longitudinal Golden Cheetah (PMC, PPR, Efficience) & Classification IA (Monod-Scherrer + K-Means)")

with st.sidebar:
    st.header("Paramètres")
    poids_athlete = st.slider("Poids de l'athlète (kg)", min_value=50, max_value=110, value=80)
    fichier_upload = st.file_uploader("Charger un historique CSV (optionnel)", type=["csv"])

chemin_source = fichier_upload if fichier_upload is not None else "historique_complet_athlete.csv"
if fichier_upload is None and not os.path.exists("historique_complet_athlete.csv"):
    st.warning(
        "Aucun fichier `historique_complet_athlete.csv` trouvé. "
        "Exécute `python Historique_Athlète.py` ou charge un CSV dans la barre latérale."
    )
    st.stop()

df, pmc = charger_donnees_athlete(chemin_source)

annees = sorted(df["Annee"].unique())
with st.sidebar:
    annees_sel = st.multiselect("Saisons affichées", options=annees, default=annees)

df_filtre = df[df["Annee"].isin(annees_sel)] if annees_sel else df
pmc_filtre = pmc[pmc["Date"].dt.year.isin(annees_sel)] if annees_sel else pmc

# KPI principaux
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Sorties", f"{len(df_filtre):,}".replace(",", " "))
c2.metric("Distance totale", f"{df_filtre['Distance_km'].sum():,.0f} km".replace(",", " "))
c3.metric("D+ cumulé", f"{df_filtre['Denivele_D_plus_m'].sum():,.0f} m".replace(",", " "))
c4.metric("CTL Max", f"{pmc_filtre['CTL'].max():.1f}")
ftp_max = df_filtre["FTP_90j_Estimee"].max()
c5.metric("Meilleure FTP (90j)", f"{ftp_max:.0f} W ({ftp_max / poids_athlete:.2f} W/kg)")

tab1, tab2, tab3 = st.tabs(["📈 Charge d'entraînement (PMC)", "⚡ Progression & PPR", "🧠 Profilage IA (K-Means)"])

with tab1:
    fig_pmc = make_subplots(specs=[[{"secondary_y": True}]])
    fig_pmc.add_trace(
        go.Scatter(x=pmc_filtre["Date"], y=pmc_filtre["CTL"], name="CTL (Forme 42j)", line=dict(color="#2980b9", width=2.5))
    )
    fig_pmc.add_trace(
        go.Scatter(x=pmc_filtre["Date"], y=pmc_filtre["ATL"], name="ATL (Fatigue 7j)", line=dict(color="#e67e22", width=1.5))
    )
    fig_pmc.add_trace(
        go.Scatter(
            x=pmc_filtre["Date"],
            y=pmc_filtre["TSB"],
            name="TSB (Fraîcheur)",
            fill="tozeroy",
            line=dict(color="#2ecc71", width=1),
            opacity=0.35,
        ),
        secondary_y=True,
    )
    fig_pmc.update_layout(
        title="Performance Management Chart (CTL / ATL / TSB)",
        height=460,
        hovermode="x unified",
        yaxis_title="Charge (CTL / ATL)",
        yaxis2_title="Fraîcheur (TSB)",
    )
    st.plotly_chart(fig_pmc, width="stretch")

    bilan = (
        df_filtre.groupby("Annee")
        .agg(
            Sorties=("Fichier", "count"),
            Heures=("Duree_sec", lambda s: round(s.sum() / 3600.0, 0)),
            Distance_km=("Distance_km", lambda s: round(s.sum(), 0)),
            D_plus_m=("Denivele_D_plus_m", lambda s: round(s.sum(), 0)),
            TSS_total=("TSS", lambda s: round(s.sum(), 0)),
            FTP_max_90j=("FTP_90j_Estimee", lambda s: round(s.max(), 1)),
            EF_moy=("Efficience_Aerobie_EF", lambda s: round(s.mean(), 2)),
        )
        .reset_index()
    )
    st.subheader("Bilan par saison")
    st.dataframe(bilan, width="stretch", hide_index=True)

with tab2:
    col_g1, col_g2 = st.columns(2)

    with col_g1:
        fig_phys = make_subplots(specs=[[{"secondary_y": True}]])
        fig_phys.add_trace(
            go.Scatter(x=pmc_filtre["Date"], y=pmc_filtre["FTP_90j"], name="FTP 90j (W)", line=dict(color="#8e44ad", width=2.2))
        )
        fig_phys.add_trace(
            go.Scatter(x=pmc_filtre["Date"], y=pmc_filtre["EF_30j"], name="Efficience Aérobie (30j)", line=dict(color="#16a085", width=2)),
            secondary_y=True,
        )
        fig_phys.update_layout(title="FTP estimée (90j) vs Efficience Aérobie", height=420, hovermode="x unified")
        st.plotly_chart(fig_phys, width="stretch")

    with col_g2:
        durees_sec = [5, 60, 300, 1200, 3600]
        labels_ppr = ["5s", "1m", "5m", "20m", "60m"]
        cols_ppr = ["PPR_5s_Watts", "PPR_1min_Watts", "PPR_5min_Watts", "PPR_20min_Watts", "PPR_60min_Watts"]
        ppr_saison = df_filtre.groupby("Annee")[cols_ppr].max()

        fig_ppr = go.Figure()
        for annee, row in ppr_saison.iterrows():
            if row.notna().all():
                fig_ppr.add_trace(
                    go.Scatter(x=durees_sec, y=row.values, mode="lines+markers", name=str(annee))
                )
        fig_ppr.update_xaxes(type="log", tickvals=durees_sec, ticktext=labels_ppr, title="Durée de l'effort (échelle log)")
        fig_ppr.update_yaxes(title="Puissance Record (W)")
        fig_ppr.update_layout(title="Profil de Puissance Record (PPR) par saison", height=420)
        st.plotly_chart(fig_ppr, width="stretch")

with tab3:
    df_coh_sample, scaler, kmeans, pca, noms_clusters, features = entrainer_modele_kmeans()

    # Projection des meilleures saisons de l'athlète réel dans les clusters K-Means
    ppr_reel = df_filtre.groupby("Annee")[
        ["PPR_5s_Watts", "PPR_1min_Watts", "PPR_5min_Watts", "PPR_20min_Watts", "PPR_60min_Watts"]
    ].max().dropna()

    ppr_reel["Ratio_Sprint_5s"] = ppr_reel["PPR_5s_Watts"] / ppr_reel["PPR_20min_Watts"]
    ppr_reel["Ratio_Lactique_1m"] = ppr_reel["PPR_1min_Watts"] / ppr_reel["PPR_20min_Watts"]
    ppr_reel["Ratio_PMA_5m"] = ppr_reel["PPR_5min_Watts"] / ppr_reel["PPR_20min_Watts"]
    ppr_reel["Ratio_Endurance_60m"] = ppr_reel["PPR_60min_Watts"] / ppr_reel["PPR_20min_Watts"]
    ppr_reel["Poids_kg"] = poids_athlete

    X_reel_scaled = scaler.transform(ppr_reel[features])
    ppr_reel["Specialite_Predite"] = pd.Series(kmeans.predict(X_reel_scaled), index=ppr_reel.index).map(noms_clusters)
    pca_reel = pca.transform(X_reel_scaled)
    ppr_reel["PCA_1"] = pca_reel[:, 0]
    ppr_reel["PCA_2"] = pca_reel[:, 1]

    st.subheader("Classification de l'athlète réel par saison (projection sur K-Means)")
    st.dataframe(
        ppr_reel[["Specialite_Predite", "Ratio_Sprint_5s", "Ratio_Lactique_1m", "Ratio_PMA_5m", "Ratio_Endurance_60m"]]
        .round(2)
        .reset_index(),
        width="stretch",
        hide_index=True,
    )

    fig_pca = px.scatter(
        df_coh_sample,
        x="PCA_1",
        y="PCA_2",
        color="Specialite_IA",
        opacity=0.45,
        title="Carte des profils cyclistes (PCA 2D) & position de l'athlète réel",
        height=500,
    )
    fig_pca.add_trace(
        go.Scatter(
            x=ppr_reel["PCA_1"],
            y=ppr_reel["PCA_2"],
            mode="markers+text",
            text=[str(a) for a in ppr_reel.index],
            textposition="top center",
            marker=dict(size=12, color="black", symbol="diamond"),
            name="Athlète réel",
        )
    )
    st.plotly_chart(fig_pca, width="stretch")
