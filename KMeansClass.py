import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. CHARGEMENT DES DONNÉES
# ==========================================
nom_fichier = "cohorte_cyclistes_synthetiques_100k.csv"
print(f"⏳ Chargement du fichier {nom_fichier}...")
try:
    df = pd.read_csv(nom_fichier)
except FileNotFoundError:
    print(f"❌ Erreur : Le fichier {nom_fichier} est introuvable.")
    exit()

# ==========================================
# 2. FEATURE ENGINEERING (Relatif + Endurance)
# ==========================================
df['Ratio_Sprint_5s'] = df['PPR_5s'] / df['PPR_20min']
df['Ratio_Lactique_1m'] = df['PPR_1min'] / df['PPR_20min']
df['Ratio_PMA_5m'] = df['PPR_5min'] / df['PPR_20min']
df['Ratio_Endurance_60m'] = df['PPR_60min'] / df['PPR_20min'] # L'ajout de l'endurance

# On ajoute le poids pour que l'IA comprenne la gravité !
features_cibles = ['Ratio_Sprint_5s', 'Ratio_Lactique_1m', 'Ratio_PMA_5m', 'Ratio_Endurance_60m', 'Poids_kg']
X = df[features_cibles]

# ==========================================
# 3. STANDARDISATION DES DONNÉES
# ==========================================
# Indispensable car on mélange des Ratios (~1 à 6) avec des Poids (~60 à 80kg)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# 4. ENTRAÎNEMENT DU MODÈLE K-MEANS (5 Profils)
# ==========================================
print("🧠 Entraînement de l'IA (K-Means - 5 Clusters)...")
modele_kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['Cluster'] = modele_kmeans.fit_predict(X_scaled)

# ==========================================
# 5. INTERPRÉTATION ET NOMMAGE DES CLUSTERS
# ==========================================
profils_moyens = df.groupby('Cluster')[features_cibles].mean()

# Tri par capacité de sprint (du moins explosif au plus explosif)
clusters_tries = profils_moyens.sort_values(by='Ratio_Sprint_5s')
noms_profils = {}

# --- A. Les Endurants (Les 2 plus faibles en sprint) ---
endurant_1, endurant_2 = clusters_tries.index[0], clusters_tries.index[1]
# On les départage par le Poids
if profils_moyens.loc[endurant_1, 'Poids_kg'] > profils_moyens.loc[endurant_2, 'Poids_kg']:
    noms_profils[endurant_1] = "Rouleur / Diésel"
    noms_profils[endurant_2] = "Grimpeur"
else:
    noms_profils[endurant_2] = "Rouleur / Diésel"
    noms_profils[endurant_1] = "Grimpeur"

# --- B. Le plus explosif (Le dernier de la liste triée) ---
noms_profils[clusters_tries.index[-1]] = "Sprinteur"

# --- C. Les Intermédiaires ---
milieu_1, milieu_2 = clusters_tries.index[2], clusters_tries.index[3]
# On les départage sur l'effort lactique (1 minute)
if profils_moyens.loc[milieu_1, 'Ratio_Lactique_1m'] > profils_moyens.loc[milieu_2, 'Ratio_Lactique_1m']:
    noms_profils[milieu_1] = "Puncheur"
    noms_profils[milieu_2] = "Polyvalent"
else:
    noms_profils[milieu_2] = "Puncheur"
    noms_profils[milieu_1] = "Polyvalent"

df['Specialite_IA'] = df['Cluster'].map(noms_profils)

print("\n✅ --- RÉPARTITION DES SPÉCIALITÉS (5 CLUSTERS) ---")
print(df['Specialite_IA'].value_counts())

# ==========================================
# 6. VISUALISATION DES RÉSULTATS
# ==========================================
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

couleurs = {
    "Sprinteur": "#e74c3c",       # Rouge
    "Puncheur": "#e67e22",        # Orange
    "Polyvalent": "#3498db",      # Bleu
    "Rouleur / Diésel": "#2ecc71",# Vert
    "Grimpeur": "#9b59b6"         # Violet
}

# Pour le graphique, on exclut le poids (sinon l'échelle visuelle est cassée)
features_visuelles = ['Ratio_Sprint_5s', 'Ratio_Lactique_1m', 'Ratio_PMA_5m', 'Ratio_Endurance_60m']
profils_a_tracer = profils_moyens[features_visuelles].rename(index=noms_profils).T

for specialite in profils_a_tracer.columns:
    plt.plot(
        features_visuelles,
        profils_a_tracer[specialite],
        marker='o',
        linewidth=2.5,
        label=specialite,
        color=couleurs.get(specialite, '#95a5a6')
    )

plt.title('Profils Physiologiques Identifiés par l\'IA (K-Means - 5D)', fontsize=16, fontweight='bold', pad=20)
plt.ylabel('Multiple de la puissance au seuil (x FTP)', fontsize=12)
plt.xlabel('Durée de l\'effort', fontsize=12)
plt.xticks(range(4), ['5 sec\n(Sprint)', '1 min\n(Lactique)', '5 min\n(PMA)', '60 min\n(Aérobie)'])
plt.legend(title="Classification IA", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# Affichage des poids moyens pour valider notre IA
print("\n--- POIDS MOYENS PAR CATÉGORIE ---")
print(df.groupby('Specialite_IA')['Poids_kg'].mean().round(1))

from sklearn.decomposition import PCA

# ==========================================
# 7. VISUALISATIONS AVANCÉES DU CLUSTERING
# ==========================================

# --- GRAPHIQUE A : La Carte des Clusters (Nuage de points PCA) ---
print("📊 Génération de la projection PCA...")

# 1. On "écrase" nos 5 dimensions (X_scaled) en 2 axes principaux
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# 2. On ajoute ces coordonnées 2D au DataFrame
df['Axe_X'] = X_pca[:, 0]
df['Axe_Y'] = X_pca[:, 1]

# 3. On extrait un échantillon (5000 coureurs) pour que le graphique soit lisible
# (Afficher 100 000 points ferait juste une grosse tache illisible)
df_sample = df.sample(n=5000, random_state=42)

plt.figure(figsize=(12, 8))
sns.scatterplot(
    data=df_sample,
    x='Axe_X',
    y='Axe_Y',
    hue='Specialite_IA',
    palette=couleurs,
    alpha=0.7,
    s=40,
    edgecolor='w',
    linewidth=0.5
)
plt.title('Carte des Profils Cyclistes (Projection PCA en 2D)', fontsize=16, fontweight='bold', pad=15)
plt.xlabel(f'Composante Principale 1 ({pca.explained_variance_ratio_[0]*100:.1f}% de l\'information)')
plt.ylabel(f'Composante Principale 2 ({pca.explained_variance_ratio_[1]*100:.1f}% de l\'information)')
plt.legend(title="Classification K-Means", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# --- GRAPHIQUE B : L'Anatomie des Clusters (Boxplots) ---
print("📊 Génération des distributions par Boxplot...")

# On crée une figure avec deux graphiques côte à côte
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Graphique 1 : La distribution du Poids
sns.boxplot(data=df, x='Specialite_IA', y='Poids_kg', hue='Specialite_IA', palette=couleurs, legend=False, ax=axes[0])
axes[0].set_title('Répartition du Poids par Spécialité', fontweight='bold')
axes[0].tick_params(axis='x', rotation=45)
axes[0].set_ylabel('Poids (kg)')
axes[0].set_xlabel('')

# Graphique 2 : La distribution de l'Explosivité
sns.boxplot(data=df, x='Specialite_IA', y='Ratio_Sprint_5s', hue='Specialite_IA', palette=couleurs, legend=False, ax=axes[1])
axes[1].set_title('Capacité de Sprint (Multiple de FTP) par Spécialité', fontweight='bold')
axes[1].tick_params(axis='x', rotation=45)
axes[1].set_ylabel('Ratio Sprint 5s / FTP 20min')
axes[1].set_xlabel('')

plt.tight_layout()
plt.show()