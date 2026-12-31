import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 1. Chargement des données
nom_fichier = "cohorte_cyclistes_synthetiques_100k.csv"
print(f"Chargement du fichier {nom_fichier}...")
df = pd.read_csv(nom_fichier)

# 2. Préparation des données pour le graphique
# Liste des durées en secondes (notre axe X)
temps_secondes = [1, 5, 15, 30, 60, 120, 300, 600, 1200, 3600]

# Noms des colonnes correspondantes dans le CSV
colonnes_ppr = ['PPR_1s', 'PPR_5s', 'PPR_15s', 'PPR_30s', 'PPR_1min',
                'PPR_2min', 'PPR_5min', 'PPR_10min', 'PPR_20min', 'PPR_60min']

# Calcul de la puissance moyenne pour chaque niveau (N1 à N5)
# On utilise la médiane pour éviter que les valeurs extrêmes ne faussent la courbe
ppr_par_niveau = df.groupby('Niveau', observed=False)[colonnes_ppr].median()

# 3. Configuration du graphique (Style Seaborn pour un rendu moderne)
sns.set_theme(style="whitegrid")
plt.figure(figsize=(12, 7))

# Couleurs pour les 5 niveaux
couleurs = {'N1': '#2ecc71', 'N2': '#3498db', 'N3': '#f1c40f', 'N4': '#e67e22', 'N5': '#e74c3c'}

# 4. Tracé des courbes
for niveau in ['N1', 'N2', 'N3', 'N4', 'N5']:
    if niveau in ppr_par_niveau.index:
        puissances = ppr_par_niveau.loc[niveau].values
        plt.plot(temps_secondes, puissances, marker='o', linewidth=2.5,
                 label=f'Niveau {niveau}', color=couleurs[niveau])

# 5. Formatage de l'échelle Logarithmique (Le secret d'une belle courbe cycliste)
plt.xscale('log')

# Personnalisation des étiquettes de l'axe X pour qu'elles soient lisibles
etiquettes_temps = ['1s', '5s', '15s', '30s', '1m', '2m', '5m', '10m', '20m', '60m']
plt.xticks(temps_secondes, etiquettes_temps)

# 6. Titres et Légendes
plt.title('Profil de Puissance Record (PPR) Médian par Niveau', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Durée de l\'effort (Échelle Logarithmique)', fontsize=12)
plt.ylabel('Puissance Absolue (Watts)', fontsize=12)
plt.legend(title='Catégorie (W/kg)', fontsize=11, title_fontsize=12)

# Afficher la grille mineure pour faciliter la lecture des durées intermédiaires
plt.grid(True, which="both", ls="--", alpha=0.5)

# Affichage
plt.tight_layout()
plt.show()