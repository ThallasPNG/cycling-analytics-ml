import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ==========================================
# 1. CHARGEMENT DES DONNÉES
# ==========================================
nom_fichier = "cohorte_cyclistes_synthetiques_100k.csv"
print(f"⏳ Chargement de la base de données ({nom_fichier})...")
df = pd.read_csv(nom_fichier)

# ==========================================
# 2. DÉFINITION DU PROBLÈME (Features & Target)
# ==========================================
# Les "Features" (X) : Ce que l'IA a le droit de regarder
colonnes_entrees = ['PPR_5s', 'PPR_1min', 'PPR_5min', 'Poids_kg', 'Age']
X = df[colonnes_entrees]

# La "Target" (y) : Ce que l'IA doit deviner
y = df['FTP_Watts']

# ==========================================
# 3. SÉPARATION ENTRAÎNEMENT / TEST (80% / 20%)
# ==========================================
# On isole 20 000 cyclistes que l'IA ne verra jamais pendant son apprentissage
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 4. ENTRAÎNEMENT DU MODÈLE (Random Forest)
# ==========================================
print("\n🧠 Entraînement de l'Intelligence Artificielle en cours...")
print("Création de 100 arbres de décision... Cela peut prendre quelques secondes.")

# n_jobs=-1 permet d'utiliser tous les cœurs de ton processeur pour aller plus vite
modele_rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
modele_rf.fit(X_train, y_train)

# ==========================================
# 5. ÉVALUATION DES PERFORMANCES (Le Test)
# ==========================================
# On demande à l'IA de deviner la FTP des 20 000 cyclistes mis de côté
predictions = modele_rf.predict(X_test)

# On compare ses réponses avec la réalité
erreur_moyenne = mean_absolute_error(y_test, predictions)
precision_r2 = r2_score(y_test, predictions)

print("\n✅ --- RÉSULTATS DE L'EXAMEN ---")
print(f"Précision globale du modèle (R²) : {precision_r2 * 100:.1f} %")
print(f"Marge d'erreur moyenne (MAE)     : {erreur_moyenne:.1f} Watts")

# ==========================================
# 6. VISUALISATION 1 : L'IMPORTANCE DES VARIABLES
# ==========================================
# Qu'est-ce qui a le plus aidé l'IA à deviner la FTP ?
importances = modele_rf.feature_importances_
df_importance = pd.DataFrame({'Variable': colonnes_entrees, 'Importance': importances})
df_importance = df_importance.sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 5))
sns.barplot(data=df_importance, x='Importance', y='Variable', hue='Variable', palette='viridis', legend=False)
plt.title("Importance des données pour prédire la FTP", fontsize=14, fontweight='bold')
plt.xlabel("Poids dans la décision de l'IA (de 0 à 1)")
plt.ylabel("")
plt.tight_layout()
plt.show()

# ==========================================
# 7. VISUALISATION 2 : PRÉDICTIONS VS RÉALITÉ
# ==========================================
plt.figure(figsize=(8, 8))
# On trace les 20 000 prédictions sous forme de points translucides
plt.scatter(y_test, predictions, alpha=0.1, color='#3498db', s=15, label='Cyclistes testés')

# On trace la ligne rouge de "Prédiction Parfaite" (Si Prédite = Réelle)
plt.plot([y.min(), y.max()], [y.min(), y.max()], color='#e74c3c', linewidth=2, label="Prédiction Parfaite (100%)")

plt.title("Performance de l'IA : FTP Réelle vs FTP Prédite", fontsize=14, fontweight='bold')
plt.xlabel("Vraie FTP (Watts)")
plt.ylabel("FTP estimée par l'IA (Watts)")
plt.legend()
plt.tight_layout()
plt.show()