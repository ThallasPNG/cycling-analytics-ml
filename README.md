# CyclIA — Analyse de Performance & Profilage Cycliste par IA

**CyclIA** est un projet Python d'analyse physiologique et de Data Science appliqué au cyclisme. Il combine :
1. **Un pipeline d'analyse de données réelles (Golden Cheetah)** : extraction de séries temporelles seconde par seconde, calcul du Profil de Puissance Record (PPR), charge d'entraînement (**TSS, CTL, ATL, TSB**) et efficience aérobie.
2. **Un laboratoire de modélisation IA** : génération d'une cohorte synthétique de 100 000 cyclistes (modèle physiologique de Monod-Scherrer à 3 paramètres), segmentation en 5 profils (**K-Means + PCA**) et estimation de FTP (**Random Forest**).
3. **Un dashboard interactif Streamlit** pour explorer les saisons, la charge et projeter un athlète réel dans les clusters IA.

---

## Aperçu visuel

### Suivi de Charge (Performance Management Chart) & Efficience Aérobie
![Suivi de Charge PMC](assets/pmc_suivi.png)

### Progression du Profil de Puissance Record (PPR) par saison
![PPR par saison](assets/ppr_saisons.png)

### Profilage physiologique par IA (K-Means — 5 spécialités)
![Profils K-Means](assets/kmeans_profils.png)

---

## Architecture du projet

| Fichier | Rôle |
| --- | --- |
| `Historique_Athlète.py` | Parse les exports CSV Golden Cheetah (`secs, km, power, hr, cad, alt`), dédoublonne les sorties, calcule le D+, la Puissance Normalisée (NP), l'Efficience Aérobie (EF) et le **PPR glissant sur 90 jours**. |
| `Suivi_Performance.py` | Calcule la charge quotidienne (**TSS, CTL, ATL, TSB**), affiche le bilan annuel par saison et génère les graphiques PMC & PPR. |
| `VirtualCohort.py` | Génère une cohorte synthétique de 100 000 cyclistes via le modèle de **Monod-Scherrer** (`CP`, `W'`, `Pmax`, `Tau`). |
| `CohortViz.py` | Visualise les courbes PPR médianes par niveau (`N1` à `N5`). |
| `KMeansClass.py` | Entraîne un clustering **K-Means** (5 spécialités : *Sprinteur, Puncheur, Polyvalent, Rouleur/Diésel, Grimpeur*) avec projection PCA. |
| `ML_FTP.py` | Entraîne un `RandomForestRegressor` pour estimer la FTP à partir des efforts courts/moyens, du poids et de l'âge. |
| `app.py` | Dashboard interactif **Streamlit + Plotly** regroupant le PMC, le PPR et la projection de l'athlète réel dans les clusters K-Means. |

---

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

### 1. Analyser un dossier d'exports Golden Cheetah
```bash
python Historique_Athlète.py --dossier ./Data/mon_athlete --poids 80
```
Génère `historique_complet_athlete.csv` avec toutes les métriques de sorties et le PPR glissant sur 90 jours.

### 2. Lancer le suivi de performance (PMC + bilan annuel)
```bash
python Suivi_Performance.py
```

### 3. Lancer le dashboard interactif Streamlit
```bash
streamlit run app.py
```

### 4. Générer la cohorte synthétique et entraîner les modèles IA
```bash
python VirtualCohort.py
python KMeansClass.py
python ML_FTP.py
```
