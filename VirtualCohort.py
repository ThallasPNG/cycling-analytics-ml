import pandas as pd
import numpy as np


def generer_cohorte_et_ppr(taille_totale=100000):
    np.random.seed(42)

    # 1. RÉPARTITION DÉMOGRAPHIQUE EXACTE
    n_grp1 = int(taille_totale * 0.60)  # Sous 2.8 W/kg
    n_grp2 = int(taille_totale * 0.30)  # 2.8 à 4.0 W/kg
    n_grp3 = int(taille_totale * 0.099)  # 4.0 à 5.5 W/kg
    n_grp4 = taille_totale - n_grp1 - n_grp2 - n_grp3  # > 5.5 W/kg

    age_1, poids_1, ftp_1 = np.random.normal(42, 10, n_grp1), np.random.normal(78, 10, n_grp1), np.random.normal(2.2,
                                                                                                                 0.3,
                                                                                                                 n_grp1)
    age_2, poids_2, ftp_2 = np.random.normal(37, 8, n_grp2), np.random.normal(74, 8, n_grp2), np.random.normal(3.3, 0.3,
                                                                                                               n_grp2)
    age_3, poids_3, ftp_3 = np.random.normal(31, 6, n_grp3), np.random.normal(68, 6, n_grp3), np.random.normal(4.5,
                                                                                                               0.35,
                                                                                                               n_grp3)
    age_4, poids_4, ftp_4 = np.random.normal(27, 4, n_grp4), np.random.normal(64, 4, n_grp4), np.random.normal(5.8, 0.2,
                                                                                                               n_grp4)

    ages = np.concatenate([age_1, age_2, age_3, age_4])
    poids = np.concatenate([poids_1, poids_2, poids_3, poids_4])
    ftps = np.concatenate([ftp_1, ftp_2, ftp_3, ftp_4])

    df = pd.DataFrame({
        'Age': np.round(ages).astype(int),
        'Poids_kg': np.round(poids, 1),
        'FTP_W_kg': np.round(ftps, 2)
    })

    # Nettoyage
    df = df[(df['Age'] >= 18) & (df['Age'] <= 80) & (df['Poids_kg'] >= 45) & (df['Poids_kg'] <= 120)]
    df = df[(df['FTP_W_kg'] >= 1.0) & (df['FTP_W_kg'] <= 7.5)]

    df['FTP_Watts'] = np.round(df['FTP_W_kg'] * df['Poids_kg']).astype(int)

    limites_niveaux = [0, 2.5, 3.5, 4.5, 5.5, 10.0]
    valeurs_niveaux = ['N1', 'N2', 'N3', 'N4', 'N5']
    df['Niveau'] = pd.cut(df['FTP_W_kg'], bins=limites_niveaux, labels=valeurs_niveaux, right=False)

    # ==========================================
    # 2. MODÈLE PHYSIOLOGIQUE (MONOD-SCHERRER MODIFIÉ)
    # ==========================================

    # CP (Critical Power) : Généralement 2 à 5% supérieure à la FTP
    df['CP'] = df['FTP_Watts'] * np.random.uniform(1.02, 1.05, len(df))

    # W' (W prime) : Réserve anaérobie en Joules.
    # Les amateurs ont ~12000 J, les élites et sprinteurs peuvent dépasser 25000 J
    # On la lie un peu au poids pour plus de réalisme
    df['W_prime'] = df['Poids_kg'] * np.random.normal(250, 40, len(df))

    # Pmax : Puissance neuromusculaire sur 1 seconde (Sprint)
    # Environ 12 à 20 fois le poids du corps selon le profil
    multiplicateur_sprint = 7 + (2.5 * df['FTP_W_kg']) + np.random.normal(0, 2.0, len(df))
    df['Pmax'] = df['Poids_kg'] * multiplicateur_sprint

    # Tau : Constante d'épuisement du W' (en secondes). Fixée mathématiquement par Pmax, CP et W'
    df['Tau'] = df['W_prime'] / (df['Pmax'] - df['CP'])

    # Durées standard du PPR (en secondes)
    durees = {
        "1s": 1, "5s": 5, "15s": 15, "30s": 30, "1min": 60,
        "2min": 120, "5min": 300, "10min": 600, "20min": 1200, "60min": 3600
    }

    # Calcul du PPR pour chaque durée avec le modèle à 3 paramètres
    for label, t in durees.items():
        # Application vectorielle de la formule pour toute la cohorte d'un coup
        puissance = df['CP'] + (df['Pmax'] - df['CP']) * ((1 - np.exp(-t / df['Tau'])) / (t / df['Tau']))

        # Pour les durées >= 60 minutes, la puissance tend vers ou passe sous la FTP (dérive cardiaque/fatigue)
        # On ajuste légèrement pour que le 60 min soit égal à la FTP
        if t == 3600:
            puissance = df['FTP_Watts']

        df[f'PPR_{label}'] = np.round(puissance).astype(int)

    # Nettoyage des colonnes techniques intermédiaires pour rendre la base propre
    df = df.drop(columns=['CP', 'Tau'])

    # Mélanger la base
    df = df.sample(frac=1).reset_index(drop=True)

    return df


# Test du générateur et Export
if __name__ == "__main__":
    print("⏳ Génération de la cohorte de 100 000 cyclistes en cours...")
    cohorte = generer_cohorte_et_ppr(100000)

    print("\n--- RÉPARTITION PAR NIVEAU ---")
    print(cohorte['Niveau'].value_counts().sort_index())

    print("\n--- EXEMPLE DE 5 PROFILS GÉNÉRÉS (PPR COMPLET) ---")
    colonnes_a_afficher = ['Niveau', 'Poids_kg', 'FTP_Watts', 'W_prime', 'PPR_5s', 'PPR_1min', 'PPR_5min',
                           'PPR_20min', 'PPR_60min']
    print(cohorte[colonnes_a_afficher].head(5).to_string(index=False))

    # ==========================================
    # 3. EXPORTATION EN CSV
    # ==========================================
    nom_fichier = "cohorte_cyclistes_synthetiques_100k.csv"
    cohorte.to_csv(nom_fichier, index=False, encoding='utf-8')

    print(f"\n✅ Succès ! La base de données a été exportée sous le nom : '{nom_fichier}'")
    print(f"Taille du fichier : {len(cohorte)} lignes et {len(cohorte.columns)} colonnes.")