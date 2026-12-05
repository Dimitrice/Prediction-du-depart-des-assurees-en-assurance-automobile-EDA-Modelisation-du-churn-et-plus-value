# Prédiction du Départ des Clients en Assurance Auto

Projet de *Machine Learning* visant à analyser le départ (*churn*) des clients en assurance automobile, prédire le risque de résiliation et identifier les clients à cibler en priorité pour limiter la perte de revenus récurrents.

---

## Problématique et Objectif

Dans l'assurance automobile, acquérir un nouveau client coûte souvent plus cher que fidéliser un client existant. Chaque résiliation entraîne une perte de primes récurrentes ainsi qu'un coût de remplacement élevé (marketing, acquisition).

- **Problématique :** Comment réduire la perte de revenus liée au départ des clients en identifiant les clients à risque avant qu'ils ne résilient leur contrat ?
- **Objectif :** Entraîner un modèle à partir des données de l'entreprise (1,68 million de clients) pour prédire si un client est susceptible de quitter l'entreprise ou non.

---

## Données et Méthodologie (Sans Fuite d'Information)

- **Source des données :** [Predicting Customer Churn for Auto Insurance – ML (Kaggle)](https://www.kaggle.com/code/merishnasuwal/predicting-customer-churn-for-auto-insurance-ml).
- **Gestion des fichiers volumineux :** Le jeu de données `autoinsurance_churn.csv` (et les éventuels exports volumineux comme `predictions_test_rf.csv`) n'est pas versionné directement sur GitHub afin de respecter la limite de 100 Mo par fichier. Il est à télécharger depuis Kaggle et à placer dans le dossier `data/` en local.
- **Volumétrie & déséquilibre :** 1,68 million de clients avec un taux de *churn* de **11,5 %** (classes déséquilibrées, rendant l'*accuracy* seule trompeuse).
- **Split par foyer :** Découpage **70 % / 30 %** effectué en premier par foyer (`address_id`), garantissant **0 adresse commune** entre l'entraînement et le test :
  - **Train :** 1 176 590 clients (70 %, 11,5 % de *churn*)
  - **Test :** 504 319 clients (30 %, 11,5 % de *churn*)
- **Prévention des fuites :**
  - Exclusion de `acct_suspd_date` (renseignée uniquement pour les clients partis, fuite directe).
  - EDA réalisée uniquement sur le *train*.
  - Imputation, standardisation et encodage *one-hot* appris uniquement sur le *train*.
  - Hyperparamètres choisis sur une validation interne au *train* ; jeu de *test* évalué une seule fois.

---

## Principaux Enseignements de l'EDA

- **L'ancienneté explique l'essentiel du churn :** fort effet de seuil avec environ **50 % de churn avant 180 jours**, contre **7 % après 2 ans**.
- **Autres variables :** relations très faibles individuellement (`|r| < 0,06` et `V de Cramér < 0,03`).
- **Indicateurs statistiques mobilisés :** corrélation point-bisériale, *d* de Cohen, AUC univariée, Spearman, $\chi^2$, *V* de Cramér et *odds ratio*.
- **Anomalies conservées :** 29,5 % de `days_tenure` plafonnés et 2 208 âges > 100 ans.

---

## Encodage des Variables

| Variable / Groupe | Traitement appliqué |
| :--- | :--- |
| `marital_status` | *Label encoding* binaire (`Married = 1`, `Single = 0`) |
| `has_children`, `home_owner`, `college_degree`, `good_credit` | Déjà encodées en `0/1`, conservées |
| `county` | *One-hot encoding* (14 comtés + `Unknown`, `drop='first'`) |
| `home_market_value` | 19 tranches textuelles triées par borne inférieure (`1000-24999 = 0` ... `1000000 Plus = 18` ; évite l'ordre alphabétique où `1000000 Plus` serait au 3e rang) + indicateur de manquant `hmv_missing` (les 5,5 % de manquants ont un *churn* de 13,1 %) + imputation du rang par la médiane du *train* |
| Variables numériques | Standardisation apprise sur le *train* |

---

## Résultats sur le Jeu de Test (504 319 Clients)

*(Seuil de 0,5 pour les probabilités ou 0 pour le score SVM. Le modèle naïf prédit toujours la classe majoritaire « reste » et affiche une accuracy élevée mais rate 100 % des départs.)*

| Modèle | AUC | Accuracy | Précision | Rappel | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naïf | 0,500 | 0,885 | 0,000 | 0,000 | 0,000 |
| Régression logistique | 0,691 | 0,800 | 0,290 | 0,517 | 0,372 |
| SVM linéaire | 0,691 | 0,605 | 0,174 | 0,655 | 0,275 |
| SVM RBF approx. | 0,696 | 0,766 | 0,255 | 0,542 | 0,347 |
| **Random Forest** | **0,701** | **0,871** | **0,440** | **0,465** | **0,452** |

---

## Valeur Métier et Recommandations

- **Identification individuelle :** Sur les **61 086 clients** signalés comme partants par le Random Forest, **26 893 sont réellement partis**, soit **44 % de justesse** contre **11,5 % au hasard** (**3,8 fois** plus de départs détectés).
- **Actions recommandées pour l'assureur :**
  - Prioriser le contact (offre ou appel de fidélisation) via `individual_id` et `address_id`, en commençant par les clients ayant moins de **180 jours** d'ancienneté.
  - Mesurer l'impact réel des actions de rétention via un **test A/B** (clients contactés vs non contactés).
- **Précautions :**
  - Un score représente une probabilité/un risque et non une certitude (44 % de précision sur les clients signalés).
  - Recalculer `days_tenure` à la date de prédiction avant tout passage en production.

---

## Structure du Projet

```text
├── churn_project.ipynb                     # EDA, prétraitement, modélisation et évaluation
├── Presentation_churn_assurance_auto.pptx  # Présentation des résultats et recommandations
├── .gitignore                              # Exclusion du jeu de données (> 100 Mo) et des fichiers temporaires
└── README.md                               # Documentation complète du projet                                
