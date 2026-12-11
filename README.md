# Customer Churn Prediction – MLOps

Prédiction du désabonnement des clients d'un opérateur téléphonique (dataset **Telco Customer Churn**, Kaggle).
Projet réalisé en binôme dans le cadre du TP MLOps : collaboration avec Git/GitHub, optimisation des
hyperparamètres avec **Optuna** et suivi des expériences avec **MLflow**.

| Étudiant | Modèle | Branche |
|---|---|---|
| Hugo Letassey | Random Forest | `feat/optuna-random-forest` |
| Camille Barré | Logistic Regression | `feat/optuna-logistic-regression` |

---

## Structure du dépôt

```
customer-churn-mlops/
├── data/                            # dataset Kaggle (non versionné, voir « Données »)
├── eda.ipynb                        # analyse exploratoire
├── data_prep.py                     # prétraitement commun (nettoyage, encodage, split, scaling)
├── optuna_random_forest.py          # étude Optuna du Random Forest 
├── optuna_logistic_regression.py    # étude Optuna de la Logistic Regression
├── final_model.py                   # réentraînement, évaluation sur le test, Model Registry
├── requirements.txt
└── README.md
```

---

## 1. Installation

```bash
conda create -n mlflow-env python=3.12
conda activate mlflow-env
git clone https://github.com/hletassey-ui/customer-churn-mlops.git
cd customer-churn-mlops
pip install -r requirements.txt
```

## 2. Données

Télécharger `WA_Fn-UseC_-Telco-Customer-Churn.csv` depuis Kaggle (dataset « Telco Customer Churn »)
et le placer dans `data/`. Le fichier est exclu du dépôt par le `.gitignore`.

**Prétraitement commun** (`data_prep.py`) :
- suppression de `customerID` ;
- conversion de `TotalCharges` en numérique et suppression des 11 lignes vides (clients avec `tenure = 0`) ;
- encodage de la cible `Churn` (Yes = 1, No = 0) et one-hot encoding des variables catégorielles ;
- découpage stratifié **60 % train / 20 % validation / 20 % test** (`random_state = 42`) ;
- normalisation (`StandardScaler`) de `tenure`, `MonthlyCharges`, `TotalCharges`, ajustée sur le train uniquement.

---

## 3. Configuration du serveur MLflow

Dans un terminal dédié, laissé ouvert pendant toute l'exécution :

```bash
conda activate mlflow-env
mlflow ui                  
```

- Les données de suivi (runs, métriques, modèles, artefacts) sont stockées dans le dossier depuis lequel
  `mlflow ui` est lancé : le lancer **toujours depuis le même dossier**.
- macOS : si le port 5000 est occupé (AirPlay), lancer `mlflow ui --port 5001`, puis définir l'adresse
  du serveur pour les scripts :
  ```bash
  export MLFLOW_TRACKING_URI=http://127.0.0.1:5001      
  set MLFLOW_TRACKING_URI=http://127.0.0.1:5001         
  ```
- Expérience MLflow : **`Telco_Customer_Churn_Optuna`**

**Organisation des runs :**
```
Telco_Customer_Churn_Optuna
├── study_RandomForest          (run parent : étude Optuna, résumé best_f1 / best_* / courbe trial_f1)
│   └── trial_0 … trial_29      (runs enfants : params, métriques, modèle, courbe ROC, matrice de confusion)
├── study_LogisticRegression
│   └── trial_0 … trial_29
└── final_RandomForest          (modèle final évalué sur le test)
```
Chaque trial enregistre : ses hyperparamètres (`log_params`), accuracy / precision / recall / F1 / ROC-AUC
sur la validation (`log_metrics`), le modèle (`mlflow.sklearn.log_model`), ainsi que la courbe ROC et la
matrice de confusion (`log_artifact`, dossier `plots/`).

---

## 4. Lancer les optimisations

Serveur MLflow démarré, depuis la racine du dépôt :

```bash
python optuna_random_forest.py          
python optuna_logistic_regression.py   
```
Optuna (sampler TPE, `seed = 42`) maximise le **F1-score sur la validation**.

---

## 5. Reproduire le meilleur modèle

1. Suivre les sections 1 à 3 (environnement, données, serveur MLflow).
2. Lancer l'étude du modèle retenu : `python optuna_random_forest.py`
3. Lancer : `python final_model.py`
   - récupère dans MLflow les hyperparamètres du meilleur trial Random Forest ;
   - réentraîne le modèle sur **train + validation** ;
   - l'évalue sur le **test** (jamais utilisé pendant l'optimisation) ;
   - l'enregistre dans le **Model Registry** sous `telco-churn-random-forest`, avec l'alias `champion`.

Le découpage (`random_state = 42`), le sampler Optuna (`seed = 42`) et les modèles (`random_state = 42`)
étant fixés, l'exécution redonne les mêmes résultats (à versions de bibliothèques identiques, cf. `requirements.txt`).

**Charger le modèle enregistré :**
```python
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
model = mlflow.sklearn.load_model("models:/telco-churn-random-forest@champion")
```

---

## 6. Résultats

**Meilleurs hyperparamètres**

| Random Forest (trial 26) | Logistic Regression (trial 18 ) |
|---|---|
| n_estimators = 105 | C = 0.25 |
| max_depth = 7 | solver = lbfgs |
| min_samples_split = 13 | penalty = l2 |
| min_samples_leaf = 8 | class_weight = balanced |
| max_features = sqrt | max_iter = 1000 |
| class_weight = balanced | |

**Comparaison (validation)**

| Métrique | Baseline RF | Meilleur RF | Baseline LR | Meilleure LR |
|---|---|---|---|---|
| F1 | 0.52 | 0.633 | 0.56 | 0.63 |
| ROC-AUC | 0.82 | 0.84 | 0.83 | 0.84 |
| Recall | 0.44 | 0.77 | 0.50  | 0.77 |
| Precision | 0.64 | 0.54 | 0.64 | 0.53 |
| Accuracy | 0.79 | 0.76 | 0.79 | 0.76 |

**Modèle final – Random Forest réentraîné sur train + validation, évalué sur le test**

| F1 | ROC-AUC | Recall | Precision | Accuracy |
|---|---|---|---|---|
| 0.61 | 0.84 | 0.80 | 0.5 | 0.73 |

**Choix du modèle :** 

Après optimisation, les deux modèles sont quasi équivalents en validation (recall de 0,77 et ROC-AUC de 0,84 pour les deux) ; nous retenons le Random Forest pour son F1 légèrement supérieur (0,633 contre 0,63), tout en reconnaissant que cet écart n'est pas significatif. Sur le test, il confirme ses performances (F1 = 0,61, ROC-AUC = 0,84) et détecte 8 churners sur 10. Sa précision de 0,50 reste une limite, et la Logistic Regression, plus simple et interprétable, aurait été une alternative crédible.

---

## 7. Workflow Git

- `main` : version de référence, modifiée uniquement par Pull Request.
- Une branche par modèle (`feat/optuna-random-forest`, `feat/optuna-logistic-regression`), puis `docs/readme`.
- Chaque Pull Request a été relue par l'autre membre du binôme avant fusion.