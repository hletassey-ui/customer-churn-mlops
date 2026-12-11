import os
import tempfile

import matplotlib
matplotlib.use("Agg")                    
import matplotlib.pyplot as plt

import mlflow
import mlflow.sklearn
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, RocCurveDisplay, ConfusionMatrixDisplay)

from data_prep import prepare_data, RANDOM_STATE

MODEL_NAME = "LogisticRegression"
N_TRIALS = 3

mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")      
mlflow.set_experiment("Telco_Customer_Churn_Optuna")

X_train, X_val, X_test, y_train, y_val, y_test = prepare_data()

def compute_metrics(model, X, y):
    """Calcule les 5 métriques demandées."""
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "roc_auc": roc_auc_score(y, y_proba),
    }


def log_plots(model, X, y, title):
    """Dessine la courbe ROC et la matrice de confusion, puis les enregistre comme artefacts du run actif."""
    with tempfile.TemporaryDirectory() as tmp:
        fig, ax = plt.subplots(figsize=(6, 5))
        RocCurveDisplay.from_estimator(model, X, y, ax=ax)
        ax.plot([0, 1], [0, 1], "k--", label="Hasard")
        ax.set_title(f"Courbe ROC - {title}")
        ax.legend()
        roc_path = os.path.join(tmp, "roc_curve.png")
        fig.savefig(roc_path, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5, 5))
        ConfusionMatrixDisplay.from_estimator(model, X, y, display_labels=["No churn", "Churn"],
                                              cmap="Blues", ax=ax)
        ax.set_title(f"Matrice de confusion - {title}")
        cm_path = os.path.join(tmp, "confusion_matrix.png")
        fig.savefig(cm_path, bbox_inches="tight")
        plt.close(fig)

        mlflow.log_artifact(roc_path, artifact_path="plots")
        mlflow.log_artifact(cm_path, artifact_path="plots")


def objective(trial):
    params = {
        "C": trial.suggest_float("C", 0.001, 100, log=True),     
        "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
        "penalty": "l2",                                          
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "max_iter": 1000,                                         
        "random_state": RANDOM_STATE,
    }

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        model_params = {k: v for k, v in params.items() if k != "penalty"}
        model = LogisticRegression(**model_params)
        model.fit(X_train, y_train)

        metrics = compute_metrics(model, X_val, y_val)

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"model_type": MODEL_NAME, "trial_number": trial.number})
        # mlflow.sklearn.log_model(model, name="model", input_example=X_train.head(3))
        # log_plots(model, X_val, y_val, f"trial {trial.number}")

    return metrics["f1"]


if __name__ == "__main__":
    with mlflow.start_run(run_name=f"study_{MODEL_NAME}") as run:
        study = optuna.create_study(
            study_name=f"study_{MODEL_NAME}",
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),   
        )
        study.optimize(objective, n_trials=N_TRIALS)

       # mlflow.set_tags({"model_type": MODEL_NAME, "optuna_study": study.study_name})
        #mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        #mlflow.log_metrics({"best_f1": study.best_value,
         #                   "best_trial_number": study.best_trial.number})

       # best_so_far = 0
        #for t in study.trials:
         #   best_so_far = max(best_so_far, t.value)
          #  mlflow.log_metric("trial_f1", t.value, step=t.number)
           # mlflow.log_metric("best_f1_so_far", best_so_far, step=t.number)

        print("\n===== Résultat de l'étude", study.study_name, "=====")
        print("Meilleur trial :", study.best_trial.number)
        print("Meilleur F1 (validation) :", round(study.best_value, 4))
        print("Meilleurs hyperparamètres :", study.best_params)
        print("ID du run parent :", run.info.run_id)