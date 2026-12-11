import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from data_prep import RANDOM_STATE
from optuna_random_forest import X_train, X_val, X_test, y_train, y_val, y_test, compute_metrics, log_plots

REGISTERED_MODEL_NAME = "telco-churn-random-forest"
EXPERIMENT_NAME = "Telco_Customer_Churn_Optuna"

mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment(EXPERIMENT_NAME)
client = MlflowClient()

best = mlflow.search_runs(
    experiment_names=[EXPERIMENT_NAME],
    filter_string="tags.model_type = 'RandomForest' and attributes.run_name LIKE 'trial_%'",
    order_by=["metrics.f1 DESC", "attributes.start_time ASC"],
    max_results=1,
).iloc[0]

best_run_id = best["run_id"]
best_val_f1 = best["metrics.f1"]

p = client.get_run(best_run_id).data.params
best_params = {
    "n_estimators": int(p["n_estimators"]),
    "max_depth": int(p["max_depth"]),
    "min_samples_split": int(p["min_samples_split"]),
    "min_samples_leaf": int(p["min_samples_leaf"]),
    "max_features": p["max_features"],
    "class_weight": None if p["class_weight"] == "None" else p["class_weight"],
    "random_state": RANDOM_STATE,
}
print(f"Meilleur trial : {best['tags.mlflow.runName']} (run {best_run_id})")
print(f"F1 en validation : {best_val_f1:.4f}")
print("Hyperparamètres :", best_params)

X_full = pd.concat([X_train, X_val])
y_full = pd.concat([y_train, y_val])

with mlflow.start_run(run_name="final_RandomForest") as run:
    model = RandomForestClassifier(**best_params, n_jobs=-1)
    model.fit(X_full, y_full)

    test_metrics = compute_metrics(model, X_test, y_test)

    mlflow.log_params(best_params)
    mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
    mlflow.log_metric("val_f1_best_trial", best_val_f1)
    mlflow.set_tags({
        "model_type": "RandomForest",
        "stage": "final",
        "source_trial_run_id": best_run_id,
        "training_data": "train + validation",
        "evaluation_data": "test",
    })
    log_plots(model, X_test, y_test, "modèle final (test)")
    model_info = mlflow.sklearn.log_model(model, name="model", input_example=X_test.head(3),
                                          skops_trusted_types=["sklearn.tree._tree.Tree"])

registered = mlflow.register_model(model_uri=model_info.model_uri, name=REGISTERED_MODEL_NAME)

client.update_registered_model(
    REGISTERED_MODEL_NAME,
    description="Random Forest de prédiction du churn (dataset Telco), hyperparamètres optimisés "
                "avec Optuna (30 trials, F1 en validation), réentraîné sur train + validation.",
)
client.update_model_version(
    REGISTERED_MODEL_NAME, registered.version,
    description=f"Test : F1={test_metrics['f1']:.4f}, ROC-AUC={test_metrics['roc_auc']:.4f}. "
                f"Hyperparamètres issus du run {best_run_id}.",
)
client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", registered.version)

print("\n===== Évaluation finale sur le TEST =====")
for k, v in test_metrics.items():
    print(f"{k:>10} : {v:.4f}")
print(f"\nF1 validation (meilleur trial) : {best_val_f1:.4f}  ->  F1 test : {test_metrics['f1']:.4f}")
print(f"Modèle enregistré : {REGISTERED_MODEL_NAME}, version {registered.version}, alias 'champion'")

loaded = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}@champion")
print("Test de rechargement depuis le Registry - prédictions sur 5 clients du test :",
      loaded.predict(X_test.head(5)).tolist())