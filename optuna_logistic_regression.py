import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from data_prep import prepare_data, RANDOM_STATE

mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")

X_train, X_val, X_test, y_train, y_val, y_test = prepare_data()

def compute_metrics(model, X, y):
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "roc_auc": roc_auc_score(y, y_proba),
    }


with mlflow.start_run(run_name="baseline_LogisticRegression"):
    params = {"max_iter": 1000, "random_state": RANDOM_STATE}
    model = LogisticRegression(**params)
    model.fit(X_train, y_train)                   

    metrics = compute_metrics(model, X_val, y_val)

    mlflow.log_params(params)
    mlflow.log_metrics(metrics)
    mlflow.set_tag("model_type", "LogisticRegression")

    print("Métriques de validation :", metrics)