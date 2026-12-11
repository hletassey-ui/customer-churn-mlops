import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
 
DATA_PATH = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
RANDOM_STATE = 42                                    
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
 
 
def load_data(path=DATA_PATH):

    df = pd.read_csv(path)
    df = df.drop(columns=["customerID"])                                  
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  
    df = df.dropna(subset=["TotalCharges"])                               
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})                    
    return df
 
 
def prepare_data(path=DATA_PATH):

    df = load_data(path)
    X = pd.get_dummies(df.drop(columns="Churn"), drop_first=True, dtype=int)
    y = df["Churn"]
 
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=RANDOM_STATE)
    X_train, X_val, X_test = X_train.copy(), X_val.copy(), X_test.copy()
 
    scaler = StandardScaler()
    X_train[NUM_COLS] = scaler.fit_transform(X_train[NUM_COLS])
    X_val[NUM_COLS] = scaler.transform(X_val[NUM_COLS])
    X_test[NUM_COLS] = scaler.transform(X_test[NUM_COLS])
    return X_train, X_val, X_test, y_train, y_val, y_test
 