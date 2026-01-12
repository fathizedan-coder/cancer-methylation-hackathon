
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score, precision_recall_curve, brier_score_loss
import os
import warnings
from itertools import combinations

warnings.filterwarnings('ignore')

DATA_PATH = "data_fast.pkl"
RESULTS_DIR = "results/"
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_data():
    print("--- Loading Optimized Data ---")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("Run 01_preprocess.py first!")
        
    df = pd.read_pickle(DATA_PATH)
    
    # Label Parsing for TCGA Barcodes (01=Tumor, 11=Normal)
    if 'target' not in df.columns:
        if 'sample_id' not in df.columns:
            df.index.name = 'sample_id'
            df = df.reset_index()
        def parse_label(barcode):
            try:
                code = str(barcode).split('-')[3][:2]
                return 1 if code == '01' else 0 if code == '11' else np.nan
            except: return np.nan
        df['target'] = df['sample_id'].apply(parse_label)
        df = df.dropna(subset=['target'])

    X = df.drop(columns=['sample_id', 'target'], errors='ignore')
    y = df['target'].astype(int)
    
    # Global Imputation for stability (simple fill 0.0)
    X.fillna(0.0, inplace=True)
    return X, y

def run_pipeline():
    X, y = load_data()
    
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=50, max_depth=10, class_weight='balanced', n_jobs=-1, random_state=42),
        'Logistic Regression': Pipeline([
            ('selector', SelectKBest(f_classif, k=2000)), 
            ('clf', LogisticRegression(penalty='l1', solver='liblinear', C=1.0, max_iter=100))
        ]),
        'Gradient Boosting': Pipeline([
            ('selector', SelectKBest(f_classif, k=2000)), 
            ('clf', GradientBoostingClassifier(n_estimators=50, max_depth=3))
        ])
    }
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    metrics = {name: {'acc': [], 'prauc': []} for name in models}
    
    print("--- Starting Cross-Validation ---")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"Fold {fold+1}/5...")
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_prob = model.predict_proba(X_val)[:, 1]
            y_pred = model.predict(X_val)
            
            metrics[name]['acc'].append(accuracy_score(y_val, y_pred))
            metrics[name]['prauc'].append(average_precision_score(y_val, y_prob))

    # Save Results
    with open(f"{RESULTS_DIR}/final_metrics.txt", "w") as f:
        f.write("Model,Accuracy (Mean),PR-AUC (Mean)\n")
        for name in models:
            acc = np.mean(metrics[name]['acc'])
            prauc = np.mean(metrics[name]['prauc'])
            f.write(f"{name},{acc:.4f},{prauc:.4f}\n")
            
    print(f"✅ Analysis Complete. Results saved to {RESULTS_DIR}")

if __name__ == "__main__":
    run_pipeline()
