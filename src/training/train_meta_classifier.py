import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

try:
    import xgboost as xgb
except ImportError:
    print("Error: XGBoost is not installed. Please run: pip install xgboost scikit-learn")
    sys.exit(1)

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.utils.config import PROCESSED_DATA_DIR

def train_meta():
    csv_path = os.path.join(PROCESSED_DATA_DIR, 'meta_features.csv')
    if not os.path.exists(csv_path):
        print(f"Error: File not found at {csv_path}")
        return
        
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} records from {csv_path}")
    
    # Feature Columns (Updated with new geometric and statistical features)
    feature_cols = ['g_norm', 'g_ben', 'g_mal', 'y_boxes', 'y_max_conf', 'l_max_mal', 'l_mean_mal', 'max_bbox_area', 'l_max_ben', 'l_max_norm', 'l_mean_norm']
    
    # Drop NaNs just in case
    df = df.dropna(subset=feature_cols + ['target'])
    
    X = df[feature_cols]
    y = df['target']
    
    # Group Split by patient_id to prevent data leakage (same patient's images all in train or all in test)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=df['patient_id']))
    
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    
    print(f"\nTraining set size: {len(X_train)} images")
    print(f"Test set size: {len(X_test)} images")
    
    # Handle Class Imbalance (More Normal images than Malignant)
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0
    print(f"Class distribution - Train 0: {neg_count}, Train 1: {pos_count}")
    print(f"Setting scale_pos_weight to: {scale_pos_weight:.2f}")
    
    # --- HYPERPARAMETER TUNING (GridSearchCV) ---
    print("\nStarting GridSearchCV for Hyperparameter Tuning...")
    from sklearn.model_selection import GridSearchCV
    
    param_grid = {
        'max_depth': [3, 4, 5],
        'learning_rate': [0.01, 0.05, 0.1],
        'n_estimators': [100, 150, 200],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0]
    }
    
    base_model = xgb.XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss'
    )
    
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        scoring='f1', # Optimizing for Malignant F1-score
        cv=3,
        verbose=1,
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters found: {grid_search.best_params_}")
    print(f"Best cross-validation F1 score: {grid_search.best_score_:.4f}")
    
    # Use the best model found by GridSearch
    model = grid_search.best_estimator_
    
    print("\n--- Final Evaluation on Test Set ---")
    preds = model.predict(X_test)
    
    print(classification_report(y_test, preds, target_names=['Non-Malignant', 'Malignant']))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    
    print("\n--- Feature Importance ---")
    importances = model.feature_importances_
    for col, imp in sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True):
        print(f"{col}: {imp:.4f}")
        
    # Save the model
    model_path = os.path.join(PROCESSED_DATA_DIR, 'meta_classifier.json')
    model.save_model(model_path)
    print(f"\nMeta-Model successfully saved to: {model_path}")

if __name__ == "__main__":
    train_meta()
