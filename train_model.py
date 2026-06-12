import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

def clean_sleep_labels(raw_label):
    if not isinstance(raw_label, str):
        return 'Unknown'
        
    s = raw_label.upper()
    
    # Heuristics based on slpdb annotations
    if 'W' in s:
        return 'Wake'
    if '1' in s or '2' in s:
        return 'Light Sleep (N1/N2)'
    if '3' in s or '4' in s:
        return 'Deep Sleep (N3/N4)'
    if 'R' in s or 'REM' in s:
        return 'REM'
        
    return 'Unknown'

def load_data(feature_file):
    print(f"Loading data from {feature_file}...")
    try:
        df = pd.read_csv(feature_file)
        if 'label' in df.columns:
            # Clean Labels
            df['clean_label'] = df['label'].apply(clean_sleep_labels)
            df = df[df['clean_label'] != 'Unknown']
            
            X = df.drop(columns=['label', 'clean_label', 'epoch_idx'], errors='ignore')
            X = X.select_dtypes(include=['float64', 'int64'])
            X = X.fillna(0)
            
            y = df['clean_label']
            return X, y
        else:
            print("Label column not found.")
            return None, None
    except FileNotFoundError:
        print(f"Data file {feature_file} not found.")
        return None, None

def train_xgboost_sleep_model(X, y):
    print("Standardizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("Encoding labels...")
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)
    
    print("Training XGBoost Classifier...")
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    
    # Quick GridSearch
    params = {
        'n_estimators': [50, 100],
        'max_depth': [3, 5],
        'learning_rate': [0.01, 0.1]
    }
    
    grid = GridSearchCV(model, params, cv=3, n_jobs=-1, scoring='accuracy')
    grid.fit(X_train, y_train)
    
    best_model = grid.best_estimator_
    print(f"Best parameters: {grid.best_params_}")
    
    y_pred = best_model.predict(X_test)
    
    print("Model Evaluation:")
    class_names = label_encoder.classes_
    print(classification_report(y_test, y_pred, target_names=class_names))
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    
    return best_model, scaler, label_encoder, class_names, y_test, y_pred

def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('XGBoost Sleep Stage Confusion Matrix')
    plt.ylabel('Ground Truth')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig('confusion_matrix_sleep.png')
    print("Saved confusion_matrix_sleep.png")

if __name__ == "__main__":
    X, y = load_data('dataset.csv')
    if X is not None and not X.empty:
        model, scaler, le, classes, y_test, y_pred = train_xgboost_sleep_model(X, y)
        plot_confusion_matrix(y_test, y_pred, classes)
        
        joblib.dump({'model': model, 'scaler': scaler, 'encoder': le}, 'sleep_stage_model.pkl')
        print("Exported robust model and scaler to sleep_stage_model.pkl")
    else:
        print("Not enough data to train.")
