# src/modeling.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    classification_report, 
    confusion_matrix
)
import joblib


def split_data(df: pd.DataFrame, target_col: str = "is_canceled", test_size: float = 0.2):
    """Split dataset menjadi train dan test set"""
    print("📊 Splitting data...")
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    print(f"✅ Train set: {X_train.shape}, Test set: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train, n_estimators=200, max_depth=12):
    """Train Random Forest Classifier"""
    print("🤖 Training Random Forest model...")
    
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    print("✅ Model trained successfully")
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluasi performa model"""
    print("📈 Evaluating model...")
    
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print("\n" + "="*50)
    print("Model: RandomForestClassifier")
    print(f"Accuracy: {acc:.2f}")
    print(f"Precision: {prec:.2f}")
    print(f"Recall: {rec:.2f}")
    print(f"F1-Score: {f1:.2f}")
    print("="*50)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    return {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'predictions': y_pred
    }


def get_feature_importance(model, feature_names):
    """Mendapatkan feature importance dari model"""
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values(by='Importance', ascending=False)
    
    print("\nTop 10 Important Features:")
    print(importance_df.head(10))
    
    return importance_df


def save_model(model, filepath: str = "../models/hotel_booking_model.pkl"):
    """Simpan model ke file"""
    joblib.dump(model, filepath)
    print(f"✅ Model saved to {filepath}")


def load_model(filepath: str = "../models/hotel_booking_model.pkl"):
    """Load model dari file"""
    model = joblib.load(filepath)
    print(f"✅ Model loaded from {filepath}")
    return model