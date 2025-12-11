"""
Orchestrates training of Random Forest, IsolationForest, and Autoencoder.
Generates evaluation metrics and plots saved under `outputs/`.

Usage:
python src/train_and_eval.py --data data/synthetic_ransomware.csv
"""
import argparse
import os
import numpy as np
import pandas as pd
from src.data_processing import load_data, clean_data, scale_features, split_data, plot_entropy_pattern, plot_feature_distributions
from src.models import train_random_forest, train_isolation_forest, build_autoencoder, train_autoencoder, reconstruction_errors
from src.utils import plot_confusion, plot_roc, plot_feature_importance, save_model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
import joblib


FEATURE_COLS = ['file_renames_per_min', 'encrypted_files', 'avg_file_entropy', 'read_write_freq', 'process_exec_rate', 'cpu_spike_events']


def ensure_dirs():
    for d in ['outputs', 'models', 'data']:
        os.makedirs(d, exist_ok=True)


def main(data_path):
    ensure_dirs()
    df = load_data(data_path)
    df = clean_data(df)

    # EDA plots
    plot_entropy_pattern(df, output_path='outputs/entropy_distribution.png')
    plot_feature_distributions(df, output_path='outputs/feature_boxplots.png')

    # Prepare data
    X = df[FEATURE_COLS].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    joblib.dump(scaler, 'models/scaler.joblib')

    X_train, X_test, y_train, y_test = split_data(df, FEATURE_COLS, test_size=0.2)

    # Train Random Forest (supervised)
    rf = train_random_forest(X_train, y_train)
    save_model(rf, 'models/random_forest.pkl')

    y_pred_rf = rf.predict(X_test)
    print('Random Forest metrics:')
    print('Accuracy:', accuracy_score(y_test, y_pred_rf))
    print('Precision:', precision_score(y_test, y_pred_rf))
    print('Recall:', recall_score(y_test, y_pred_rf))
    print('F1:', f1_score(y_test, y_pred_rf))

    plot_confusion(y_test, y_pred_rf, output_path='outputs/confusion_rf.png')
    try:
        plot_feature_importance(rf, FEATURE_COLS, output_path='outputs/feature_importance_rf.png')
    except Exception:
        pass

    # ROC for RF
    y_scores_rf = rf.predict_proba(X_test)[:, 1]
    auc_rf = plot_roc(y_test, y_scores_rf, output_path='outputs/roc_rf.png')
    print('Random Forest AUC:', auc_rf)

    # Isolation Forest (unsupervised anomaly detection)
    # Fit on training set; contamination approximated as fraction of ransomware in training labels
    contamination = max(0.01, np.mean(y_train))
    iso = train_isolation_forest(X_train, contamination=contamination)
    save_model(iso, 'models/isolation_forest.joblib')

    iso_scores = -iso.decision_function(X_test)  # higher => more anomalous
    # classify by threshold using ROC-like approach; compute AUC
    auc_iso = plot_roc(y_test, iso_scores, output_path='outputs/roc_iso.png')
    print('Isolation Forest AUC:', auc_iso)

    # Choose threshold at median of training anomaly scores multiplied by factor
    train_iso_scores = -iso.decision_function(X_train)
    thresh = np.percentile(train_iso_scores, 95)
    y_pred_iso = (iso_scores >= thresh).astype(int)
    print('Isolation Forest metrics:')
    print('Accuracy:', accuracy_score(y_test, y_pred_iso))
    print('Precision:', precision_score(y_test, y_pred_iso))
    print('Recall:', recall_score(y_test, y_pred_iso))
    print('F1:', f1_score(y_test, y_pred_iso))

    plot_confusion(y_test, y_pred_iso, output_path='outputs/confusion_iso.png')

    # Autoencoder (train on Normal samples)
    # Train autoencoder on normal-only subset
    normal_idx = np.where(df['label'] == 'Normal')[0]
    X_normal = Xs[normal_idx]
    # small validation split
    split = int(0.8 * len(X_normal))
    X_ae_train = X_normal[:split]
    X_ae_val = X_normal[split:]

    autoencoder = build_autoencoder(input_dim=Xs.shape[1], encoding_dim=3)
    train_autoencoder(autoencoder, X_ae_train, X_val=X_ae_val, epochs=20, batch_size=32)
    autoencoder.save('models/autoencoder.h5')

    # Compute reconstruction errors on test set
    # load scaler and apply to X_test
    scaler = joblib.load('models/scaler.joblib')
    Xs_test = scaler.transform(X)
    # For consistency, use Xs_test[Test indices]
    # We already have X_test, but we need scaled test: use split_data again to get indices; simpler: reuse X_test scaled earlier
    # Compute recon errors for previously computed X_test scaled with same scaler
    _, X_test_unscaled, _, _ = split_data(df, FEATURE_COLS, test_size=0.2)
    # Actually split_data returned raw arrays; recompute scaled test
    # (Simplify: scale X_test from split earlier using scaler loaded)
    # Recompute to be correct:
    X = df[FEATURE_COLS].values
    Xs = scaler.transform(X)
    # recompute train/test split indexes via sklearn train_test_split to match prior split
    from sklearn.model_selection import train_test_split
    X_train_full, X_test_full, y_train_full, y_test_full = train_test_split(Xs, (df['label'] == 'Ransomware').astype(int), test_size=0.2, stratify=(df['label'] == 'Ransomware').astype(int), random_state=42)

    rec_errors = reconstruction_errors(autoencoder, X_test_full)
    # Higher reconstruction error -> more anomalous. Evaluate AUC
    auc_ae = plot_roc(y_test_full, rec_errors, output_path='outputs/roc_autoencoder.png')
    print('Autoencoder AUC:', auc_ae)

    # Choose threshold (e.g., 95th percentile of reconstruction error on validation normal set)
    val_rec = reconstruction_errors(autoencoder, scaler.transform(X_ae_val))
    thresh_ae = np.percentile(val_rec, 95)
    y_pred_ae = (rec_errors >= thresh_ae).astype(int)

    print('Autoencoder metrics:')
    print('Accuracy:', accuracy_score(y_test_full, y_pred_ae))
    print('Precision:', precision_score(y_test_full, y_pred_ae))
    print('Recall:', recall_score(y_test_full, y_pred_ae))
    print('F1:', f1_score(y_test_full, y_pred_ae))
    plot_confusion(y_test_full, y_pred_ae, output_path='outputs/confusion_ae.png')

    print('All outputs saved to `outputs/` and models saved to `models/`.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/synthetic_ransomware.csv')
    args = parser.parse_args()
    main(args.data)
