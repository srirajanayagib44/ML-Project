"""
Plotting and evaluation utilities.
"""
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, RocCurveDisplay
import numpy as np
import joblib
import os


def plot_confusion(y_true, y_pred, output_path=None, labels=[0,1]):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal','Ransomware'])
    fig, ax = plt.subplots(figsize=(5,4))
    disp.plot(ax=ax)
    plt.title('Confusion Matrix')
    if output_path:
        plt.savefig(output_path, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


def plot_roc(y_true, scores, output_path=None):
    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}')
    plt.plot([0,1],[0,1],'--', color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.title('ROC Curve')
    if output_path:
        plt.savefig(output_path, bbox_inches='tight')
    else:
        plt.show()
    plt.close()
    return roc_auc


def plot_feature_importance(model, feature_names, output_path=None):
    if hasattr(model, 'feature_importances_'):
        fi = model.feature_importances_
        idx = np.argsort(fi)[::-1]
        plt.figure(figsize=(8,4))
        sns.barplot(x=fi[idx], y=[feature_names[i] for i in idx])
        plt.title('Feature Importances')
        if output_path:
            plt.savefig(output_path, bbox_inches='tight')
        else:
            plt.show()
        plt.close()


def save_model(obj, path):
    ext = os.path.splitext(path)[1].lower()
    if ext in ['.pkl', '.joblib']:
        joblib.dump(obj, path)
    else:
        # fallback: joblib
        joblib.dump(obj, path + '.joblib')


def load_model(path):
    return joblib.load(path)
