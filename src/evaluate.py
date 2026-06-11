"""
Business-oriented model evaluation utilities for the Telco Customer
Churn project.

This module combines standard classification metrics with a
business cost analysis that translates prediction errors into
monetary impact, plus diagnostic plots (ROC and Precision-Recall
curves) for assessing model performance.
"""

import os

import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def classification_report_summary(y_true, y_pred, y_proba):
    """
    Print and return a summary of standard classification metrics.

    Parameters
    ----------
    y_true : array-like
        Ground truth binary labels (0/1).
    y_pred : array-like
        Predicted binary labels (0/1).
    y_proba : array-like
        Predicted probabilities for the positive class (churn = 1).

    Returns
    -------
    dict
        Dictionary with the following keys:
            - 'roc_auc': ROC-AUC score.
            - 'average_precision': Average Precision (area under
              the Precision-Recall curve).
            - 'f1': F1-score for the positive class (churners).
            - 'precision': Precision for the positive class.
            - 'recall': Recall for the positive class.
    """
    metrics = {
        'roc_auc': roc_auc_score(y_true, y_proba),
        'average_precision': average_precision_score(y_true, y_proba),
        'f1': f1_score(y_true, y_pred, pos_label=1),
        'precision': precision_score(y_true, y_pred, pos_label=1),
        'recall': recall_score(y_true, y_pred, pos_label=1),
    }

    print(f"ROC-AUC:            {metrics['roc_auc']:.3f}")
    print(f"Average Precision:  {metrics['average_precision']:.3f}")
    print(f"F1-score (churn):   {metrics['f1']:.3f}")
    print(f"Precision (churn):  {metrics['precision']:.3f}")
    print(f"Recall (churn):     {metrics['recall']:.3f}")

    return metrics


def business_cost_analysis(y_true, y_pred, cost_fp=10, cost_fn=200):
    """
    Translate prediction errors into business costs.

    A False Positive (predicting churn for a customer who stays)
    incurs the cost of an unnecessary retention offer (`cost_fp`).
    A False Negative (failing to predict an actual churner) incurs
    the cost of the lost customer lifetime value (`cost_fn`).

    The naive baseline assumes every customer is predicted to stay
    (i.e. all predictions are 0), so its cost is `cost_fn` times the
    number of actual churners.

    Parameters
    ----------
    y_true : array-like
        Ground truth binary labels (0/1).
    y_pred : array-like
        Predicted binary labels (0/1).
    cost_fp : float, default=10
        Cost (in EUR) of a False Positive: an unnecessary retention
        offer sent to a customer who would have stayed.
    cost_fn : float, default=200
        Cost (in EUR) of a False Negative: the lost lifetime value
        of a churner the model failed to flag.

    Returns
    -------
    dict
        Dictionary with the following keys:
            - 'false_positives': number of false positives.
            - 'false_negatives': number of false negatives.
            - 'model_cost': total cost incurred by the model.
            - 'baseline_cost': total cost of the naive "everyone
              stays" baseline.
            - 'savings': cost savings of the model vs the baseline.
            - 'savings_pct': cost savings as a percentage of the
              baseline cost.
    """
    y_true = list(y_true)
    y_pred = list(y_pred)

    false_positives = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    false_negatives = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    actual_churners = sum(1 for t in y_true if t == 1)

    model_cost = false_positives * cost_fp + false_negatives * cost_fn
    baseline_cost = actual_churners * cost_fn

    savings = baseline_cost - model_cost
    savings_pct = (savings / baseline_cost * 100) if baseline_cost > 0 else 0.0

    print(f"False Positives:        {false_positives} (cost: €{cost_fp} each)")
    print(f"False Negatives:        {false_negatives} (cost: €{cost_fn} each)")
    print(f"Model cost:             €{model_cost:,.2f}")
    print(f"Baseline cost:          €{baseline_cost:,.2f}")
    print(f"Savings vs baseline:    €{savings:,.2f}")
    print(f"Savings percentage:     {savings_pct:.1f}%")

    return {
        'false_positives': false_positives,
        'false_negatives': false_negatives,
        'model_cost': model_cost,
        'baseline_cost': baseline_cost,
        'savings': savings,
        'savings_pct': savings_pct,
    }


def plot_evaluation_charts(y_true, y_proba, save_path=None):
    """
    Plot ROC and Precision-Recall curves side by side.

    Parameters
    ----------
    y_true : array-like
        Ground truth binary labels (0/1).
    y_proba : array-like
        Predicted probabilities for the positive class (churn = 1).
    save_path : str, optional
        If provided, the figure is saved to this path. Parent
        directories are created if they do not exist.

    Returns
    -------
    matplotlib.figure.Figure
        The created figure containing both subplots.
    """
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = roc_auc_score(y_true, y_proba)

    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    avg_precision = average_precision_score(y_true, y_proba)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(fpr, tpr, color='darkorange', label=f'ROC curve (AUC = {roc_auc:.3f})')
    axes[0].plot([0, 1], [0, 1], color='navy', linestyle='--', label='Random')
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title('ROC Curve')
    axes[0].legend(loc='lower right')
    axes[0].grid(True)

    axes[1].plot(recall, precision, color='darkgreen', label=f'PR curve (AP = {avg_precision:.3f})')
    axes[1].set_xlabel('Recall')
    axes[1].set_ylabel('Precision')
    axes[1].set_title('Precision-Recall Curve')
    axes[1].legend(loc='lower left')
    axes[1].grid(True)

    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path)

    return fig
