import numpy as np
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from core.math.uncertainty import UncertaintyEstimator

class EvaluationMetrics:
    """
    Computes rigorous evaluation metrics for Hallucination Detection.
    """
    
    @staticmethod
    def compute_all_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
        """
        Computes standard classification metrics and uncertainty calibration metrics.
        """
        y_pred = (y_prob >= threshold).astype(int)
        
        metrics = {
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "F1_Score": f1_score(y_true, y_pred, zero_division=0),
            "AUC_ROC": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0,
            "ECE": UncertaintyEstimator.expected_calibration_error(y_true, y_prob),
            "Brier_Score": UncertaintyEstimator.brier_score(y_true, y_prob)
        }
        return metrics
