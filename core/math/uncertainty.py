import numpy as np
from typing import List, Union

class UncertaintyEstimator:
    """
    Mathematical tools for Uncertainty Quantification (UQ).
    """

    @staticmethod
    def predictive_entropy(probabilities: np.ndarray) -> float:
        """
        Computes the Shannon Entropy for a probability distribution.
        
        H(Y|X) = - sum_{c} p(y=c|x) * log(p(y=c|x))
        
        Higher entropy = Higher epistemic/aleatoric uncertainty.
        """
        # Add epsilon to prevent log(0)
        eps = 1e-12
        p = np.clip(probabilities, eps, 1.0)
        return -np.sum(p * np.log(p))

    @staticmethod
    def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, num_bins: int = 10) -> float:
        """
        Computes the Expected Calibration Error (ECE).
        
        ECE = sum_{m=1}^M (|B_m| / n) * |acc(B_m) - conf(B_m)|
        """
        bins = np.linspace(0., 1., num_bins + 1)
        binned = np.digitize(y_prob, bins) - 1
        
        ece = 0.0
        for m in range(num_bins):
            bin_indices = (binned == m)
            if np.sum(bin_indices) == 0:
                continue
                
            bin_acc = np.mean(y_true[bin_indices])
            bin_conf = np.mean(y_prob[bin_indices])
            weight = np.sum(bin_indices) / len(y_prob)
            
            ece += weight * np.abs(bin_acc - bin_conf)
            
        return float(ece)

    @staticmethod
    def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        """
        Computes the Brier Score for binary probabilistic predictions.
        
        BS = 1/N sum_{i=1}^N (f_t - o_t)^2
        """
        return float(np.mean((y_prob - y_true) ** 2))
