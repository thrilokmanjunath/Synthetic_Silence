import numpy as np
import scipy.stats as stats
from typing import Dict, List, Tuple

class StatisticalValidator:
    """
    Computes statistical significance metrics for gap scores, topic coherence,
    and compares different model configurations.
    """

    def compute_paired_tests(self, scores_a: np.ndarray, scores_b: np.ndarray) -> Dict[str, float]:
        """
        Perform paired t-test and Wilcoxon signed-rank test to compare two models
        (e.g., BERTopic vs LDA coherence).
        """
        # Paired t-test
        t_stat, t_pval = stats.ttest_rel(scores_a, scores_b)
        
        # Wilcoxon signed-rank test
        try:
            wilc_stat, wilc_pval = stats.wilcoxon(scores_a, scores_b)
        except Exception:
            # Handle cases where differences are all zero
            wilc_stat, wilc_pval = 0.0, 1.0
            
        return {
            "t_statistic": float(t_stat),
            "t_pvalue": float(t_pval),
            "wilcoxon_statistic": float(wilc_stat),
            "wilcoxon_pvalue": float(wilc_pval)
        }

    def compute_anova(self, *groups: np.ndarray) -> Dict[str, float]:
        """
        Perform one-way ANOVA across multiple groups of gap scores or reconstruction errors.
        """
        f_stat, p_val = stats.f_oneway(*groups)
        return {
            "f_statistic": float(f_stat),
            "f_pvalue": float(p_val)
        }

    def compute_cohens_d(self, group1: np.ndarray, group2: np.ndarray) -> float:
        """
        Compute Cohen's d effect size between two groups.
        """
        n1, n2 = len(group1), len(group2)
        var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        if pooled_std == 0:
            return 0.0
            
        return float((np.mean(group1) - np.mean(group2)) / pooled_std)

    def bootstrap_ci(self, data: np.ndarray, confidence: float = 0.95, n_resamples: int = 1000) -> Tuple[float, float]:
        """
        Estimate the bootstrap confidence interval for the mean of the data.
        """
        means = []
        np.random.seed(42)
        for _ in range(n_resamples):
            sample = np.random.choice(data, size=len(data), replace=True)
            means.append(np.mean(sample))
            
        lower_percentile = (1 - confidence) / 2 * 100
        upper_percentile = (1 + confidence) / 2 * 100
        
        lower_bound = np.percentile(means, lower_percentile)
        upper_bound = np.percentile(means, upper_percentile)
        
        return float(lower_bound), float(upper_bound)

if __name__ == "__main__":
    # Test validator
    validator = StatisticalValidator()
    
    # Simulating coherence scores for 15 topics from two models
    np.random.seed(42)
    bertopic_coherence = np.random.normal(loc=0.72, scale=0.05, size=15)
    lda_coherence = np.random.normal(loc=0.61, scale=0.08, size=15)
    
    # Paired comparisons
    paired_results = validator.compute_paired_tests(bertopic_coherence, lda_coherence)
    print("--- PAIRED MODEL COMPARISONS ---")
    print(f"Paired t-test: t-stat={paired_results['t_statistic']:.4f}, p-val={paired_results['t_pvalue']:.6f}")
    print(f"Wilcoxon: stat={paired_results['wilcoxon_statistic']:.4f}, p-val={paired_results['wilcoxon_pvalue']:.6f}")
    
    # Cohen's d
    d = validator.compute_cohens_d(bertopic_coherence, lda_coherence)
    print(f"Cohen's d effect size: {d:.4f}")
    
    # Bootstrap CI for BERTopic coherence
    ci_low, ci_high = validator.bootstrap_ci(bertopic_coherence)
    print(f"Bootstrap 95% Confidence Interval for BERTopic mean: [{ci_low:.4f}, {ci_high:.4f}]")
