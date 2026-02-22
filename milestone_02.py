import pandas as pd
import numpy as np
from scipy import stats
import os

# ============================================
# DATA LOADING & ERROR HANDLING
# ============================================
try:
    # Requirement: Load from data/ subdirectory
    df = pd.read_csv('data/finflow_users.csv')
    session_minutes = df['session_minutes'].values
    score_views = df['score_views'].values
except FileNotFoundError:
    # Requirement: Clear error message
    print("Error: The dataset 'finflow_users.csv' was not found in the 'data/' folder.")
    exit()

# ============================================
# PART 1: MOMENTS & SHAPE ANALYSIS (session_minutes)
# ============================================

# Requirement: Mean (1st) and variance (2nd central, ddof=1)
mean_minutes = np.mean(session_minutes)
variance_minutes = np.var(session_minutes, ddof=1)

# Requirement: Skewness (3rd) and Excess Kurtosis (4th)
# bias=False ensures unbiased estimators for sample data
skewness_minutes = stats.skew(session_minutes, bias=False)
kurtosis_minutes = stats.kurtosis(session_minutes, bias=False)

# ============================================
# PART 2: STANDARD DISTRIBUTIONS (MLE Fitting)
# ============================================

# Requirement: Fit Poisson to score_views (floc=0)
# MLE for Poisson is simply the mean of the data
lambda_poisson = np.mean(score_views)

# Requirement: Fit Normal to session_minutes
mu_normal, sigma_normal = stats.norm.fit(session_minutes)

# Requirement: KS Goodness-of-Fit Tests
# Note: For Poisson (discrete), we use the 'poisson' name and its parameter lambda
ks_stat_poisson, p_value_poisson = stats.kstest(score_views, 'poisson', args=(lambda_poisson,))
ks_stat_normal, p_value_normal = stats.kstest(session_minutes, 'norm', args=(mu_normal, sigma_normal))

# ============================================
# PART 3: SAMPLING DISTRIBUTIONS & CLT
# ============================================

pop_std = np.std(session_minutes, ddof=1)
sample_sizes = [10, 30, 100]
n_reps = 10000
sampling_distributions = {}
empirical_ses = {}
theoretical_ses = {}
min_n_normal = None

for n in sample_sizes:
    # Requirement: Simulate 10,000 samples for each n
    # np.random.choice mimics drawing n samples from the population
    sample_means = np.array([np.random.choice(session_minutes, size=n, replace=True).mean() for _ in range(n_reps)])
    sampling_distributions[n] = sample_means
    
    # Requirement: Calculate Empirical SE
    empirical_ses[n] = np.std(sample_means, ddof=1)
    
    # Requirement: Calculate Theoretical SE (sigma/sqrt(n))
    theoretical_ses[n] = pop_std / np.sqrt(n)
    
    # Requirement: Determine minimum n for Normality (|skew| < 0.5)
    current_skew = stats.skew(sample_means)
    if min_n_normal is None and abs(current_skew) < 0.5:
        min_n_normal = n

# ============================================
# VALIDATION CHECKS (Internal Assertions)
# ============================================
assert mean_minutes > 0, "Mean must be positive"
assert variance_minutes > 0, "Variance must be positive"
assert lambda_poisson > 0, "Poisson lambda must be positive"
assert sigma_normal > 0, "Normal sigma must be positive"

for n in sample_sizes:
    # Requirement: SE accuracy within 10% relative error
    error = abs(empirical_ses[n] - theoretical_ses[n]) / theoretical_ses[n]
    assert error < 0.1, f"SE mismatch for n={n} too high"

# ============================================
# RESULTS & INTERPRETATION
# ============================================

print("SESSION DURATION MOMENTS")
print("="*50)
print(f"Mean:     {mean_minutes:.2f} minutes")
print(f"Variance: {variance_minutes:.2f} (SD = {variance_minutes**0.5:.2f})")
print(f"Skewness: {skewness_minutes:.2f}")
print(f"Kurtosis: {kurtosis_minutes:.2f} (excess)")

print("\nSHAPE INTERPRETATION:")
# Requirement: Interpret skewness direction and kurtosis magnitude
skew_dir = "right-skewed (heavy power users)" if skewness_minutes > 0 else "left-skewed"
kurt_mag = "heavy tails (more outliers than normal)" if kurtosis_minutes > 0 else "light tails"
print(f"  Skewness ({skewness_minutes:.2f}): Data is {skew_dir}.")
print(f"  Kurtosis ({kurtosis_minutes:.2f}): Data has {kurt_mag}.")

print("\n" + "="*60)
print("DISTRIBUTION FITTING RESULTS")
print("="*60)
print(f"{'Distribution':<15} {'Parameter(s)':<25} {'KS Stat':<10} {'p-value':<10}")
print("-"*60)
print(f"Poisson         lambda = {lambda_poisson:.2f}{'':<15} {ks_stat_poisson:.3f}    {p_value_poisson:.3f}")
print(f"Normal          mu = {mu_normal:.2f}, sigma = {sigma_normal:.2f}   {ks_stat_normal:.3f}    {p_value_normal:.3f}")
print("="*60)

# Requirement: Interpret p-values (p < 0.05 indicates poor fit)
print("\nGOODNESS-OF-FIT INTERPRETATION:")
p_poisson_msg = "poor fit" if p_value_poisson < 0.05 else "adequate fit"
p_normal_msg = "poor fit" if p_value_normal < 0.05 else "adequate fit"
print(f"  Poisson fit: The p-value of {p_value_poisson:.3f} indicates a {p_poisson_msg}.")
print(f"  Normal fit: The p-value of {p_value_normal:.3f} indicates a {p_normal_msg}.")

print("\nRECOMMENDATION FOR SIMULATION MODELS:")
rec = "Normal" if p_value_normal > p_value_poisson else "Poisson"
print(f"  We recommend the {rec} distribution as it provides a higher p-value and better fits the observed data structure.")

print("\n" + "="*60)
print("CLT CONVERGENCE RESULTS")
print("="*60)
print(f"{'Sample Size (n)':<20} {'Empirical SE':<18} {'Theoretical SE':<18} {'Ratio'}")
print("-"*60)
for n in sample_sizes:
    ratio = empirical_ses[n] / theoretical_ses[n]
    print(f"{n:<20} {empirical_ses[n]:<18.2f} {theoretical_ses[n]:<18.2f} {ratio:.3f}")
print("="*60)

# Requirement: Minimum n and business recommendation
print(f"\nMinimum n for approximate Normality (|skew| < 0.5): {min_n_normal}")
print("\nBUSINESS IMPLICATION:")
print(f"  For reliable A/B test inference, use a minimum sample size of n={min_n_normal} per variant to ensure the sampling distribution of the mean is approximately Normal.")