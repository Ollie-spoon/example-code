# Example code and case studies for Oliver Nicholls, Imperial

## Index

- [Case Study: Diagnosing a Hidden Data-Quality Blind Spot in a Multi-Stage ML Pipeline](phd_research/case_study_hidden_data_quality_blind_spot.md)
  A write-up from my current PhD work, debugging an ML training pipeline where duplicated training data had quietly biased an upstream model that couldn't be retrained. Shows how I approach a hard problem: re-verifying a shipped fix against the real data, rejecting cheaper workarounds that didn't address the actual mechanism, and uncovering a structural blind spot by reading the source documents rather than trusting a clean summary statistic.

- [Multi-Exponential Resolvability Analysis](mit_research/multi_exponential_resolvability_analysis.ipynb)
  A JAX notebook estimating how many exponential decay rates can be resolved from a noisy signal, via a singular-value analysis of the Laplace transform (Bertero et al., 1982). It reproduces a published result, then generalises it with a vectorised SNR / dynamic-range sweep and a spacing-probability model. Demonstrates applied numerical methods and clean, efficient JAX.
