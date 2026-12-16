# Mechanism-informed-ai-optimization-of-nanoparticles-for-enhanced-anticancer-activity
MECHANISM-INFORMED AI PREDICTION AND MULTI-OBJECTIVE OPTIMIZATION OF   NANOPARTICLE SYNTHESIS FOR ENHANCED ANTICANCER ACTIVITY 
Loads the RSM-BBD 30-run dataset (Table 6 of the paper).

┌─────────────────────────────────────────────────────────────────────┐
│  RSM-BBD Experimental Design (30 runs, Table 6)                     │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│  RSM Quadratic Model + ANOVA                                        │
│  → F-values, p-values, R², Adj R², Pred R², Adeq Precision          │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│  MI-GPR (Mechanism-Informed Gaussian Process Regression)            │
│  μ_mech(x) = domain prior (dose · thermal · nucleation)             │
│  y(x) = GP(μ_mech(x), k(x,x'))  →  returns mean μ and σ (Eq. 9–10) │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│  XGBoost Regression                                                 │
│  Regularized gradient-boosted trees (Eq. 11)                        │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Inverse-Variance Weighted Ensemble  (MI-GPR ∥ XGBoost)             │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│  MOBO (Multi-Objective Bayesian Optimization)                       │
│  • Eq. 12 — initialize dataset                                      │
│  • Eq. 13 — surrogate prediction                                    │
│  • Eq. 14 — exploration (max uncertainty)                           │
│  • Eq. 15 — exploitation (best predicted gain)                      │
│  • Eq. 16 — Pareto selection + dataset update                       │
│  • Eq. 17 — hypervolume-based convergence                           │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Optimal Synthesis Conditions (compromise Pareto point)             │
└─────────────────────────────────────────────────────────────────────┘
