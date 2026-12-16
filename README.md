# Mechanism-informed-ai-optimization-of-nanoparticles-for-enhanced-anticancer-activity
MECHANISM-INFORMED AI PREDICTION AND MULTI-OBJECTIVE OPTIMIZATION OF   NANOPARTICLE SYNTHESIS FOR ENHANCED ANTICANCER ACTIVITY 
Loads the RSM-BBD 30-run dataset (Table 6 of the paper).

Fits RSM quadratic models and prints the ANOVA table + fit statistics (R², Adj R², Pred R², Adeq Precision).

Trains MI-GPR–XGBoost ensembles for all four responses with 5-fold cross-validation.

Runs MOBO (up to 40 iterations) and reports the optimal synthesis conditions and predicted responses.

Benchmarks against GraphTCDR, RNN-CNN, GRNs, RF-LightGBM-SHAP, RSRA-MLP-RF, and RSM.

Generates six diagnostic figures (distributions, perturbation, comparison, convergence, Pareto front, feature importance).
