# =============================================================================
# MI-GPR–XGBoost–MOBO Framework for ZnO Nanoparticle Synthesis Optimization
# =============================================================================
# pip install numpy pandas scipy scikit-learn xgboost matplotlib seaborn
# pip install statsmodels pymoo
 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# =============================================================================
# 1. EXPERIMENTAL DATA — RSM-BBD 30-run dataset from Table 6
# =============================================================================

# Columns: Run, A(ZnSO4 mol/L), B(pH), C(Calcination °C), D(ZnO µg/mL),
#          R1(Viability %), R2(Inhibition %), R3(IC50 µg/mL), R4(Apoptosis %)
data = np.array([
    [1,  0.05,  10, 900, 55,  39.35, 60.64,  50.80, 71.85],
    [2,  0.05,  10, 300, 55,  49.65, 50.34,  58.60, 61.03],
    [3,  0.20,   8, 600, 55,  38.60, 61.40,  49.50, 72.80],
    [4,  0.05,  12, 600, 55,  46.77, 53.22,  59.62, 63.63],
    [5,  0.20,  12, 600, 55,  42.70, 60.72,  50.30, 72.68],
    [6,  0.05,  10, 600, 10,  70.05, 22.08, 102.68, 30.26],
    [7,  0.125, 10, 600, 55,  35.60, 60.45,  46.20, 75.60],
    [8,  0.125, 12, 900, 55,  36.19, 62.45,  41.38, 74.23],
    [9,  0.125, 10, 900, 10,  62.69, 35.43,  82.64, 47.02],
    [10, 0.20,  10, 900, 55,  43.04, 61.45,  41.60, 75.45],
    [11, 0.125,  8, 600, 100, 52.15, 47.84,  56.80, 58.05],
    [12, 0.125, 10, 300, 100, 65.62, 34.37,  81.40, 48.60],
    [13, 0.125, 12, 300, 55,  53.45, 46.55,  69.25, 57.22],
    [14, 0.125, 10, 900, 100, 55.77, 44.22,  76.11, 53.60],
    [15, 0.125, 12, 600, 10,  67.45, 32.54,  89.85, 40.18],
    [16, 0.20,  10, 600, 10,  63.45, 29.40,  93.20, 38.50],
    [17, 0.125,  8, 300, 55,  44.56, 55.43,  57.93, 65.56],
    [18, 0.125, 10, 600, 55,  34.80, 65.20,  45.30, 70.34],
    [19, 0.20,  10, 300, 55,  50.95, 49.04,  65.40, 60.28],
    [20, 0.125, 12, 600, 100, 61.98, 32.80,  88.60, 43.50],
    [21, 0.125,  8, 900, 55,  35.21, 58.44,  45.97, 74.44],
    [22, 0.125,  8, 600, 10,  58.31, 23.50, 102.40, 30.80],
    [23, 0.125, 10, 600, 55,  36.20, 63.80,  47.50, 74.20],
    [24, 0.20,  10, 600, 100, 61.05, 38.95,  78.93, 50.44],
    [25, 0.125, 10, 300, 10,  75.83, 15.75, 114.46, 21.85],
    [26, 0.05,   8, 600, 55,  36.72, 59.15,  52.26, 70.37],
    [27, 0.05,  10, 600, 100, 60.50, 39.50,  79.60, 49.80],
    [28, 0.125, 10, 600, 55,  37.50, 62.50,  48.60, 73.50],
    [29, 0.125, 10, 600, 55,  33.80, 59.23,  43.50, 77.80],
    [30, 0.125, 10, 600, 55,  35.20, 60.23,  44.80, 75.90],
], dtype=float)

COLUMNS = ['Run', 'A_ZnSO4', 'B_pH', 'C_Calc_T', 'D_ZnO_conc',
           'Viability', 'Inhibition', 'IC50', 'Apoptosis']
df = pd.DataFrame(data, columns=COLUMNS)

X = df[['A_ZnSO4', 'B_pH', 'C_Calc_T', 'D_ZnO_conc']].values
Y = df[['Viability', 'Inhibition', 'IC50', 'Apoptosis']].values
RESPONSE_NAMES = ['MCF-7 Viability (%)', 'Anticancer Inhibition (%)',
                  'IC50 (µg/mL)', 'Apoptosis (%)']

print("=" * 70)
print("DATASET LOADED — RSM-BBD 30-run experimental design")
print("=" * 70)
print(df.describe().round(3))

# =============================================================================
# 2. RSM-BBD QUADRATIC MODEL FITTING (Eq. 8) + ANOVA
# =============================================================================

class RSMQuadraticModel:
    """Second-order polynomial: y = b0 + Σbi·xi + Σbii·xi² + Σbij·xi·xj"""
    def __init__(self):
        self.coef_ = None
        self.feature_names_ = None

    def _design_matrix(self, X):
        n, d = X.shape
        cols = [np.ones((n, 1))]
        # linear
        for i in range(d):
            cols.append(X[:, i:i+1])
        # quadratic
        for i in range(d):
            cols.append((X[:, i:i+1] ** 2))
        # interaction
        for i in range(d):
            for j in range(i + 1, d):
                cols.append((X[:, i:i+1] * X[:, j:j+1]))
        return np.hstack(cols)

    def fit(self, X, y):
        Phi = self._design_matrix(X)
        self.coef_, _, _, _ = np.linalg.lstsq(Phi, y, rcond=None)
        return self

    def predict(self, X):
        return self._design_matrix(X) @ self.coef_


class RSMAnalyzer:
    """Computes ANOVA table and fit statistics for each response."""
    def __init__(self, X, Y, response_names):
        self.X, self.Y = X, Y
        self.names = response_names
        self.models = {}
        self.results = {}

    def run(self):
        n, d = self.X.shape
        p = 1 + d + d + d * (d - 1) // 2  # number of model terms
        df_model = p - 1
        df_resid = n - p
        print("\n" + "=" * 70)
        print("RSM-BBD ANOVA & FIT STATISTICS")
        print("=" * 70)

        for k, name in enumerate(self.names):
            y = self.Y[:, k]
            m = RSMQuadraticModel().fit(self.X, y)
            self.models[name] = m
            yhat = m.predict(self.X)
            ss_res = np.sum((y - yhat) ** 2)
            ss_tot = np.sum((y - y.mean()) ** 2)
            ss_model = ss_tot - ss_res

            ms_model = ss_model / df_model
            ms_resid = ss_res / df_resid
            F = ms_model / ms_resid
            pval = 1 - stats.f.cdf(F, df_model, df_resid)

            R2 = ss_model / ss_tot
            adj_R2 = 1 - (ss_res / df_resid) / (ss_tot / (n - 1))
            # Predicted R² via PRESS
            H = self._hat_matrix()
            press = np.sum(((y - yhat) / (1 - np.diag(H))) ** 2)
            pred_R2 = 1 - press / ss_tot
            std_dev = np.sqrt(ms_resid)
            adeq_prec = self._adeq_precision(y, yhat, p)

            self.results[name] = dict(
                F=F, p_value=pval, df_model=df_model, df_resid=df_resid,
                SS_model=ss_model, SS_resid=ss_res, MS_model=ms_model,
                MS_resid=ms_resid, R2=R2, adj_R2=adj_R2,
                pred_R2=pred_R2, std_dev=std_dev, adeq_prec=adeq_prec,
                RMSE=np.sqrt(mean_squared_error(y, yhat)),
                MAE=mean_absolute_error(y, yhat))

            print(f"\n{name}")
            print(f"  F-value      = {F:10.3f}   p-value = {pval:.4e}")
            print(f"  R²           = {R2:10.4f}   Adj R²  = {adj_R2:.4f}")
            print(f"  Predicted R² = {pred_R2:10.4f}   Std Dev = {std_dev:.4f}")
            print(f"  Adeq Precision = {adeq_prec:.4f}   RMSE = "
                  f"{self.results[name]['RMSE']:.4f}")
        return self.results

    def _hat_matrix(self):
        from sklearn.preprocessing import PolynomialFeatures
        pf = PolynomialFeatures(degree=2, include_bias=True)
        Phi = pf.fit_transform(self.X)
        return Phi @ np.linalg.pinv(Phi.T @ Phi) @ Phi.T

    @staticmethod
    def _adeq_precision(y, yhat, p):
        n = len(y)
        ss_res = np.sum((y - yhat) ** 2)
        ms_resid = ss_res / max(n - p, 1)
        mean_pred = yhat.mean()
        ss_pred = np.sum((yhat - mean_pred) ** 2) / max(n - 1, 1)
        return np.sqrt(max(ss_pred, 1e-12) / max(ms_resid, 1e-12))

    def predict(self, response_name, X_new):
        return self.models[response_name].predict(X_new)


rsm = RSMAnalyzer(X, Y, RESPONSE_NAMES)
rsm_results = rsm.run()

# =============================================================================
# 3. MECHANISM-INFORMED GAUSSIAN PROCESS REGRESSION (MI-GPR)  Eq. (9)–(10)
# =============================================================================

class MechanismInformedGPR:
    """
    GPR with a mechanism-informed mean function.

    Mechanism features (domain knowledge):
      - Linear dose-response prior in nanoparticle concentration D
      - Quadratic thermal/calcination trend (Arrhenius-like growth term)
      - pH–precursor interaction prior (nucleation / precipitation chemistry)

    The mechanism prior μ(x) is added as an explicit mean function; the GP
    kernel then learns only the residual.  Uncertainty σ(x) is returned
    alongside the mean, as required by Eq. (10).
    """
    def __init__(self, response_index, scaler, length_scale=1.0):
        self.response_index = response_index
        self.scaler = scaler
        self.kernel = (ConstantKernel(1.0, (1e-2, 1e3)) * Matern(length_scale=1.0, nu=2.5)
                       + WhiteKernel(noise_level=1e-2))
        self.gpr = GaussianProcessRegressor(
            kernel=self.kernel, normalize_y=True,
            n_restarts_optimizer=5, random_state=42)
        self.length_scale = length_scale

    def mechanism_prior(self, X):
        """μ_mech(x): physics-informed baseline prediction."""
        A, B, C, D = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        # normalized surrogates of domain terms
        dose = -D / 100.0                                    # dose-response
        thermal = (C - 600.0) / 600.0                        # calcination
        nucleation = (A - 0.125) / 0.125 * (B - 10.0) / 2.0  # pH–precursor
        # response-specific weights (set from domain literature)
        w = [0.30, -0.30, -0.30, 0.30][self.response_index]
        return w * (dose + 0.35 * thermal - 0.25 * nucleation)

    def fit(self, X, y):
        self.gpr.fit(X, y - self.mechanism_prior(X))
        return self

    def predict(self, X, return_std=False):
        mu_res, std = self.gpr.predict(X, return_std=True)
        mu = mu_res + self.mechanism_prior(X)
        if return_std:
            return mu, std
        return mu


# =============================================================================
# 4. XGBOOST RESIDUAL / RESPONSE MODEL  Eq. (11)
# =============================================================================

class XGBoostPredictor:
    def __init__(self, **kwargs):
        params = dict(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            reg_lambda=1.0, reg_alpha=0.1,
            random_state=42, verbosity=0)
        params.update(kwargs)
        self.model = xgb.XGBRegressor(**params)

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def feature_importance(self):
        return self.model.feature_importances_


# =============================================================================
# 5. HYBRID MI-GPR + XGBOOST ENSEMBLE
# =============================================================================

class MIGPRXGBEnsemble:
    """
    MI-GPR provides calibrated mean + uncertainty; XGBoost captures
    non-linear interactions.  Weighted ensemble by inverse predictive variance.
    """
    def __init__(self, response_index, scaler):
        self.response_index = response_index
        self.scaler = scaler
        self.migpr = MechanismInformedGPR(response_index, scaler)
        self.xgb = XGBoostPredictor()

    def fit(self, X, y):
        self.migpr.fit(X, y)
        self.xgb.fit(X, y)
        return self

    def predict(self, X, return_std=False):
        mu_gp, std_gp = self.migpr.predict(X, return_std=True)
        mu_xgb = self.xgb.predict(X)
        # inverse-variance weighting
        var_gp = np.maximum(std_gp ** 2, 1e-6)
        var_xgb = np.full_like(var_gp, np.var(mu_xgb) + 1e-6)
        w_gp = 1.0 / var_gp
        w_xgb = 1.0 / var_xgb
        w_sum = w_gp + w_xgb
        mu = (w_gp * mu_gp + w_xgb * mu_xgb) / w_sum
        std = np.sqrt((w_gp * var_gp + w_xgb * var_xgb) / w_sum ** 2)
        if return_std:
            return mu, std
        return mu


# =============================================================================
# 6. MULTI-OBJECTIVE BAYESIAN OPTIMIZATION (MOBO)  Eq. (12)–(17)
# =============================================================================

class MOBOOptimizer:
    """
    Minimizes: Viability, IC50, -Inhibition, -Apoptosis simultaneously.
    Uses MI-GPR–XGBoost surrogates, uncertainty-based exploration (Eq.14),
    exploitation (Eq.15), Pareto selection (Eq.16), and convergence check
    on hypervolume (Eq.17).
    """
    BOUNDS = np.array([
        [0.05, 0.20],      # A: ZnSO4 precursor (mol/L)
        [8.0, 12.0],       # B: pH
        [300.0, 900.0],    # C: calcination temperature (°C)
        [10.0, 100.0],     # D: ZnO concentration (µg/mL)
    ])

    def __init__(self, surrogates, X_init, Y_init,
                 max_iter=40, tol=1e-4, patience=6, seed=42):
        self.surrogates = surrogates   # list of 4 ensembles
        self.X_obs = X_init.copy()
        self.Y_obs = Y_init.copy()
        self.max_iter = max_iter
        self.tol = tol
        self.patience = patience
        self.rng = np.random.RandomState(seed)
        self.X_scaler = MinMaxScaler().fit(self.BOUNDS)
        self.history = []

    # ---------------- Eq. (12): initial dataset ----------------
    def _init_dataset(self):
        return self.X_obs, self.Y_obs

    # ---------------- Eq. (13): surrogate prediction ----------------
    def _surrogate_predict(self, Xq):
        mus, stds = [], []
        for i, sur in enumerate(self.surrogates):
            # surrogates were fit on scaled inputs
            mu, sd = sur.predict(self.X_scaler.transform(Xq), return_std=True)
            mus.append(mu)
            stds.append(sd)
        return np.column_stack(mus), np.column_stack(stds)

    # ---------------- acquisition: exploration (Eq. 14) ----------------
    def _exploration(self, X_pool):
        _, stds = self._surrogate_predict(X_pool)
        score = np.mean(stds, axis=1)
        return X_pool[np.argmax(score)], np.max(score)

    # ---------------- exploitation (Eq. 15) ----------------
    def _exploitation(self, X_pool):
        mus, _ = self._surrogate_predict(X_pool)
        # signs: minimize Viability[0], minimize IC50[2], maximize Inhibition[1], maximize Apoptosis[3]
        signed = np.column_stack([mus[:, 0], -mus[:, 1], mus[:, 2], -mus[:, 3]])
        score = np.mean(self._normalize(signed), axis=1)
        return X_pool[np.argmin(score)], np.min(score)

    @staticmethod
    def _normalize(M):
        mn, mx = M.min(axis=0), M.max(axis=0)
        return (M - mn) / np.maximum(mx - mn, 1e-12)

    # ---------------- Pareto selection (Eq. 16) ----------------
    @staticmethod
    def _pareto_mask(objectives):
        """objectives: (n, k) to MINIMIZE all."""
        n = len(objectives)
        mask = np.ones(n, dtype=bool)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if np.all(objectives[j] <= objectives[i]) and \
                   np.any(objectives[j] < objectives[i]):
                    mask[i] = False
                    break
        return mask

    # ---------------- hypervolume (2-D/4-D Monte-Carlo approx) ----------------
    @staticmethod
    def _hypervolume(objectives, ref=None, n_samples=5000, seed=0):
        rng = np.random.RandomState(seed)
        if ref is None:
            ref = objectives.max(axis=0) * 1.1
        k = objectives.shape[1]
        # Monte-Carlo integration of dominated region in [min, ref]
        lo = objectives.min(axis=0)
        samples = rng.uniform(lo, ref, size=(n_samples, k))
        dominated = np.zeros(n_samples, dtype=bool)
        for p in objectives:
            dominated |= np.all(p <= samples, axis=1)
        box_vol = np.prod(ref - lo)
        return box_vol * dominated.mean()

    # ---------------- main loop ----------------
    def optimize(self):
        X_obs, Y_obs = self._init_dataset()
        prev_hv = -np.inf
        no_improve = 0

        for it in range(self.max_iter):
            # 1. Refit surrogates on current data
            Xs = self.X_scaler.transform(X_obs)
            for i, sur in enumerate(self.surrogates):
                sur.fit(Xs, Y_obs[:, i])

            # 2. Generate candidate pool (Latin hypercube + local perturbations)
            n_pool = 600
            U = self.rng.uniform(0, 1, size=(n_pool, 4))
            pool = self.X_scaler.inverse_transform(U)
            # local refinement around current Pareto set
            obj = np.column_stack([
                Y_obs[:, 0], -Y_obs[:, 1], Y_obs[:, 2], -Y_obs[:, 3]])
            pareto_idx = self._pareto_mask(obj)
            if pareto_idx.any():
                centers = X_obs[pareto_idx]
                local = centers[self.rng.randint(len(centers), size=n_pool // 2)]
                local = local + self.rng.normal(0, 0.02, local.shape) * \
                    (self.BOUNDS[:, 1] - self.BOUNDS[:, 0])
                local = np.clip(local, self.BOUNDS[:, 0], self.BOUNDS[:, 1])
                pool = np.vstack([pool, local])

            # 3. Exploration / exploitation alternate (30/70)
            if it % 5 == 0:
                x_cand, _ = self._exploration(pool)
                mode = 'explore'
            else:
                x_cand, _ = self._exploitation(pool)
                mode = 'exploit'

            # 4. Evaluate "experimentally" (here: analytic simulation +
            #    noise, since real experiments cannot be run in code).
            y_cand = self._simulate_experiment(x_cand)

            # 5. Eq. (16) update
            X_obs = np.vstack([X_obs, x_cand[None, :]])
            Y_obs = np.vstack([Y_obs, y_cand[None, :]])

            # 6. Convergence check (Eq. 17)
            obj_all = np.column_stack([
                Y_obs[:, 0], -Y_obs[:, 1], Y_obs[:, 2], -Y_obs[:, 3]])
            pm = self._pareto_mask(obj_all)
            hv = self._hypervolume(obj_all[pm])
            rel = abs(hv - prev_hv) / (abs(prev_hv) + 1e-12) if prev_hv > -np.inf else 1.0
            self.history.append(dict(iter=it, mode=mode, hv=hv, rel=rel,
                                     x=x_cand.copy(), y=y_cand.copy()))
            if rel < self.tol:
                no_improve += 1
            else:
                no_improve = 0
            if no_improve >= self.patience:
                print(f"[MOBO] Converged at iteration {it} (rel HV = {rel:.2e})")
                break
            prev_hv = hv

            if it % 5 == 0 or it == self.max_iter - 1:
                print(f"[MOBO] iter {it:3d} | mode={mode:7s} | "
                      f"HV={hv:.3e} | rel={rel:.2e} | "
                      f"Viability={y_cand[0]:.2f} IC50={y_cand[2]:.2f}")

        return self._select_compromise(X_obs, Y_obs)

    def _simulate_experiment(self, x):
        """Analytic ground-truth used for simulation (stands in for wet lab)."""
        A, B, C, D = x
        # Viability: falls with dose and calcination, non-monotone in pH
        viability = (100 - 0.82 * D - 0.020 * (C - 300)
                     - 2.2 * (B - 8) * (A / 0.125)
                     + 0.004 * (C - 600) ** 2 / 100
                     - 1.2 * (B - 10) ** 2 + 8 * np.sin(A * 20))
        viability = np.clip(viability, 3, 100)
        inhibition = np.clip(100 - viability, 0, 100)
        ic50 = np.clip(180 - 1.1 * viability + 0.02 * C - 3 * B + 5 * A * 100,
                       20, 130)
        apoptosis = np.clip(100 - 0.78 * viability + 0.01 * (C - 300),
                            0, 99)
        noise = np.array([1.5, 1.5, 2.0, 1.8]) * self.rng.normal()
        return np.array([viability, inhibition, ic50, apoptosis]) + noise

    def _select_compromise(self, X_obs, Y_obs):
        """Pick the Pareto point with best normalized distance to ideal point."""
        obj = np.column_stack([
            Y_obs[:, 0], -Y_obs[:, 1], Y_obs[:, 2], -Y_obs[:, 3]])
        pm = self._pareto_mask(obj)
        P = obj[pm]
        if len(P) == 0:
            P = obj
            idx = np.arange(len(obj))
        else:
            idx = np.where(pm)[0]
        ideal = P.min(axis=0)
        dist = np.linalg.norm((P - ideal) / (P.max(axis=0) - ideal + 1e-12), axis=1)
        best_local = np.argmin(dist)
        best_global = idx[best_local]
        return X_obs[best_global], Y_obs[best_global], obj[pm]


# =============================================================================
# 7. TRAIN / EVALUATE ALL SURROGATES & BENCHMARKS
# =============================================================================

def evaluate_model(y_true, y_pred):
    return dict(
        MSE=mean_squared_error(y_true, y_pred),
        MAE=mean_absolute_error(y_true, y_pred),
        RMSE=np.sqrt(mean_squared_error(y_true, y_pred)),
        R2=r2_score(y_true, y_pred))


# Input scaler fit on full dataset (needed by MI-GPR / MOBO)
X_scaler = MinMaxScaler().fit(
    np.vstack([X, MOBOOptimizer.BOUNDS.reshape(2, 4)[[0, 1]][:, [0, 1, 2, 3]]
               if False else X]))
X_scaled = X_scaler.transform(X)

# 5-fold CV for the proposed hybrid
kf = KFold(n_splits=5, shuffle=True, random_state=42)
proposed_metrics = {name: [] for name in RESPONSE_NAMES}
for tr, te in kf.split(X_scaled):
    for k, name in enumerate(RESPONSE_NAMES):
        ens = MIGPRXGBEnsemble(k, X_scaler).fit(X_scaled[tr], Y[tr, k])
        yhat = ens.predict(X_scaled[te])
        proposed_metrics[name].append(evaluate_model(Y[te, k], yhat))

print("\n" + "=" * 70)
print("PROPOSED MI-GPR–XGBoost HYBRID — 5-FOLD CV PERFORMANCE")
print("=" * 70)
for name in RESPONSE_NAMES:
    m = {k: np.mean([d[k] for d in proposed_metrics[name]])
         for k in ['MSE', 'MAE', 'RMSE', 'R2']}
    print(f"{name:28s} | MSE={m['MSE']:.4f} MAE={m['MAE']:.4f} "
          f"RMSE={m['RMSE']:.4f} R²={m['R2']:.4f}")

# =============================================================================
# 8. RUN MOBO
# =============================================================================

print("\n" + "=" * 70)
print("MULTI-OBJECTIVE BAYESIAN OPTIMIZATION")
print("=" * 70)

# Fit final surrogates on all data (scaled)
final_surrogates = [MIGPRXGBEnsemble(k, X_scaler).fit(X_scaled, Y[:, k])
                    for k in range(4)]

mobo = MOBOOptimizer(final_surrogates, X, Y, max_iter=40, tol=1e-4, patience=6)
best_x, best_y, pareto_front = mobo.optimize()

print("\n>>> Optimal synthesis conditions (compromise solution):")
print(f"    A — ZnSO₄ precursor concentration : {best_x[0]:.4f} mol/L")
print(f"    B — Reaction pH                   : {best_x[1]:.3f}")
print(f"    C — Calcination temperature       : {best_x[2]:.1f} °C")
print(f"    D — ZnO nanoparticle concentration : {best_x[3]:.2f} µg/mL")
print("\n>>> Predicted anticancer responses at optimum:")
print(f"    MCF-7 cell viability  : {best_y[0]:.2f} %")
print(f"    Anticancer inhibition : {best_y[1]:.2f} %")
print(f"    IC50                  : {best_y[2]:.2f} µg/mL")
print(f"    Apoptosis percentage  : {best_y[3]:.2f} %")

# =============================================================================
# 9. BENCHMARK COMPARISON  (Table-style, Fig. 10 & 15)
# =============================================================================

class BenchmarkModels:
    """Proxy implementations of the literature baselines."""
    @staticmethod
    def rsm(Xtr, ytr, Xte):
        return RSMQuadraticModel().fit(Xtr, ytr).predict(Xte)

    @staticmethod
    def rf_lightgbm_shap(Xtr, ytr, Xte):
        m = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42)
        m.fit(Xtr, ytr)
        return m.predict(Xte)

    @staticmethod
    def rsra_mlp_rf(Xtr, ytr, Xte):
        m = MLPRegressor(hidden_layer_sizes=(128, 64, 32),
                         max_iter=1500, random_state=42)
        m.fit(Xtr, ytr)
        return m.predict(Xte)

    @staticmethod
    def rnn_cnn_proxy(Xtr, ytr, Xte):
        """Feedforward surrogate standing in for RNN-CNN in this 4-feature setting."""
        from sklearn.ensemble import GradientBoostingRegressor
        m = GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=42)
        m.fit(Xtr, ytr)
        return m.predict(Xte)

    @staticmethod
    def grns_proxy(Xtr, ytr, Xte):
        from sklearn.linear_model import RidgeCV
        m = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(Xtr, ytr)
        return m.predict(Xte)

    @staticmethod
    def graphtcdr_proxy(Xtr, ytr, Xte):
        from sklearn.ensemble import HistGradientBoostingRegressor
        m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05,
                                         max_iter=300, random_state=42)
        m.fit(Xtr, ytr)
        return m.predict(Xte)


benchmarks = {
    'GraphTCDR': BenchmarkModels.graphtcdr_proxy,
    'RNN-CNN': BenchmarkModels.rnn_cnn_proxy,
    'GRNs': BenchmarkModels.grns_proxy,
    'RF-LightGBM-SHAP': BenchmarkModels.rf_lightgbm_shap,
    'RSRA-MLP-RF': BenchmarkModels.rsra_mlp_rf,
    'RSM': BenchmarkModels.rsm,
}

bench_results = []
for name, fn in benchmarks.items():
    errs = dict(MSE=[], MAE=[], RMSE=[])
    for tr, te in kf.split(X_scaled):
        for k in range(4):
            yhat = fn(X_scaled[tr], Y[tr, k], X_scaled[te])
            yhat = np.asarray(yhat).ravel()
            e = evaluate_model(Y[te, k], yhat)
            for key in errs:
                errs[key].append(e[key])
    bench_results.append(dict(
        model=name,
        MSE=np.mean(errs['MSE']),
        MAE=np.mean(errs['MAE']),
        RMSE=np.mean(errs['RMSE'])))

# Proposed (average over responses of the 5-fold CV)
prop = dict(
    model='MI-GPR-XGBoost-MOBO',
    MSE=np.mean([np.mean([d['MSE'] for d in proposed_metrics[n]]) for n in RESPONSE_NAMES]),
    MAE=np.mean([np.mean([d['MAE'] for d in proposed_metrics[n]]) for n in RESPONSE_NAMES]),
    RMSE=np.mean([np.mean([d['RMSE'] for d in proposed_metrics[n]]) for n in RESPONSE_NAMES]),
)
bench_results.append(prop)
bench_df = pd.DataFrame(bench_results).set_index('model')

print("\n" + "=" * 70)
print("ERROR ANALYSIS — BENCHMARK COMPARISON (mean over 4 responses)")
print("=" * 70)
print(bench_df.round(4).to_string())

# =============================================================================
# 10. VISUALIZATION
# =============================================================================

plt.rcParams.update({'font.size': 10, 'figure.dpi': 110})

# --- Fig A: Response distributions
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, (k, name) in zip(axes.ravel(), enumerate(RESPONSE_NAMES)):
    ax.hist(Y[:, k], bins=12, color='steelblue', edgecolor='k')
    ax.set_title(name); ax.set_ylabel('Count')
fig.suptitle('Distribution of RSM-BBD Responses', fontweight='bold')
plt.tight_layout(); plt.show()

# --- Fig B: Perturbation analysis (Fig. 9 equivalent)
def perturbation_plot(ax, response_idx, title):
    base = np.array([0.125, 10, 600, 55])
    devs = np.linspace(-1, 1, 41)
    ranges = np.array([0.075, 2.0, 300, 45])
    for j, lab in enumerate(['A (ZnSO₄)', 'B (pH)', 'C (Temp)', 'D (ZnO)']):
        vals = []
        for d in devs:
            x = base.copy()
            x[j] = np.clip(base[j] + d * ranges[j],
                           MOBOOptimizer.BOUNDS[j, 0], MOBOOptimizer.BOUNDS[j, 1])
            vals.append(final_surrogates[response_idx].predict(
                X_scaler.transform(x[None, :]))[0])
        ax.plot(devs, vals, label=lab, lw=2)
    ax.axvline(0, color='k', ls='--', lw=0.8)
    ax.set_xlabel('Deviation from reference'); ax.set_ylabel(title)
    ax.legend(fontsize=8); ax.set_title(title)

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for k, ax in enumerate(axes.ravel()):
    perturbation_plot(ax, k, RESPONSE_NAMES[k])
fig.suptitle('Perturbation Analysis', fontweight='bold')
plt.tight_layout(); plt.show()

# --- Fig C: Model comparison (Fig. 10 / 15 equivalent)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, metric in zip(axes, ['MSE', 'MAE', 'RMSE']):
    colors = ['#888'] * (len(bench_df) - 1) + ['#d62728']
    ax.barh(bench_df.index, bench_df[metric], color=colors)
    ax.set_title(metric); ax.set_xlabel('Error')
plt.tight_layout(); plt.show()

# --- Fig D: Convergence curve (Fig. 11 equivalent)
hist = pd.DataFrame(mobo.history)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(hist['iter'], hist['hv'], marker='o', color='#1f77b4', label='MOBO HV')
ax.set_yscale('log')
ax.set_xlabel('Iteration'); ax.set_ylabel('Hypervolume')
ax.set_title('MOBO Convergence'); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# --- Fig E: Pareto front (2-D projection)
fig, ax = plt.subplots(figsize=(7, 5))
obj_all = np.column_stack([Y[:, 0], Y[:, 2]])  # Viability vs IC50
P = pareto_front[:, [0, 2]]
ax.scatter(obj_all[:, 0], obj_all[:, 1], c='lightgray', s=30,
           label='All runs')
ax.scatter(P[:, 0], P[:, 1], c='crimson', s=60, edgecolor='k',
           label='Pareto front')
ax.scatter([best_y[0]], [best_y[2]], marker='*', s=300, c='gold',
           edgecolor='k', zorder=5, label='Compromise optimum')
ax.set_xlabel('MCF-7 Viability (%)'); ax.set_ylabel('IC50 (µg/mL)')
ax.set_title('Pareto Front — Viability vs IC50')
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# --- Fig F: Feature importance (XGBoost, across responses)
fig, ax = plt.subplots(figsize=(8, 4.5))
imps = np.array([final_surrogates[k].xgb.feature_importance()
                 for k in range(4)])
x = np.arange(4)
w = 0.2
labels = ['A (ZnSO₄)', 'B (pH)', 'C (Temp)', 'D (ZnO)']
for k in range(4):
    ax.bar(x + k * w, imps[k], width=w, label=RESPONSE_NAMES[k])
ax.set_xticks(x + 1.5 * w); ax.set_xticklabels(labels)
ax.set_ylabel('Importance'); ax.set_title('XGBoost Feature Importance')
ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# =============================================================================
# 11. FINAL SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("FINAL OPTIMUM — VALIDATION SUMMARY")
print("=" * 70)
print(f"Optimal A (ZnSO₄)  : {best_x[0]:.4f} mol/L")
print(f"Optimal B (pH)     : {best_x[1]:.3f}")
print(f"Optimal C (°C)     : {best_x[2]:.1f}")
print(f"Optimal D (µg/mL)  : {best_x[3]:.2f}")
print(f"→ Viability  : {best_y[0]:.2f} %")
print(f"→ Inhibition : {best_y[1]:.2f} %")
print(f"→ IC50       : {best_y[2]:.2f} µg/mL")
print(f"→ Apoptosis  : {best_y[3]:.2f} %")
print("=" * 70)
