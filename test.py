import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import minimize
from scipy.stats import chi2
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from models.hodge_regression import HodgeLogisticRegression
from sklearn.metrics import (roc_curve, roc_auc_score,
                             precision_recall_curve, average_precision_score, confusion_matrix)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

from utils.graph import build_tryptophan_incidence, plot_tryptophan_hodge


# Experiment settings
reference_cohort, external_cohort = 'STORI', 'SPARE'
horizon = 364
n_repeats, n_boot = 25, 1000
C_grid = np.geomspace(1e-3, 10.0, 25)  # inverse L2 penalty (smaller C = stronger shrinkage)

selection_metric = 'ipcw_ap'  # 'ipcw_brier', 'ipcw_auc', 'c_index', or 'ipcw_ap'
selection_rule = 'minimum'    # 'minimum' or 'one_se'

assert selection_metric in ('ipcw_brier', 'ipcw_auc', 'c_index', 'ipcw_ap')
assert selection_rule in ('minimum', 'one_se')

# Harmonized input, baseline CD selection, right-censoring & 7 clinical covariates
metabolites = [
    'Picolinic acid', 'Quinolinic acid', '3-OH-Kynurenine', 'Serotonine', '5-OH-Tryptophane',
    'Kynurenine', '3-OH-Anthranilic acid', 'Tryptamine', 'Tryptophane', '5-OH-Indole acetic acid',
    'Indole-3-Sulfate', 'N-acetyl-serotonine', 'Xanthurenic acid', 'Indole-3-acetamide',
    'Kynurenic acid', 'Indole-3-Aldehyde', 'Indole-3-Acetic acid', 'Indole-3-propionic acid'
]
data = pd.read_csv('data/trypibd_harmonized.csv')


def extract_survival(df, cohort_name):
    """Return (time_days, event_indicator, valid_mask) preserving right censoring."""
    if cohort_name == 'Suivitheque_2':
        time = pd.to_numeric(df['loc_time_days'], errors='coerce')
        event = pd.to_numeric(df['loc_event'], errors='coerce')
    else:
        t_rel = pd.to_numeric(df['time_incl_relapse'], errors='coerce')
        t_cens = (pd.to_datetime(df['DATCENS'], errors='coerce')
                  - pd.to_datetime(df['DATINC'], errors='coerce')).dt.days
        time = t_rel.fillna(t_cens)
        event = t_rel.notna().astype(float)
    valid = time.notna() & event.notna() & (time > 0)
    return time.to_numpy(dtype=float), event.to_numpy(dtype=float), valid.to_numpy()


def extract_clinical(df):
    """Harmonize the 7 baseline clinical covariates across STORI, SPARE, and Suivitheque_2."""
    out = pd.DataFrame(index=df.index)
    out['Age'] = pd.to_numeric(df.get('AGEINC'), errors='coerce')
    out['Sex'] = df['SEXE'].apply(lambda x: 1. if x == 'Female' else 0.)
    out['Loc1'] = 1*(df['Location'] == 'L1')
    out['Loc2'] = 1*(df['Location'] == 'L2')
    out['Perineal'] = 1*(df['PERINEAL'] == "Yes")
    out['log(1+CRP)'] = np.log1p(np.maximum(pd.to_numeric(df.get('CRPUS0'), errors='coerce'), 0))
    #out['Hemoglobin'] = pd.to_numeric(df.get('HBJ0'), errors='coerce')
    #out['Platelets'] = pd.to_numeric(df.get('PLAQJ0_clean'), errors='coerce')
    fum_col = 'FUMACT_clean' if 'FUMACT_clean' in df.columns else 'FUMACT'
    out['Active smoking'] = df[fum_col].astype(str).str.strip().str.lower().isin(
        ['active', 'yes', '1', '1.0', 'true', 'oui']).astype(float)
    #ulc_col = 'ULCER_clean' if 'ULCER_clean' in df.columns else 'ULCER'
    #out['Endoscopic ulcers'] = df[ulc_col].astype(str).str.strip().str.lower().isin(['yes', '1', '1.0', 'true', 'oui']).astype(float)
    return out


cohorts, X_met, X_clin, surv = {}, {}, {}, {}
for name in [reference_cohort, external_cohort]:
    df = data[data['cohort'] == name].copy()
    if name == 'STORI':
        df['week_number'] = df['week_number'].fillna('W0')
    if name == 'Suivitheque_2':
        df['week_number'] = df['s2_first_sample'].apply(lambda x: 'W0' if x == 1 else 'FUTURE')
    df = df[df['week_number'].isin(['W0']) & (df['type_MICI'] == 'CD')].copy()
    n_raw = len(df)
    if 'sample_status' in df.columns:
        df = df[df['sample_status'] == 'included'].copy()
    t_all, e_all, valid = extract_survival(df, name)
    df = df.iloc[valid].set_index('patient_uid')
    t_all, e_all = t_all[valid], e_all[valid].astype(int)
    assert len(df) == df.index.nunique() and len(df) > 0
    if len(df) < n_raw:
        print(f'{name}: kept {len(df)}/{n_raw} baseline CD patients (dropped {n_raw - len(df)} excluded/missing follow-up)')
    cohorts[name] = df
    x = df[metabolites].astype(float)
    assert np.isfinite(x.to_numpy()).all() and (x > 0).all().all()
    logs = np.log(x)
    X_met[name] = logs.sub(logs.mean(axis=1), axis=0)
    X_clin[name] = extract_clinical(df)
    surv[name] = (t_all, e_all)

assert not cohorts[reference_cohort].index.intersection(cohorts[external_cohort].index).size
clinical_names = list(X_clin[reference_cohort].columns)
Z_clin_tr, Z_clin_te = X_clin[reference_cohort].to_numpy(), X_clin[external_cohort].to_numpy()
Z_met_tr, Z_met_te = X_met[reference_cohort].to_numpy(), X_met[external_cohort].to_numpy()
Z_all_tr = np.hstack([Z_met_tr, Z_clin_tr])
Z_all_te = np.hstack([Z_met_te, Z_clin_te])
t_train, e_train = surv[reference_cohort]
t_test, e_test = surv[external_cohort]
e_train_1y = ((e_train == 1) & (t_train <= horizon)).astype(int)

rows = {}
for name, (tt, ee) in surv.items():
    ut = np.sort(np.unique(tt[(ee == 1) & (tt <= horizon)]))
    s_h = np.prod([1.0 - np.sum((tt == u) & (ee == 1)) / np.sum(tt >= u) for u in ut]) if len(ut) else 1.0
    rows[name] = {
        'Patients': len(tt),
        f'Relapses ≤{horizon}d': int(((ee == 1) & (tt <= horizon)).sum()),
        f'Censored <{horizon}d': int(((ee == 0) & (tt < horizon)).sum()),
        f'KM {horizon}d relapse incidence': 1.0 - s_h,
        'Missing clinical data': int(X_clin[name].isna().sum().sum()),
    }
print(f'{reference_cohort} → {external_cohort} | 18 CLR metabolites + {len(clinical_names)} clinical covariates')

# Computing metabolomic graph
B_G, edges, resistances = build_tryptophan_incidence(metabolites, reduction='kron')

# Survival/IPCW utilities, leakage-free IPCW Ridge-LogReg wrapper, and 1D Breslow trajectory mapper

def km_curve(time, event):
    ut = np.sort(np.unique(time))
    sp = np.ones(len(ut))
    s = 1.0
    for k, u in enumerate(ut):
        r = np.sum(time >= u)
        d = np.sum((time == u) & (event == 1))
        if r > 0:
            s *= 1.0 - d / r
        sp[k] = s
    return np.r_[0.0, ut], np.r_[1.0, sp]


def km_eval(kt, ks, q, left=False):
    idx = np.clip(np.searchsorted(kt, q, side='left' if left else 'right') - 1, 0, len(ks) - 1)
    return ks[idx]


def ipcw_horizon(time, event, T):
    gt, gs = km_curve(time, 1 - event)
    is_case = (event == 1) & (time <= T)
    is_ctrl = time > T
    known = is_case | is_ctrl
    w = np.zeros(len(time), dtype=float)
    if is_case.any():
        w[is_case] = 1.0 / np.maximum(km_eval(gt, gs, time[is_case], left=True), 1e-6)
    if is_ctrl.any():
        w[is_ctrl] = 1.0 / np.maximum(km_eval(gt, gs, np.full(is_ctrl.sum(), T), left=False), 1e-6)
    return is_case[known].astype(int), w[known], known


def admin_censor(time, event, T):
    return np.minimum(time, T), ((event == 1) & (time <= T)).astype(int)


def harrell_c_index(time, event, risk):
    c = t = m = 0.0
    for i in range(len(time)):
        if event[i] != 1:
            continue
        mk = time > time[i]
        m += mk.sum()
        c += np.sum(risk[i] > risk[mk])
        t += np.sum(risk[i] == risk[mk])
    return (c + 0.5 * t) / m if m > 0 else np.nan


def logrank_test(time, event, group):
    ut = np.sort(np.unique(time[event == 1]))
    O1 = E1 = V1 = 0.0
    for u in ut:
        n1, n0 = np.sum((time >= u) & (group == 1)), np.sum((time >= u) & (group == 0))
        n = n1 + n0
        if n <= 1:
            continue
        d1, d = np.sum((time == u) & (event == 1) & (group == 1)), np.sum((time == u) & (event == 1))
        O1 += d1
        E1 += d * (n1 / n)
        V1 += (n1 * n0 * d * (n - d)) / (n * n * (n - 1))
    stat = (O1 - E1) ** 2 / V1 if V1 > 0 else 0.0
    return stat, float(chi2.sf(stat, df=1))


def fit_ipcw_logreg(Z, time, event, C, T, n_met=18):
    """Fit IPCW L2-LogReg; project ONLY the first `n_met` CLR weights onto Vect(1)^perp."""
    y_h, w_h, known = ipcw_horizon(time, event, T)
    Z_k = Z[known]
    imp = SimpleImputer(strategy='median').fit(Z_k)
    #sc = StandardScaler().fit(imp.transform(Z_k))
    #clf = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(imp.transform(Z_k)), y_h, sample_weight=w_h)
    clf = HodgeLogisticRegression(B_G=B_G, lambda_w=C, lambda_beta=C, edge_resistances=resistances).fit(imp.transform(Z_k), y_h, sample_weight=w_h)
    #w_std = clf.coef_.ravel()
    #beta_raw = w_std / sc.scale_
    # Project ONLY the CLR metabolite block onto Vect(1)^perp; leave clinical covariates unprojected
    #if n_met > 0:
    #    theta_met = beta_raw[:n_met] - beta_raw[:n_met].mean()
    #else:
    #    theta_met = np.array([], dtype=float)
    theta_met = clf.theta_
    #beta_clin = beta_raw[n_met:].copy()
    beta_clin = clf.beta_
    return clf, imp, theta_met, beta_clin


def predict_ipcw_logreg(Z, fit):
    clf, imp = fit[:2]
    Zs = imp.transform(Z)
    return clf.predict_proba(Zs)[:, 1], clf.decision_function(Zs)


# Exact algebraic check on the COMBINED model: Vect(1)^perp projection on CLR only, clinical untouched
fit_chk = fit_ipcw_logreg(Z_all_tr, t_train, e_train, C=0.1, T=horizon, n_met=len(metabolites))
clf_c, imp_c, th_c, bc_c = fit_chk
logit_direct = predict_ipcw_logreg(Z_all_te, fit_chk)[1]
Z_te_imp = imp_c.transform(Z_all_te)
log_met_te = np.log(cohorts[external_cohort][metabolites].astype(float).to_numpy())
