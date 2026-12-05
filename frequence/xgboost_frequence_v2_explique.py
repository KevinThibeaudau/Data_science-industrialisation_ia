"""
XGBOOST FREQUENCY V2 — TEACHING VERSION
========================================

QUESTION : for each contract, what is the probability of at least one claim?
TARGET   : nombre_sinistres, with 0 = no claim, 1 = claim.
OUTPUT   : resultats_frequence_v2/soumission_frequence_xgboost.csv
           Two columns: INDEX,pred (pred is a probability between 0 and 1).

This file keeps the same statistical operations, parameters, algorithms
and output files as xgboost_frequence_v2.py.
It is only reorganised visually and commented for learning purposes.

PLAN:
    1. Define the usable variables.
    2. Read and check the CSV files.
    3. Build additional variables (feature engineering).
    4. Create a pipeline: imputations + One-Hot + XGBoost.
    5. Hold out ~20% of the contracts as an internal test set (holdout).
    6. Run client-grouped cross-validation on the remaining ~80%.
    7. Compare the variable groups and optimise with Optuna.
    8. Calibrate the probabilities if it improves the Log Loss.
    9. Measure the internal test performance ONCE.
   10. Retrain on all labelled data and predict test.csv.

IMPORTANT:
    - The internal test is taken from train.csv, so the true answers are known.
    - test.csv is the EXTERNAL set without answers, used for the submission.
    - The hyperparameters are NOT changed after seeing the internal test.
    - No annual rate without a known exposure duration: the target is binary.

Commands (from the project folder containing data/):
    python xgboost_frequence_v2_explique.py --trials 2 --folds 3 --threads 4
    python xgboost_frequence_v2_explique.py --trials 80 --folds 5 --threads 4
"""

from __future__ import (
    annotations,  # Allows, among others, postponed evaluation of annotations.
)

# Standard library: command-line arguments, JSON, file paths.
import argparse
import json
from pathlib import Path

# Data, training, optimisation, metrics and saving.
import joblib
import numpy as np
import optuna
import pandas as pd
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

# =============================================================================
# 1 — COLUMNS AND FIXED PARAMETERS
# =============================================================================

# Random seed: makes runs reproducible in an identical environment.
SEED = 42

# Columns that MUST exist in train.csv and test.csv.
# The extra identifiers present only in Train are not listed here.
REQUIRED = [
    'index', 'bonus', 'type_contrat', 'duree_contrat', 'anciennete_info',
    'freq_paiement', 'paiement', 'utilisation', 'code_postal', 'conducteur2',
    'age_conducteur1', 'age_conducteur2', 'sex_conducteur1',
    'sex_conducteur2', 'anciennete_permis1', 'anciennete_permis2',
    'anciennete_vehicule', 'cylindre_vehicule', 'din_vehicule',
    'essence_vehicule', 'marque_vehicule', 'modele_vehicule',
    'debut_vente_vehicule', 'fin_vente_vehicule', 'vitesse_vehicule',
    'type_vehicule', 'prix_vehicule', 'poids_vehicule',
]

# These columns are EXCLUDED from the model (some are still used for checks).
# nombre_sinistres = the target; montant_sinistre = another answer, forbidden in X.
# id_client = used to split by client, but cannot be used as a feature.
EXCLUDE = [
    'index', 'id_client', 'id_vehicule', 'id_contrat', 'code_postal',
    'nombre_sinistres', 'montant_sinistre',
]

# Four additional variables from our first selection.
SELECTED = [
    'age_obtention_permis1', 'ecart_age_conducteurs',
    'prix_par_cheval', 'departement',
]

# Five other candidate variables.
EXTRA = [
    'age_obtention_permis2', 'rapport_puissance_poids', 'conducteur2_present',
    'anciennete_permis1_code111', 'anciennete_permis2_code111',
]

# Eleven additional variables; they are NOT all kept automatically.
EXTENDED = [
    'marque_modele', 'age_min_conducteurs', 'anciennete_min_permis',
    'age_vehicule_collection', 'log_prix_vehicule', 'prix_par_poids',
    'din_par_cylindre', 'age1_x_din', 'duree_par_info',
    'permis1_incoherent', 'permis2_incoherent',
]

# The four experiments the program compares: 26, 30, 35 or 46 features.
FEATURE_SETS = {
    'base': [],
    'selection': SELECTED,
    'complet': SELECTED + EXTRA,
    'etendu': SELECTED + EXTRA + EXTENDED,
}

# First reasonable configuration before the Optuna optimisation.
# The values are NOT guaranteed to be optimal; they are a starting point.
DEFAULT = {
    'n_estimators': 350,          # Number of successive trees.
    'max_depth': 3,              # Maximum depth of each tree.
    'learning_rate': 0.045,      # Contribution of each new tree.
    'min_child_weight': 5,       # Constrains the creation of tree leaves.
    'subsample': 0.85,           # Fraction of contracts used per tree.
    'colsample_bytree': 0.85,    # Fraction of variables used per tree.
    'reg_lambda': 5.0,           # L2 regularisation.
    'reg_alpha': 0.0,            # L1 regularisation.
    'gamma': 0.0,                # Minimum gain required to allow a split.
    'min_frequency': 20,         # Grouping of rare categories (One-Hot).
    'max_categories': 70,        # Maximum number of encoded categories.
}


# =============================================================================
# 2 — READING AND CHECKING THE DATA
# =============================================================================

def read_data(train_path, test_path):
    """Load the CSV files and reject any schema or target error.

    Returns: (train, test), with a clean Pandas index (0, 1, 2, ...).
    Nothing is trained yet. The real test.csv does not contain the answer.
    """
    # The geographic code must stay as text: 01001, 2A004, 97101, etc.
    train = pd.read_csv(train_path, dtype={'code_postal': 'string'}, low_memory=False)
    test = pd.read_csv(test_path, dtype={'code_postal': 'string'}, low_memory=False)

    # Checks common to both files.
    for name, df in [('Train', train), ('Test', test)]:
        missing = sorted(set(REQUIRED) - set(df))  # Expected columns that were not found.
        if missing:
            raise ValueError(f'{name}: missing variables: {missing}')
        # INDEX must exist for every contract and be unique within its file.
        if df['index'].isna().any() or df['index'].duplicated().any():
            raise ValueError(f'{name}: missing or duplicated INDEX')

    # These three columns are required in train.csv only.
    for col in ('id_client', 'nombre_sinistres', 'montant_sinistre'):
        if col not in train:
            raise ValueError(f'Train: missing column {col}')

    # The split by client cannot be guaranteed if the identifier is missing.
    if train['id_client'].isna().any():
        raise ValueError('missing id_client: no validation by client')

    # Frequency is a 0/1 CLASSIFICATION; neither 2 nor NaN is accepted.
    if train['nombre_sinistres'].isna().any() or not train['nombre_sinistres'].isin([0, 1]).all():
        raise ValueError('nombre_sinistres must be 0/1 without NaN')

    # Safeguard against empty or too small files.
    if len(train) < 100 or len(test) < 1:
        raise ValueError('Insufficient data size')

    # The shared descriptive columns must match between Train and Test.
    shared = set(train) - {
        'id_client', 'id_vehicule', 'id_contrat',
        'nombre_sinistres', 'montant_sinistre',
    }
    if shared != set(test):
        raise ValueError(f'Train/Test schemas differ: {sorted(shared ^ set(test))}')

    # No observation is removed; only the Pandas index is reset.
    return train.reset_index(drop=True), test.reset_index(drop=True)


# =============================================================================
# 3 — FEATURE ENGINEERING (SAME TRANSFORMATION FOR TRAIN AND TEST)
# =============================================================================

def make_features(df):
    """Add business features without learning global statistics.

    All operations here apply to each row independently:
    no median is computed on the whole dataset before validation.
    Imputations learned on Train come later, in the pipeline.
    """
    d = df.copy()  # Keep the raw DataFrame unchanged.

    # Strip extra spaces in all text columns.
    for col in d.select_dtypes(include=['object', 'string']).columns:
        d[col] = d[col].astype('string').str.strip()

    # Standardise YES/NO and detect whether there is a second driver.
    d['conducteur2'] = d['conducteur2'].str.upper().str.strip()
    present = d['conducteur2'].eq('YES').fillna(False)
    absent = d['conducteur2'].eq('NO').fillna(False)

    # "Aucun" (none) = no second driver; "Inconnu" (unknown) = missing data.
    d.loc[absent, 'sex_conducteur2'] = 'Aucun'
    d['sex_conducteur2'] = d['sex_conducteur2'].fillna('Inconnu')

    # Same driving licence cleaning for drivers 1 and 2.
    for k in (1, 2):
        col = f'anciennete_permis{k}'  # Example: anciennete_permis1.
        age = f'age_conducteur{k}'     # Example: age_conducteur1.

        # The value 111 is suspicious: flag it before removing it.
        d[col + '_code111'] = d[col].eq(111).astype('int8')
        d[col] = d[col].replace(111, np.nan)

        # If age - seniority < 15, the estimated licensing age is suspicious.
        bad = d[col].notna() & (d[age] - d[col] < 15)
        if k == 2:
            bad &= present  # Only check licence 2 if driver 2 exists.
        d[f'permis{k}_incoherent'] = bad.astype('int8')
        d.loc[bad, col] = np.nan

        # New feature: estimated age when the licence was obtained.
        # Without a second driver the result is meaningless => NaN.
        d[f'age_obtention_permis{k}'] = (
            (d[age] - d[col]).where(present) if k == 2 else (d[age] - d[col])
        )

    # Turn the presence of driver 2 into a 0/1 number.
    d['conducteur2_present'] = present.astype('int8')

    # Absolute age difference; NaN if there is no second driver.
    d['ecart_age_conducteurs'] = (
        d['age_conducteur1'] - d['age_conducteur2']
    ).abs().where(present)

    # DIN power per tonne (if the weight is in kilograms).
    # Zero denominators become NaN to avoid division by zero.
    d['rapport_puissance_poids'] = (
        1000 * d['din_vehicule'] / d['poids_vehicule'].replace(0, np.nan)
    )
    d['prix_par_cheval'] = (
        d['prix_vehicule'] / d['din_vehicule'].replace(0, np.nan)
    )

    # The codes are geographic (probably INSEE codes, not just postal codes).
    cp = d['code_postal'].astype('string').str.upper().str.strip().str.replace(
        r'\.0$', '', regex=True
    )
    # Pad short numeric codes: "1001" becomes "01001".
    cp = cp.where(
        ~(cp.str.isnumeric().fillna(False) & cp.str.len().lt(5)),
        cp.str.zfill(5),
    )
    dept = cp.str[:2]  # Mainland France: first two characters, including 2A/2B.
    overseas = cp.str.startswith(('97', '98'), na=False)
    # Overseas: first three characters (971, 972, ...).
    d['departement'] = dept.mask(overseas, cp.str[:3]).fillna('Inconnu')

    # Categorical vehicle key, e.g. "RENAULT|CLIO".
    d['marque_modele'] = (
        d['marque_vehicule'].fillna('Inconnu').str.upper() + '|'
        + d['modele_vehicule'].fillna('Inconnu').str.upper()
    )

    # Minimum age of the drivers on the contract.
    # Without a second driver, use the age of driver 1.
    d['age_min_conducteurs'] = np.where(
        present,
        np.minimum(d['age_conducteur1'], d['age_conducteur2']),
        d['age_conducteur1'],
    )

    # Minimum seniority of the existing licences.
    # np.fmin ignores a NaN when the other value exists.
    d['anciennete_min_permis'] = np.where(
        present,
        np.fmin(d['anciennete_permis1'], d['anciennete_permis2']),
        d['anciennete_permis1'],
    )

    # Other candidates: old vehicle, price transform, ratios, interactions.
    d['age_vehicule_collection'] = d['anciennete_vehicule'].ge(30).astype('int8')
    d['log_prix_vehicule'] = np.log1p(d['prix_vehicule'].where(d['prix_vehicule'].ge(0)))
    d['prix_par_poids'] = d['prix_vehicule'] / d['poids_vehicule'].replace(0, np.nan)
    d['din_par_cylindre'] = d['din_vehicule'] / d['cylindre_vehicule'].replace(0, np.nan)
    d['age1_x_din'] = d['age_conducteur1'] * d['din_vehicule']
    d['duree_par_info'] = d['duree_contrat'] / d['anciennete_info'].replace(0, np.nan)

    # XGBoost and the pipeline handle NaN, but not infinite values.
    return d.replace([np.inf, -np.inf], np.nan)


def x_for(df, features):
    """Select one of the four feature groups to evaluate.

    "base": only the 26 original explanatory columns.
    "selection", "complet", "etendu": candidates added progressively.
    """
    x = df.drop(columns=EXCLUDE, errors='ignore').copy()

    # Remove all new features that are not part of the chosen group.
    unused = set(SELECTED + EXTRA + EXTENDED) - set(FEATURE_SETS[features])
    x = x.drop(columns=list(unused), errors='ignore')

    # Categorical columns are converted to object/NaN, compatible with
    # SimpleImputer + OneHotEncoder. This does not change the learned values.
    for c in x.select_dtypes(exclude='number').columns:
        x[c] = x[c].astype('object').where(x[c].notna(), np.nan)

    return x


# =============================================================================
# 4 — BUILDING A PREPROCESSING AND XGBOOST PIPELINE
# =============================================================================

def preprocessor(x, min_frequency, max_categories):
    """Prepare both kinds of columns before training.

    Numeric    : median + missing value indicator.
    Categorical: "Inconnu" (unknown) category + One-Hot encoding.
    Thanks to Pipeline, these transforms are fitted only on the training rows
    of the fold: validation data does not leak into the medians.
    """
    numeric = x.select_dtypes(include='number').columns.tolist()
    categorical = x.select_dtypes(exclude='number').columns.tolist()

    return ColumnTransformer([
        # E.g. missing seniority -> median of this fold's training rows.
        ('num', SimpleImputer(
            strategy='median',
            add_indicator=True,
            keep_empty_features=True,
        ), numeric),
        # E.g. "DIESEL" -> binary column DIESEL=1, others=0.
        ('cat', Pipeline([
            ('fill', SimpleImputer(
                strategy='constant', fill_value='Inconnu', keep_empty_features=True,
            )),
            ('ohe', OneHotEncoder(
                handle_unknown='infrequent_if_exist',
                min_frequency=int(min_frequency),
                max_categories=int(max_categories),
            )),
        ]), categorical),
    ])


def make_model(x, params, threads, seed):
    """Assemble PREPROCESSING + CLASSIFIER in a single Pipeline.

    model.fit(X, y) fits both the preprocessing AND XGBoost on X and y.
    model.predict_proba(X) returns P(Y=0) and P(Y=1).
    """
    # These two parameters are for One-Hot, not XGBoost.
    p = {k: v for k, v in params.items() if k not in ('min_frequency', 'max_categories')}

    clf = XGBClassifier(
        **p,                         # Optimised parameters (trees, depth, etc.).
        objective='binary:logistic',# Binary classification with probabilities.
        eval_metric='logloss',      # Internal evaluation function of the classifier.
        tree_method='hist',         # Fast histogram-based tree construction.
        random_state=seed,          # Reproducibility.
        n_jobs=threads,             # Number of CPU threads.
        scale_pos_weight=1.0,       # Do not artificially rebalance the target.
    )

    return Pipeline([
        ('preprocess', preprocessor(x, params['min_frequency'], params['max_categories'])),
        ('xgb', clf),
    ])


# =============================================================================
# 5 — CREATING SETS THAT ARE INDEPENDENT BY CLIENT
# =============================================================================

def holdout_indices(train, seed):
    """Hold out about 20% of train.csv as an independent internal test set.

    IMPORTANT: two contracts of the same client are never on both sides.
    The holdout is only used AFTER the hyperparameters have been selected.
    """
    y = train['nombre_sinistres'].astype(int)
    groups = train['id_client']

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    dev, hold = next(cv.split(train, y, groups))  # First of the five splits.

    # Check: no client identifier shared between the two sides.
    if set(groups.iloc[dev]) & set(groups.iloc[hold]):
        raise AssertionError('Client leakage in holdout')

    # ROC-AUC/PR-AUC require both classes to be represented.
    if y.iloc[dev].nunique() < 2 or y.iloc[hold].nunique() < 2:
        raise ValueError('Split without both classes')

    return dev, hold


def client_folds(y, groups, n, seed):
    """Split the development set into n folds: each is used once for validation.

    Example n=5: 4/5 are used for training, 1/5 for validation, at each round.
    All contracts of a client stay on the same side of a round.
    """
    cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    splits = list(cv.split(np.zeros(len(y)), y, groups))

    for tr, va in splits:
        if set(groups.iloc[tr]) & set(groups.iloc[va]):
            raise AssertionError('Client leakage in cross validation')
        if pd.Series(y).iloc[tr].nunique() < 2 or pd.Series(y).iloc[va].nunique() < 2:
            raise ValueError('Single-class fold, reduce --folds')

    return splits


def cv_pred(x, y, splits, params, threads, seed):
    """Produce one OOF prediction for each development contract.

    OOF = Out-Of-Fold: the prediction of a contract always comes from a model
    that was not trained on this contract.

    Returns: (all_probabilities, OOF_logloss, spread_between_folds).
    """
    result = np.full(len(y), np.nan)  # One empty slot per development contract.
    per_fold = []                     # Log Loss computed on each fold separately.

    for a, b in splits:
        model = make_model(x, params, threads, seed)
        model.fit(x.iloc[a], y.iloc[a])       # TRAIN on rows a.
        p = model.predict_proba(x.iloc[b])[:, 1]  # PREDICT P(claim) on rows b.
        result[b] = p                        # Store the prediction in the right place.
        per_fold.append(log_loss(y.iloc[b], p, labels=[0, 1]))

    # Each contract must have been predicted out of training exactly once.
    if not np.isfinite(result).all():
        raise ValueError('Incomplete OOF probabilities')

    # The global score aggregates ALL contracts, without giving the same weight
    # to two folds of different sizes. The lower the Log Loss, the better.
    return (
        result,
        float(log_loss(y, result, labels=[0, 1])),
        float(np.std(per_fold)),
    )


def baseline_oof(y, splits):
    """Simple reference: only predict the mean claim rate of the Train fold.

    XGBoost must beat this reference to justify its complexity.
    """
    result = np.full(len(y), np.nan)
    for a, b in splits:
        result[b] = float(y.iloc[a].mean())  # E.g. predict 5.8% for all contracts.
    return result


# =============================================================================
# 6 — OPTUNA: TRYING SEVERAL XGBOOST CONFIGURATIONS
# =============================================================================

def param_search(trial):
    """Define the hyperparameter ranges allowed for an Optuna trial.

    Optuna proposes a configuration, cv_pred measures its Log Loss; Optuna
    uses the results of past trials to propose new ones.
    """
    return {
        'n_estimators': trial.suggest_int('n_estimators', 150, 950, step=50),
        'max_depth': trial.suggest_int('max_depth', 2, 6),
        'learning_rate': trial.suggest_float('learning_rate', 0.012, 0.13, log=True),
        'min_child_weight': trial.suggest_int('min_child_weight', 2, 30),
        'subsample': trial.suggest_float('subsample', 0.65, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.65, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 80.0, log=True),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-6, 10.0, log=True),
        'gamma': trial.suggest_float('gamma', 0.0, 4.0),
        'min_frequency': trial.suggest_categorical('min_frequency', [5, 20, 60]),
        'max_categories': trial.suggest_categorical('max_categories', [30, 70, 150]),
    }


# =============================================================================
# 7 — CALIBRATION: ADJUSTING THE PROBABILITIES IF NEEDED
# =============================================================================

def fit_calibrator(kind, p, y):
    """Train a calibrator on probabilities and the true answers.

    - sigmoid  : logistic regression on logit(p).
    - isotonic : flexible increasing transformation.
    - aucune   : (none) train nothing.
    """
    if kind == 'sigmoid':
        fit = LogisticRegression(C=5.0, max_iter=1000)
        fit.fit(logit(np.clip(p, 1e-6, 1-1e-6)).reshape(-1, 1), y)
        return fit

    if kind == 'isotonic':
        fit = IsotonicRegression(y_min=1e-6, y_max=1-1e-6, out_of_bounds='clip')
        fit.fit(p, y)
        return fit

    return None


def apply_calibrator(kind, cal, p):
    """Apply an already trained calibrator to the array of probabilities."""
    if kind == 'sigmoid':
        return cal.predict_proba(logit(np.clip(p, 1e-6, 1-1e-6)).reshape(-1, 1))[:, 1]
    if kind == 'isotonic':
        return cal.predict(p)
    return p  # Type "aucune" (none): does NOT change the probability.


def crossfit_calibration(raw, y, splits, kind):
    """Compare calibrations on the OOF predictions of the development set.

    Each calibrator is fitted on the probabilities of the other folds,
    then applied to the held-out fold: this limits calibration optimism.
    """
    if kind == 'aucune':
        return raw  # No calibration: keep the raw probabilities.

    out = np.full(len(raw), np.nan)
    for a, b in splits:
        cal = fit_calibrator(kind, raw[a], y.iloc[a])
        out[b] = apply_calibrator(kind, cal, raw[b])

    # Avoid log(0) when computing the Log Loss.
    return np.clip(out, 1e-6, 1-1e-6)


# =============================================================================
# 8 — METRICS AND OUTPUT FILES
# =============================================================================

def report_metrics(name, y, p):
    """Compute the main frequency scores on labelled data.

    - ROC-AUC  : are the riskiest contracts ranked well? (higher = better)
    - PR-AUC   : ranking quality for rare claims (higher = better)
    - Log Loss : quality of the probabilities (lower = better)
    - Brier    : squared error of the probabilities (lower = better)
    """
    return {
        'ensemble': name,
        'contrats': len(y),
        'sinistres': int(np.sum(y)),
        'prevalence': float(np.mean(y)),
        'proba_moyenne': float(np.mean(p)),
        'roc_auc': float(roc_auc_score(y, p)),
        'pr_auc': float(average_precision_score(y, p)),
        'log_loss': float(log_loss(y, p, labels=[0, 1])),
        'brier': float(brier_score_loss(y, p)),
    }


def emit_json(filepath, obj):
    """Save a small run report in readable JSON format."""
    Path(filepath).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8'
    )


def args_parser():
    """Read the settings given by the user on the command line."""
    p = argparse.ArgumentParser(
        description='Frequency XGBoost v2: grouped optimisation and calibration'
    )
    p.add_argument('--train', type=Path, default=Path('data/train.csv'))
    p.add_argument('--test', type=Path, default=Path('data/test.csv'))
    p.add_argument('--output', type=Path, default=Path('resultats_frequence_v2'))
    p.add_argument('--trials', type=int, default=60)  # Number of Optuna trials.
    p.add_argument('--folds', type=int, default=4)   # Number of validation folds.
    p.add_argument('--threads', type=int, default=4) # Allowed processor threads.
    p.add_argument('--seed', type=int, default=42)   # Reproducibility seed.
    p.add_argument(
        '--importance', action='store_true',
        help='Permutation importance (slow)',
    )
    return p.parse_args()


# =============================================================================
# 9 — MAIN: THE WHOLE EXPERIMENT WORKFLOW
# =============================================================================

def main(args):
    """Orchestrate the selection, evaluation and final production.

    Understanding main() means understanding the statistical logic of the project.
    Steps 9.1 to 9.8 follow exactly the order of the initial V2 script.
    """

    # -------------------------------------------------------------------------
    # 9.1 — Initialisation: arguments, reading, target, independent split
    # -------------------------------------------------------------------------
    if args.trials < 0 or args.folds < 2 or args.threads < 1:
        raise ValueError('trials>=0, folds>=2 and threads>=1')

    optuna.logging.set_verbosity(optuna.logging.WARNING)  # Fewer Optuna logs.
    args.output.mkdir(parents=True, exist_ok=True)        # Create the output folder.

    train, test = read_data(args.train, args.test)
    y = train['nombre_sinistres'].astype(int)  # The answer we want to learn.
    groups = train['id_client']               # Only used for the splits.

    # Hold out ~20% of the contracts (untouchable during Optuna).
    dev_i, hold_i = holdout_indices(train, args.seed)

    # y_dev and y_hold each keep the answers matching their indices.
    y_dev = y.iloc[dev_i].reset_index(drop=True)
    y_hold = y.iloc[hold_i].reset_index(drop=True)
    g_dev = groups.iloc[dev_i].reset_index(drop=True)

    # Build the DEVELOPMENT folds (not the internal test).
    splits = client_folds(y_dev, g_dev, args.folds, args.seed + 1)

    # Variable creation WITHOUT statistics learned on the whole dataset.
    enriched = make_features(train)
    external = make_features(test)

    # Prepare the four versions of the data for all comparisons.
    views = {name: x_for(enriched, name) for name in FEATURE_SETS}
    external_views = {name: x_for(external, name) for name in FEATURE_SETS}

    # Same set AND same order of columns between Train and external Test.
    for name, view in views.items():
        if not view.columns.equals(external_views[name].columns):
            raise ValueError(f'Inconsistent Train/Test schema for {name}')

    # -------------------------------------------------------------------------
    # 9.2 — Baseline: predict the mean claim rate per fold
    # -------------------------------------------------------------------------
    baseline = baseline_oof(y_dev, splits)
    baseline_score = float(log_loss(y_dev, baseline, labels=[0, 1]))

    print(
        f'Frequency: train={len(train)}, dev={len(dev_i)}, '
        f'holdout={len(hold_i)}, claims={int(y.sum())}',
        flush=True,
    )
    print(f'Frequency baseline CV logloss={baseline_score:.6f}', flush=True)

    # -------------------------------------------------------------------------
    # 9.3 — Comparison of the 4 variable sets with the SAME XGB parameters
    # -------------------------------------------------------------------------
    comparisons = []  # Records: group, number of variables, Log Loss, spread.

    for name in FEATURE_SETS:
        x = views[name].iloc[dev_i].reset_index(drop=True)
        _, score, sd = cv_pred(x, y_dev, splits, DEFAULT, args.threads, args.seed)
        comparisons.append({
            'features': name,
            'variables': x.shape[1],
            'cv_logloss': score,
            'cv_ecart_type': sd,
        })
        print(f'Features {name}: logloss={score:.6f} (+/- {sd:.6f})', flush=True)

    # Save the four scores, from best to worst.
    pd.DataFrame(comparisons).sort_values('cv_logloss').to_csv(
        args.output / 'comparaison_features.csv', index=False
    )

    # Only keep the TWO best sets for the Optuna search.
    leaders = sorted(comparisons, key=lambda r: r['cv_logloss'])[:2]
    candidates = [v['features'] for v in leaders]

    # If Optuna does not improve the reference, keep the best configuration.
    best = min(comparisons, key=lambda r: r['cv_logloss'])
    chosen = best['features']
    params = DEFAULT.copy()
    best_score = float(best['cv_logloss'])

    # -------------------------------------------------------------------------
    # 9.4 — Optuna optimisation, on the DEVELOPMENT set only
    # -------------------------------------------------------------------------
    if args.trials:
        study = optuna.create_study(
            direction='minimize',
            sampler=optuna.samplers.TPESampler(seed=args.seed),
        )

        def objective(trial):
            """One Optuna trial: propose parameters then measure their Log Loss."""
            feature = trial.suggest_categorical('features', candidates)
            cfg = param_search(trial)
            x = views[feature].iloc[dev_i].reset_index(drop=True)
            _, score, _ = cv_pred(x, y_dev, splits, cfg, args.threads, args.seed)
            print(
                f'Optuna frequency {trial.number+1}/{args.trials}: '
                f'features={feature}, logloss={score:.6f}',
                flush=True,
            )
            return score  # Value that Optuna tries to MINIMISE.

        # A study contains several trials; each trial runs n folds.
        study.optimize(objective, n_trials=args.trials, n_jobs=1)
        study.trials_dataframe().to_csv(args.output / 'essais_optuna.csv', index=False)

        # Only keep Optuna if it beats the best starting configuration.
        if study.best_value < best_score:
            chosen = study.best_params['features']
            params = {k: v for k, v in study.best_params.items() if k != 'features'}
            best_score = float(study.best_value)

    # If no XGBoost beats predicting the mean rate, keep the simple option.
    use_constant = best_score >= baseline_score

    # Build the X of the winning group, for development and internal test.
    x_dev = views[chosen].iloc[dev_i].reset_index(drop=True)
    x_hold = views[chosen].iloc[hold_i].reset_index(drop=True)
    print(
        'Selected configuration:', chosen,
        'baseline chosen=', use_constant,
        'logloss CV=', round(min(best_score, baseline_score), 6),
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 9.5 — Choose (or not) a calibration and predict the internal test
    # -------------------------------------------------------------------------
    calibration_scores = {}
    calibration = 'aucune'
    calibrator = None

    if use_constant:
        # Rare case: the constant model wins; no XGBoost to calibrate.
        oof = baseline
        p_hold = np.full(len(hold_i), float(y_dev.mean()))
    else:
        # Get development OOF probabilities with the winning model.
        oof, _, _ = cv_pred(x_dev, y_dev, splits, params, args.threads, args.seed)

        # Compare: raw / sigmoid / isotonic, without touching the internal test.
        for kind in ['aucune', 'sigmoid', 'isotonic']:
            op = crossfit_calibration(oof, y_dev, splits, kind)
            calibration_scores[kind] = float(log_loss(y_dev, op, labels=[0, 1]))

        # Lowest Log Loss = best candidate calibration on development.
        calibration = min(calibration_scores, key=calibration_scores.get)

        # If the gain is < 0.00005, keep the raw probabilities.
        if (
            calibration != 'aucune'
            and calibration_scores['aucune'] - calibration_scores[calibration] < 0.00005
        ):
            calibration = 'aucune'

        # Retrain ONE model on the whole development set.
        dev_model = make_model(x_dev, params, args.threads, args.seed)
        dev_model.fit(x_dev, y_dev)

        # PREDICTION on the Holdout: it was never used to train this model.
        raw_hold = dev_model.predict_proba(x_hold)[:, 1]

        # Fit the calibrator on the development OOF then apply it.
        calibrator = fit_calibrator(calibration, oof, y_dev)
        p_hold = apply_calibrator(calibration, calibrator, raw_hold)

    # Save the out-of-training development predictions.
    # IMPORTANT to evaluate the expected cost with the claim amount model.
    calibrated_development_oof = (
        baseline if use_constant
        else crossfit_calibration(oof, y_dev, splits, calibration)
    )
    pd.DataFrame({
        'INDEX': train.iloc[dev_i]['index'].to_numpy(),
        'reel': y_dev.to_numpy(),
        'pred': np.clip(calibrated_development_oof, 1e-6, 1-1e-6),
    }).to_csv(args.output / 'predictions_developpement_oof.csv', index=False)

    # -------------------------------------------------------------------------
    # 9.6 — EVALUATE the internal test: it was used for NO model setting
    # -------------------------------------------------------------------------
    p_hold = np.clip(p_hold, 1e-6, 1-1e-6)

    # Compare the selected model with a constant prevalence prediction.
    rows = [
        report_metrics('modele_retenu', y_hold, p_hold),
        report_metrics('baseline_prevalence_dev', y_hold, np.full(len(hold_i), y_dev.mean())),
    ]
    pd.DataFrame(rows).to_csv(args.output / 'evaluation_holdout.csv', index=False)
    print(pd.DataFrame(rows).round(6).to_string(index=False), flush=True)

    # Keep the indices, predictions and true answers of the internal test.
    pd.DataFrame({
        'INDEX': train.iloc[hold_i]['index'].to_numpy(),
        'reel': y_hold.to_numpy(),
        'pred': p_hold,
    }).to_csv(args.output / 'predictions_holdout.csv', index=False)

    # Optional and slow importance: shuffle one variable at a time,
    # then measure how much the Log Loss degrades.
    if args.importance and not use_constant:
        perm = permutation_importance(
            dev_model, x_hold, y_hold,
            scoring='neg_log_loss', n_repeats=3,
            random_state=args.seed, n_jobs=1,
        )
        pd.DataFrame({
            'variable': x_hold.columns,
            'importance': perm.importances_mean,
            'std': perm.importances_std,
        }).sort_values('importance', ascending=False).to_csv(
            args.output / 'importance_variables.csv', index=False
        )

    # -------------------------------------------------------------------------
    # 9.7 — PRODUCE the final model on the 50,000 labelled contracts
    # -------------------------------------------------------------------------
    final_model = None
    final_calibrator = None

    if use_constant:
        # Same baseline, but recomputed on the 50,000 labelled contracts.
        p_external = np.full(len(test), float(y.mean()))
    else:
        # All Train rows, with the same selected feature group.
        x_all = views[chosen].reset_index(drop=True)
        x_external = external_views[chosen].reindex(columns=x_all.columns)

        # New XGBoost trained on ALL the labelled train data.
        final_model = make_model(x_all, params, args.threads, args.seed)
        final_model.fit(x_all, y)

        # Test.csv: 50,000 rows without answers, so no score here.
        p_external = final_model.predict_proba(x_external)[:, 1]

        # If a calibration was chosen, rebuild a calibrator on the whole Train.
        if calibration != 'aucune':
            final_splits = client_folds(y, groups, args.folds, args.seed + 1)
            full_oof, _, _ = cv_pred(
                x_all, y, final_splits, params, args.threads, args.seed
            )
            final_calibrator = fit_calibrator(calibration, full_oof, y)
            p_external = apply_calibrator(
                calibration, final_calibrator, p_external
            )

    # Avoid exact p=0 or p=1; keep valid probabilities.
    p_external = np.clip(p_external, 1e-6, 1-1e-6)
    if len(p_external) != len(test) or not np.isfinite(p_external).all():
        raise ValueError('Missing or invalid final probabilities')

    # ONE row per external contract; no multiplication by the amount here.
    submission = pd.DataFrame({
        'INDEX': test['index'].to_numpy(),
        'pred': p_external,
    })
    submission.to_csv(args.output / 'soumission_frequence_xgboost.csv', index=False)

    # -------------------------------------------------------------------------
    # 9.8 — SAVE the model, the decisions and the results
    # -------------------------------------------------------------------------
    # One joblib file contains the pipeline, the calibrator and the chosen settings.
    joblib.dump({
        'pipeline': final_model,
        'calibrateur': final_calibrator,
        'calibration': calibration,
        'baseline': use_constant,
        'features': chosen,
        'params': params,
    }, args.output / 'modele_frequence.joblib')

    # This JSON file describes the results to make the run traceable.
    emit_json(args.output / 'rapport_execution.json', {
        'objectif': 'claim probability, not an annual count',
        'train': len(train),
        'test_externe': len(test),
        'dev': len(dev_i),
        'holdout': len(hold_i),
        'prevalence_train': float(y.mean()),
        'baseline_cv_logloss': baseline_score,
        'best_cv_logloss': best_score,
        'feature_set': chosen,
        'parametres': params,
        'calibration': calibration,
        'scores_calibration': calibration_scores,
        'modele_constant': use_constant,
        'test_interne': rows,
        'validation': 'StratifiedGroupKFold by id_client; holdout shared with claim amount',
        'soumission': str(args.output / 'soumission_frequence_xgboost.csv'),
    })

    print(
        'Frequency file:', args.output / 'soumission_frequence_xgboost.csv',
        flush=True,
    )


# When this file is run in a terminal, Python enters here.
# When it is imported from another script, it does NOT launch the whole training.
if __name__ == '__main__':
    main(args_parser())
