
"""Preprocessing for the motor claim frequency model.

Frozen version for the "etendu" (extended) variable group (46 variables).
Imputation statistics and encoding are learned during fit
and stored in the pipeline saved with the model.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

EXCLUDE = [
    'index', 'id_client', 'id_vehicule', 'id_contrat', 'code_postal',
    'nombre_sinistres', 'montant_sinistre',
]

# Descriptive fields needed to build the 46 variables.
REQUIRED = [
    'bonus', 'type_contrat', 'duree_contrat', 'anciennete_info',
    'freq_paiement', 'paiement', 'utilisation', 'code_postal', 'conducteur2',
    'age_conducteur1', 'age_conducteur2', 'sex_conducteur1',
    'sex_conducteur2', 'anciennete_permis1', 'anciennete_permis2',
    'anciennete_vehicule', 'cylindre_vehicule', 'din_vehicule',
    'essence_vehicule', 'marque_vehicule', 'modele_vehicule',
    'debut_vente_vehicule', 'fin_vente_vehicule', 'vitesse_vehicule',
    'type_vehicule', 'prix_vehicule', 'poids_vehicule',
]

NUMERIC = [
    'bonus', 'duree_contrat', 'anciennete_info',
    'age_conducteur1', 'age_conducteur2',
    'anciennete_permis1', 'anciennete_permis2',
    'anciennete_vehicule', 'cylindre_vehicule', 'din_vehicule',
    'debut_vente_vehicule', 'fin_vente_vehicule', 'vitesse_vehicule',
    'prix_vehicule', 'poids_vehicule',
]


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

    # Make sure the sex of driver 2 is a text variable
    d['sex_conducteur2'] = d['sex_conducteur2'].astype('string')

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


def x_for(df):
    """Keep the 46 features of the "etendu" (extended) group.

    The target column, the identifiers and the raw geographic code
    are excluded. The department built in make_features is kept.
    """
    x = df.drop(columns=EXCLUDE, errors='ignore').copy()

    # Conversion compatible with SimpleImputer and OneHotEncoder.
    for c in x.select_dtypes(exclude='number').columns:
        x[c] = x[c].astype('object').where(x[c].notna(), np.nan)

    return x


def preprocessor(x, min_frequency=60, max_categories=150):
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


def prepare_contract(contract):
    """Convert a JSON contract (dict) into 46 variables, not yet imputed.

    Type and business value checks are also meant to be done by
    the API input schema. Here we guarantee the column types
    needed by the transformation, even when a value is null.
    """
    if not isinstance(contract, dict):
        raise TypeError('The contract must be a JSON dictionary')

    missing = sorted(set(REQUIRED) - set(contract))
    if missing:
        raise ValueError(f'Missing fields: {missing}')

    df = pd.DataFrame([contract])
    df['code_postal'] = df['code_postal'].astype('string')

    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors='raise').astype(float)

    result = x_for(make_features(df))
    if result.shape[1] != 46:
        raise ValueError(f'Expected 46 variables, found {result.shape[1]}')
    return result
