CREATE TABLE IF NOT EXISTS training_data (

    row_id BIGSERIAL PRIMARY KEY,

    "index" BIGINT NOT NULL,

    id_client TEXT NOT NULL,
    id_vehicule TEXT NOT NULL,
    id_contrat TEXT NOT NULL,

    bonus DOUBLE PRECISION NOT NULL,
    type_contrat TEXT NOT NULL,
    duree_contrat INTEGER NOT NULL,
    anciennete_info INTEGER NOT NULL,

    freq_paiement TEXT NOT NULL,
    paiement TEXT NOT NULL,
    utilisation TEXT NOT NULL,
    code_postal TEXT NOT NULL,
    conducteur2 TEXT NOT NULL,

    age_conducteur1 INTEGER NOT NULL,
    age_conducteur2 INTEGER NOT NULL,

    sex_conducteur1 TEXT NOT NULL,
    sex_conducteur2 TEXT,

    anciennete_permis1 INTEGER NOT NULL,
    anciennete_permis2 INTEGER NOT NULL,

    anciennete_vehicule DOUBLE PRECISION,

    cylindre_vehicule INTEGER NOT NULL,
    din_vehicule INTEGER NOT NULL,

    essence_vehicule TEXT NOT NULL,
    marque_vehicule TEXT NOT NULL,
    modele_vehicule TEXT NOT NULL,

    debut_vente_vehicule INTEGER NOT NULL,
    fin_vente_vehicule INTEGER NOT NULL,
    vitesse_vehicule INTEGER NOT NULL,

    type_vehicule TEXT NOT NULL,
    prix_vehicule INTEGER NOT NULL,
    poids_vehicule INTEGER NOT NULL,

    nombre_sinistres INTEGER NOT NULL,
    montant_sinistre DOUBLE PRECISION NOT NULL

);