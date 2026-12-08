
BEGIN;

-- ==========================================================
-- MONITORING PERIODS
-- ==========================================================

CREATE TABLE IF NOT EXISTS monitoring_periods (
    id BIGSERIAL PRIMARY KEY,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    closed_at TIMESTAMPTZ
);

-- Only one active monitoring period at a time

CREATE UNIQUE INDEX IF NOT EXISTS idx_active_monitoring
ON monitoring_periods ((1))
WHERE closed_at IS NULL;


-- ==========================================================
-- REAL CONTRACT RESULTS
-- ==========================================================

CREATE TABLE IF NOT EXISTS prediction_feedback (

    prediction_id BIGINT PRIMARY KEY
        REFERENCES predictions(id),

    period_id BIGINT NOT NULL
        REFERENCES monitoring_periods(id),

    id_contrat TEXT NOT NULL UNIQUE,

    nombre_sinistres SMALLINT NOT NULL
        CHECK (nombre_sinistres IN (0, 1)),

    montant_sinistre NUMERIC(16, 2) NOT NULL
        CHECK (montant_sinistre >= 0),

    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CHECK (
        (nombre_sinistres = 0 AND montant_sinistre = 0)
        OR
        (nombre_sinistres = 1 AND montant_sinistre > 0)
    )
);


-- ==========================================================
-- CREATION OF THE FIRST PERIOD
-- ==========================================================

INSERT INTO monitoring_periods (started_at)
SELECT NOW()
WHERE NOT EXISTS (
    SELECT 1 FROM monitoring_periods
);


-- ==========================================================
-- APPROVAL FOR RETRAINING
-- ==========================================================

ALTER TABLE prediction_feedback
ADD COLUMN IF NOT EXISTS eligible_for_training
BOOLEAN NOT NULL DEFAULT FALSE;


COMMIT;
