from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    AGRONOMIC_MODEL_PATH: str = "artifacts/agronomic_risk.joblib"

    # "model" or "persistence": whether the vegetation hazard's NDVI anomaly is predicted 30 days out
    # or the field's own observed value carried forward. Default is the model: ahead of persistence on
    # P@25 in 6/6 leave-one-cluster-out folds (0.760 vs 0.467), though over forward-chaining folds it
    # loses to both baselines, and climatology is the opponent to beat (artifacts/metrics.json).
    VEGETATION_HAZARD_SOURCE: str = "model"
    DATABASE_URL: str = "postgresql://postgres:password@localhost:5432/agrotech"

    # Copernicus Data Space (CDSE) Sentinel Hub credentials. Left blank, the satellite path is disabled
    # and the physical hazards carry the assessment alone; nothing is synthesised.
    SENTINEL_CLIENT_ID: str = ""
    SENTINEL_CLIENT_SECRET: str = ""
    SENTINEL_TOKEN_URL: str = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    SENTINEL_STATS_URL: str = "https://sh.dataspace.copernicus.eu/api/v1/statistics"

settings = Settings()
