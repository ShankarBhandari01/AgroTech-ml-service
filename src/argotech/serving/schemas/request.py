from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


# Mirrors `data/backend_schema.py`'s `_FARMER_FEATURES_SQL` field-for-field; change both together.
# Every field defaults to None, the same as a LEFT JOIN miss, so an omitted field is
# indistinguishable from a database NULL.
class FarmerPayload(BaseModel):
    farm_size: float | None = None
    state: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    crops: list[str] | None = None
    yield_value: float | None = None
    has_extension_access: bool | None = None
    # Protected attributes: for fairness measurement only. `_coping_signals` must never pass them to
    # `risk.assess_vulnerability`, which raises if they leak in.
    household_max_education: int | None = None
    head_gender: str | None = None
    shock_level: int | None = None
    received_assistance: bool | None = None
    used_fertilizer: bool | None = None
    household_size: int | None = None
    transport_cost: float | None = None
    dependency_ratio: float | None = None
    asset_score: float | None = None
    postharvest_activity_score: float | None = None
    digital_access_score: float | None = None
    has_veterinary_access: bool | None = None
    market_access_score: float | None = None
    received_credit: bool | None = None
    crop_diversity_score: int | None = None


# No per-request model selection: `settings.VEGETATION_HAZARD_SOURCE` is service-wide and
# `model_version` reports what answered. Clients still sending the old `model_name`/`model_alias`
# are ignored, not rejected.
class FarmerPredictionRequest(BaseModel):
    farmer_id: str
    # Optional: the deployed Kotlin backend sends only `farmer_id`, so this must stay absent-by-default.
    # When present it replaces the database read (see `pipeline.py`).
    farmer: FarmerPayload | None = None

class CoordinatesColdStartPredictionRequest(BaseModel):
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    state: str | None = "Kaduna"
    crop_type: str | None = "Maize"
    farm_size: float | None = 1.5

# Same shape as `data/backend_schema.py::list_fields`, which defines the contract.
class PrecomputeField(BaseModel):
    field_id: str
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    crop: str


class PrecomputeBatchRequest(BaseModel):
    fields: list[PrecomputeField] = Field(default_factory=list)


class OutcomeRequest(BaseModel):
    """What an agent, a diagnosis, or a harvest record observed for a field."""
    field_id: str
    observed_at: datetime
    outcome_type: Literal["agent_visit", "diagnosis", "harvest"]
    # Link to the prediction being evaluated. Optional, because a spontaneous field report is still
    # worth recording — it just cannot be scored against a specific prediction.
    prediction_id: int | None = None
    stress_confirmed: bool | None = None
    diagnosis: str | None = None
    yield_t_ha: float | None = Field(default=None, ge=0, le=30)
    notes: str | None = None
    reported_by: str | None = None
