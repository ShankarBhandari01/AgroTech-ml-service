"""Prediction pipeline: measurements in, decomposed risk out.

The feature row comes from `features.agronomic.build`, the same function that built the training
set, which is the guarantee against train/serve skew. The learned model supplies only the
*vegetation hazard* term of the `domain.risk` composition (docs/model-design.md §4.5).
"""

from __future__ import annotations

import functools
import logging
import uuid
from typing import Any

import pandas as pd
import requests
from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import text
from sqlalchemy.orm import Session

from argotech.config import settings
from argotech.data import backend_schema, meteo, store
from argotech.data.sentinel import sentinel_client
from argotech.domain import agronomy, indices, risk
from argotech.features.agronomic import (
    WINDOW_DAYS,
    assign_cluster,
    build,
    cluster_relative_row,
    nearest_sar,
    peer_bucket,
    peer_reference,
    radar_block,
    satellite_block,
)
from argotech.models.registry import ModelManager
from argotech.serving.schemas.request import FarmerPredictionRequest
from argotech.serving.schemas.response import (
    CropHealthDetail,
    HazardDetail,
    InferenceDetail,
    MicroclimateMetrics,
    PredictionProbabilities,
    PredictionResponse,
    RiskAssessmentDetail,
    SpatiotemporalIndices,
    VulnerabilityDetail,
)

logger = logging.getLogger(__name__)

OPEN_METEO_TIMEOUT_SECONDS = 6

# Stored in `predictions.model_version` on the persistence path. Bump if
# `vegetation_hazard_from_anomaly` changes shape.
PERSISTENCE_VERSION = "persistence-v1"


def _severity_to_probabilities(hazard: float) -> PredictionProbabilities:
    """Encode a scalar vegetation hazard as the 3-class vector the Kotlin client requires.

    Mass goes on the two classes adjacent to `hazard`, the unique distribution with
    h = 0.5 * p_medium + p_high, so expected severity recovers the hazard exactly. It encodes one
    scalar; it is not a confidence (`probabilities_of` says so on the wire).
    """
    h = max(0.0, min(1.0, hazard))
    if h <= 0.5:
        low, medium, high = 1.0 - 2.0 * h, 2.0 * h, 0.0
    else:
        low, medium, high = 0.0, 2.0 - 2.0 * h, 2.0 * h - 1.0
    return PredictionProbabilities(low=round(low, 3), medium=round(medium, 3), high=round(high, 3))


# ponytail: static farm-gate prices (USD/tonne); wire to a market-price feed when one exists.
FARMGATE_PRICE_USD_PER_T = {"maize": 250.0, "sorghum": 230.0, "rice": 420.0, "cassava": 120.0}
DEFAULT_PRICE_USD_PER_T = 250.0

# Per-crop (median, p05, p95) yield in t/ha over sole-cropped plots, from GHS-Panel Wave 5
# (experiments/E07-lsms/). A national survey sample, so a prior rather than a measurement of any
# registered farmer, and it agrees with FAO only for some crops (see FINDINGS.md). Yield drives 42%
# of `expected_loss` variance, so a crop-blind baseline biased the queue.
YIELD_BASELINE_T_HA = {
    "maize":   (0.80, 0.05, 7.50),      # n=875
    "sorghum": (0.84, 0.12, 5.36),      # n=182
    "rice":    (1.75, 0.20, 18.70),     # n=487
    "cassava": (2.50, 0.13, 31.09),     # n=535
    "millet":  (0.63, 0.13, 6.97),      # n=122
    "cowpea":  (0.56, 0.03, 8.24),      # n=42
}
DEFAULT_YIELD_T_HA = (1.25, 0.09, 17.88)   # all sole-cropped plots, n=3013

# NDVI sensitivity as a proportion of the crop's baseline, since the same greenness cannot add the
# same tonnage to millet as to cassava.
YIELD_NDVI_SENSITIVITY = 3.5 / 1.5
YIELD_NDVI_ANCHOR = 0.4


def _leaf_wetness(lat: float, lon: float) -> list:
    """Per-day (mean temperature during the wet period, wet hours) from hourly Open-Meteo.

    Separate from the daily feature call: leaf wetness duration needs sub-daily resolution.
    """
    url = (f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
           f"&hourly=temperature_2m,relative_humidity_2m&past_days=14&forecast_days=1&timezone=UTC")
    try:
        res = requests.get(url, timeout=OPEN_METEO_TIMEOUT_SECONDS)
        res.raise_for_status()
        hourly = res.json().get("hourly", {})
        temps, rhs = hourly.get("temperature_2m", []), hourly.get("relative_humidity_2m", [])
    except Exception as e:  # noqa: BLE001
        logger.warning("hourly weather unavailable for (%.4f, %.4f): %s", lat, lon, e)
        return []

    days = []
    for start in range(0, len(temps) - 23, 24):
        t_day = [t for t in temps[start:start + 24] if t is not None]
        # strict=False: a partial response can have a shorter humidity series; that day gets
        # fewer wet hours rather than failing the whole prediction.
        wet = [t for t, rh in zip(temps[start:start + 24], rhs[start:start + 24], strict=False)
               if t is not None and rh is not None and rh >= 90]
        if wet:
            days.append((sum(wet) / len(wet), len(wet)))
        elif t_day:
            days.append((sum(t_day) / len(t_day), 0))
    return days


async def gather_upstream(lat: float, lon: float, crop: str,
                          cluster_bounds: dict, peer_stats: dict) -> tuple[dict, dict]:
    """Every upstream call for one field: ERA5 daily, Sentinel-2 history, hourly leaf wetness and
    the rainfall climatology. Returns `(feature_row, context)`.

    The nightly precompute and the live request path both use this, so a precomputed prediction and
    a live one are the same computation.
    """
    payload = await run_in_threadpool(functools.partial(meteo.fetch_recent, lat, lon, 92))
    history = await run_in_threadpool(sentinel_client.fetch_history, lat, lon, 365)
    sar = await run_in_threadpool(sentinel_client.fetch_sar_history, lat, lon, 365)
    wet_days = await run_in_threadpool(_leaf_wetness, lat, lon)

    if not payload:
        raise HTTPException(503, "Weather upstream unavailable; cannot build features.")
    daily = meteo.daily_frame(payload)
    if len(daily["time"]) < WINDOW_DAYS:
        raise HTTPException(503, "Insufficient weather history for the 90-day feature window.")
    # A variable missing from the whole response would read as a zero series (no evapotranspiration
    # means no water demand), so the field would look perfectly watered. Refuse instead.
    if not meteo.has_all_variables(daily):
        raise HTTPException(503, "Weather upstream returned an incomplete variable set.")

    # ---- canopy state ----
    crop_health = None
    if history:
        latest = history[-1]
        series = [o["ndvi"] for o in history]
        mean = sum(series) / len(series)
        # Radar joins on the nearest date within `nearest_sar`'s tolerance, as in training.
        matched_sar = nearest_sar(sar, latest["sensing_date"])
        # Standardise against the artifact's (cluster, month) reference, as `dataset.py` did.
        # Serving holds one row and cannot compute a cohort; using the site's own history instead
        # made this a seasonal self-anomaly (corr 0.626 with training, 25% sign flips).
        bucket = peer_bucket(assign_cluster(lat, lon, cluster_bounds), latest["sensing_date"])
        sat = {**satellite_block(latest, series[:-1], peer_reference(peer_stats, bucket, "ndvi")),
               **radar_block(matched_sar, peer_reference(peer_stats, bucket, "rvi"))}
        crop_health = indices.crop_health_index(
            current_ndvi=latest["ndvi"], ndmi_value=latest["ndwi"],
            ndvi_min=min(series), ndvi_max=max(series),
            peer_mean=mean,
            peer_std=(sum((v - mean) ** 2 for v in series) / len(series)) ** 0.5,
        ).as_dict()
        index_source, sensing_date = "sentinel-2", latest["sensing_date"]
    else:
        # No cloud-free scene: mark the canopy block unavailable and let the physical hazards carry
        # the assessment.
        sat = {"ndvi": 0.0, "ndmi": 0.0, "evi": 0.0, "vci": 50.0, "ndvi_z_peer": 0.0}
        index_source, sensing_date = "unavailable", None

    # ---- feature row (identical builder to training) ----
    clim = await run_in_threadpool(meteo.climatological_rain_30, lat, lon, daily["time"][-1][5:])
    site = {"latitude": lat, "longitude": lon,
            "elevation": payload.get("elevation", 0.0),
            "clim_rain_30": clim if clim is not None else sum(daily["precipitation_sum"][-30:])}
    row = build(daily, sat, site, crop)

    dsv_total, spray_due = agronomy.accumulate_dsv(
        [agronomy.daily_severity_value(t, h) for t, h in wet_days])

    return row, {
        "sat": sat,
        "index_source": index_source,
        "sensing_date": sensing_date,
        "crop_health": crop_health,
        "dsv_total": dsv_total,
        "spray_due": spray_due,
    }


class PredictionsService:
    def __init__(self, model_manager: ModelManager, data: FarmerPredictionRequest, db: Session):
        self.model_manager = model_manager
        self.data = data
        self.db = db
        # Set by `_fetch_farmer_data`; stays "provided" for callers passing a farmer object directly.
        self.farmer_source = "provided"

    # ------------------------------------------------------------------ data

    async def _fetch_farmer_data(self):
        # The deployed backend still sends only `farmer_id`, so the database read stays the
        # fallback. A payload skips the backend schema entirely.
        payload = getattr(self.data, "farmer", None)
        if payload is not None:
            self.farmer_source = "payload"
            logger.info("field=%s farmer data source=payload", self.data.farmer_id)
            return payload

        # user_id is a uuid column: a malformed id would reach Postgres as a cast error and surface
        # as a 500 with the SQL in the body. It is really a not-found.
        try:
            uuid.UUID(str(self.data.farmer_id))
        except (ValueError, AttributeError, TypeError) as e:
            raise HTTPException(
                404, f"Farmer '{self.data.farmer_id}' not found in database.") from e

        # One definition of this query, shared with jobs/precompute.py; two copies had drifted.
        result = await run_in_threadpool(
            backend_schema.fetch_farmer_features, self.db, self.data.farmer_id
        )
        if not result:
            raise HTTPException(404, f"Farmer '{self.data.farmer_id}' not found in database.")
        self.farmer_source = "database"
        logger.info("field=%s farmer data source=database", self.data.farmer_id)
        return result

    # ------------------------------------------------------------------ inference

    async def predict(self) -> PredictionResponse:
        return await self.predict_from_farmer_data(await self._fetch_farmer_data())

    async def predict_from_farmer_data(self, farmer) -> PredictionResponse:
        lat, lon = farmer.latitude, farmer.longitude
        if lat is None or lon is None:
            raise HTTPException(422, "Prediction requires latitude and longitude.")
        lat, lon = float(lat), float(lon)
        # Coldstart bounds its own input; the farmer path reads unvalidated coordinates from
        # farmer_profiles, and out-of-range values would 400 at every upstream.
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise HTTPException(422, f"Coordinates ({lat}, {lon}) are out of range.")
        crop = self._crop_name(farmer)
        field_id = self.data.farmer_id

        # Precomputed row if the nightly job has a fresh one, live upstream otherwise (a field
        # registered this morning still gets a prediction, once at full latency).
        # The model artifact loads regardless of VEGETATION_HAZARD_SOURCE: persistence reads
        # `ndvi_z_peer`, which is only meaningful against the artifact's peer reference.
        model, columns, artifact_version, bounds, stats, peer_ref = \
            self.model_manager.agronomic_model()

        # Offloaded: synchronous SQLAlchemy in `async def` blocks the event loop.
        cached = (await run_in_threadpool(store.read_latest_features, self.db, field_id)
                  if self.db is not None else None)
        if cached:
            row, ctx, feature_source = cached["features"], cached["context"], "precomputed"
        else:
            row, ctx = await gather_upstream(lat, lon, crop, bounds, peer_ref)
            feature_source = "live"

        sat = ctx["sat"]
        index_source = ctx["index_source"]
        crop_health = ctx.get("crop_health")
        dsv_total, spray_due = ctx["dsv_total"], ctx["spray_due"]

        # None means outside every trained region, i.e. the model is extrapolating.
        cluster = assign_cluster(lat, lon, bounds)
        if cluster is None:
            logger.warning("field=%s (%.4f, %.4f) falls outside every trained cluster — the "
                           "cluster-relative twins and the peer anomaly will be NaN", field_id,
                           lat, lon)

        # ---- vegetation hazard --------------------------------------------
        vegetation_hazard, probabilities = 0.0, None
        model_version = "none"
        probabilities_of = PredictionResponse.model_fields["probabilities_of"].default
        if index_source == "sentinel-2":
            if settings.VEGETATION_HAZARD_SOURCE == "model":
                # Derived here, not in `gather_upstream`, so rows stored by older precompute runs
                # still get their cluster-relative twins.
                row = {**row, **cluster_relative_row(row, stats.get(cluster))}
                model_version = artifact_version
                zhat = await run_in_threadpool(model.predict, pd.DataFrame([row])[columns])
                forecast_z = float(zhat[0])
                logger.info("field=%s forecast_z=%+.3f from model %s (cluster %s)",
                            field_id, forecast_z, model_version, cluster)
            else:
                # Persistence: today's observed anomaly, carried forward.
                forecast_z, model_version = row.get("ndvi_z_peer"), PERSISTENCE_VERSION

            # Same mapping for both sources, so rankings compare like-for-like; magnitudes do not
            # (see `vegetation_hazard_from_anomaly`).
            vegetation_hazard = risk.vegetation_hazard_from_anomaly(forecast_z)
            probabilities = _severity_to_probabilities(vegetation_hazard)
            probabilities_of = ("vegetation hazard (peer-relative canopy stress, 30-day horizon) — "
                                "encoded from a scalar, not a fitted posterior")

        # ---- composition ---------------------------------------------------
        hazard = risk.assess_hazard(
            water_satisfaction=row["water_satisfaction_30"],
            dry_spell_days=row["dry_spell_30"],
            cumulative_dsv=dsv_total,
            heat_days=row["heat_stress_days"],
            vegetation=vegetation_hazard,
            # `weed_pressure` is deliberately not passed: no feed carries a weeding signal.
            gdd_since_onset=row.get("gdd_since_onset"),
            rain_anomaly_mm=row.get("rain_anomaly_30"),
        )
        exposure = risk.assess_exposure(
            area_ha=self._parse_farm_size(farmer.farm_size),
            expected_yield_t_ha=self._expected_yield(farmer, sat["ndvi"], crop),
            price_per_t=FARMGATE_PRICE_USD_PER_T.get(crop.lower(), DEFAULT_PRICE_USD_PER_T),
        )
        vulnerability = risk.assess_vulnerability(self._coping_signals(farmer))
        assessment = risk.assess_risk(hazard, exposure, vulnerability)

        logger.info("field=%s crop=%s features=%s farmer_source=%s indices=%s model=%s -> %s "
                    "risk=%s%% dominant=%s vegetation=%.3f", field_id, crop, feature_source,
                    self.farmer_source, index_source, model_version, assessment.severity,
                    assessment.risk_score, hazard.dominant, vegetation_hazard)

        # ---- audit row -----------------------------------------------------
        # Written before returning so the id goes back to the agent app, which links its outcome
        # report to this prediction.
        prediction_id = None
        if self.db is not None:
            # Offloaded to keep the event loop free; still awaited, since the id is on the response.
            prediction_id = await run_in_threadpool(
                store.write_prediction,
                self.db, field_id, model_version, feature_source, row, assessment,
                probabilities.model_dump() if probabilities else None)

        # ---- response ------------------------------------------------------
        severity_to_class = {"NORMAL": 0, "WATCH": 0, "ELEVATED": 1, "CRITICAL": 2}
        pred_val = severity_to_class[assessment.severity]
        stage = agronomy.phenology_stage(row["gdd_since_onset"], crop)
        drivers = self._drivers(row, hazard, vulnerability, dsv_total, spray_due, crop_health)

        return PredictionResponse(
            field_id=field_id,
            prediction_id=prediction_id,
            model_version=model_version,
            feature_source=feature_source,
            features_computed_at=cached["computed_at"] if cached else None,
            crop_type=crop,
            phenology_stage=stage,
            prediction=pred_val,
            priority_label={0: "Low Priority", 1: "Medium Priority", 2: "High Priority"}[pred_val],
            risk_score_percent=assessment.risk_score,
            probabilities=probabilities or PredictionProbabilities(low=1.0, medium=0.0, high=0.0),
            probabilities_of=probabilities_of,
            top_risk_factors=drivers,
            inference=InferenceDetail(
                risk_level=assessment.severity,
                dominant_hazard=hazard.dominant,
                probability=round(hazard.combined, 3),
                primary_drivers=drivers[:4],
                model_contributed=index_source == "sentinel-2",
                cluster=cluster,
            ),
            risk_assessment=RiskAssessmentDetail(
                risk_score=assessment.risk_score,
                expected_loss_usd=assessment.expected_loss,
                value_at_risk_usd=exposure.value_at_risk,
                hazard=HazardDetail(**hazard.as_dict()),
                vulnerability=VulnerabilityDetail(**vulnerability.as_dict()),
            ),
            crop_health=CropHealthDetail(**crop_health) if crop_health else None,
            spatiotemporal_indices=SpatiotemporalIndices(
                ndvi=round(sat["ndvi"], 3), ndwi=round(sat["ndmi"], 3), evi=round(sat["evi"], 3),
                vci=round(sat["vci"], 1),
                canopy_stress_status=crop_health["status"] if crop_health else "Unavailable",
                source=index_source, sensing_date=ctx.get("sensing_date"),
            ),
            microclimate_metrics=MicroclimateMetrics(
                water_satisfaction_30d=row["water_satisfaction_30"],
                water_deficit_30d_mm=row["water_deficit_30"],
                longest_dry_spell_days=row["dry_spell_30"],
                rainfall_anomaly_30d_mm=row["rain_anomaly_30"],
                heat_stress_days=row["heat_stress_days"],
                cumulative_dsv=dsv_total,
                spray_threshold_reached=spray_due,
                gdd_since_onset=row["gdd_since_onset"],
            ),
            recommended_action=self._action(assessment, hazard, spray_due, stage, crop),
        )

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _crop_name(farmer) -> str:
        # Shared with the nightly precompute, including the "Maize" fallback.
        return backend_schema.dominant_crop(farmer.crops)

    @staticmethod
    def _parse_farm_size(val: Any) -> float:
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, str) and val.strip():
            try:
                return float(val.strip().split(" ")[0])
            except (ValueError, IndexError):
                return 1.0
        return 1.0

    @staticmethod
    def _expected_yield(farmer, ndvi: float, crop: str | None = None) -> float:
        """Reported yield if present; otherwise a per-crop NDVI-scaled baseline clipped to the
        crop's observed [p05, p95].

        A placeholder for the yield-anomaly regression (docs/model-design.md §4.4), which needs a
        season of harvest records.
        """
        reported = getattr(farmer, "yield_value", None)
        # Zero means an unfilled survey field, not a failed harvest; taken literally it sorts a
        # CRITICAL farm to the bottom of a queue ranked by expected loss.
        if reported is not None and float(reported) > 0:
            return float(reported)
        base, lo, hi = YIELD_BASELINE_T_HA.get((crop or "").strip().lower(), DEFAULT_YIELD_T_HA)
        estimate = base * (1.0 + YIELD_NDVI_SENSITIVITY * (ndvi - YIELD_NDVI_ANCHOR))
        return round(max(lo, min(hi, estimate)), 2)

    @staticmethod
    def _coping_signals(farmer) -> dict:
        """Vulnerability inputs. `head_gender` and `household_max_education` are deliberately absent
        — `risk.assess_vulnerability` rejects them (docs/model-design.md, P1-4)."""
        def num(attr, default=0.0):
            v = getattr(farmer, attr, None)
            return float(v) if v is not None else default

        return {
            "has_irrigation": 0.0,   # not captured by the current schema; add to farmers_ml_profiles
            "has_extension_access": 1.0 if getattr(farmer, "has_extension_access", None) else 0.0,
            "received_credit": 1.0 if getattr(farmer, "received_credit", None) else 0.0,
            "used_fertilizer": 1.0 if getattr(farmer, "used_fertilizer", None) else 0.0,
            "crop_diversity": min(1.0, num("crop_diversity_score") / 4.0),
            "asset_score": min(1.0, num("asset_score", 45.0) / 100.0),
            "market_access": min(1.0, num("market_access_score", 50.0) / 100.0),
        }

    @staticmethod
    def _drivers(row, hazard, vulnerability, dsv_total, spray_due, crop_health) -> list[str]:
        out = []
        if hazard.drought > 0.2:
            out.append(f"Water satisfaction {row['water_satisfaction_30']:.0%} over 30 days "
                       f"({row['water_deficit_30']:.0f} mm unmet demand)")
        if row["dry_spell_30"] >= 8:
            out.append(f"Longest dry spell {row['dry_spell_30']} days in the last 30")
        if spray_due:
            out.append(f"Blight severity values at {dsv_total}, spray threshold (18) reached")
        elif dsv_total >= 9:
            out.append(f"Blight severity values accumulating ({dsv_total}/18)")
        if row["heat_stress_days"]:
            out.append(f"{row['heat_stress_days']} days above 35 °C during flowering")
        if hazard.vegetation > 0.35:
            out.append(f"Model projects canopy stress relative to peers within 30 days "
                       f"(hazard {hazard.vegetation:.2f})")
        if crop_health and crop_health["score"] < 45:
            out.append(f"Crop Health Index {crop_health['score']:.0f}/100 — {crop_health['status']}")
        if row["rain_anomaly_30"] < -20:
            out.append(f"Rainfall {abs(row['rain_anomaly_30']):.0f} mm below the site's normal "
                       f"for this time of year")
        for gap in vulnerability.gaps[:2]:
            out.append(risk.describe_gap(gap))
        return out or ["No critical stress drivers detected"]

    @staticmethod
    def _action(assessment, hazard, spray_due, stage, crop) -> str:
        if spray_due:
            return ("Apply a protective fungicide within 24-48 h: accumulated blight severity has "
                    "reached the spray threshold, and dispatch an agent to confirm the diagnosis.")
        if hazard.dominant == "drought" and hazard.drought > 0.4:
            return (f"Prioritise supplemental irrigation — {crop} at {stage} is in water deficit. "
                    "Advise mulching and, if the deficit persists, staggered replanting.")
        if hazard.dominant == "heat":
            return ("Heat stress during flowering: advise irrigation timed to early morning to "
                    "reduce canopy temperature; expect pollination loss and plan for it.")
        if hazard.dominant == "disease":
            return (f"Blight severity is accumulating on {crop} at {stage}. Scout the lower canopy "
                    "for lesions now and have fungicide staged before the threshold is reached.")
        if hazard.dominant == "vegetation":
            return ("Canopy is projected to fall behind neighbouring fields. Schedule a scouting "
                    "visit to identify the cause before it shows in yield.")
        if assessment.severity in ("ELEVATED", "WATCH"):
            return "Increase monitoring frequency; no single dominant hazard yet."
        return "Maintain the standard fertiliser and weeding schedule."
