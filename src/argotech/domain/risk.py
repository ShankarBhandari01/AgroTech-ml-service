"""Risk composition: Risk = Hazard x Exposure x Vulnerability (IPCC AR5/AR6 framing).

Keeping the terms separate makes each one independently testable, explainable to an extension
officer, and auditable for fairness; a single fused classifier allows none of these.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from argotech.domain import agronomy

# Retained upstream for fairness auditing only; must never enter the vulnerability score.
PROTECTED_ATTRIBUTES = frozenset({"head_gender", "household_max_education", "religion", "ethnicity"})


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


# --- Hazard component maps ---------------------------------------------------------------------
#
# Each component is a logistic, never exactly 0 or 1. A clamped ramp pins at 1.0 past its threshold,
# and `noisy_or` is then absorbed (prod(1 - h_i) = 0), erasing every other component and leaving
# ties across the top of the queue (docs/model-design.md 9.3).
#
# The map is asymmetric on purpose: RAMP_LO at u=0 ("no hazard") keeps four unstressed components
# from flooring combined hazard near 0.34, and RAMP_HI < 1 at u=1 ("severe") leaves headroom so two
# severe hazards still outrank one. `u` is 0 at the no-hazard threshold and 1 at severe.
RAMP_LO = 0.02
RAMP_HI = 0.90
_L0 = math.log(RAMP_LO / (1.0 - RAMP_LO))
_L1 = math.log(RAMP_HI / (1.0 - RAMP_HI))
RAMP_SOFTNESS = 1.0 / (_L1 - _L0)
RAMP_CENTRE = -_L0 * RAMP_SOFTNESS

# float64 can round a logistic to exactly 1.0, so the guard is applied to the value, not assumed.
_EPS = 1e-9


def _logistic(x: float) -> float:
    """Numerically stable 1 / (1 + exp(-x)); the naive form overflows below x = -709."""
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _no_saturate(h: float) -> float:
    """Keep a hazard strictly inside (0, 1) so noisy-OR can never be absorbed."""
    return min(max(h, _EPS), 1.0 - _EPS)


def _soft_ramp(u: float) -> float:
    """Smooth monotone map from stress `u` (0 = no hazard, 1 = severe) to RAMP_LO..RAMP_HI."""
    if math.isnan(u):
        return _EPS
    return _no_saturate(_logistic((u - RAMP_CENTRE) / RAMP_SOFTNESS))


# Mirrors `training.dataset.SEVERE_Z`. Restated, not imported, because serving must not depend on
# the training package; a test pins the two together.
SEVERE_ANOMALY_Z = -1.0

# Logistic width. A hard ramp gives exactly 0.0 to 68% of fields, and ties are invisible to a
# ranking (leave-one-cluster-out rho 0.351 -> 0.271).
ANOMALY_SOFTNESS = 0.5


def vegetation_hazard_from_anomaly(peer_anomaly_z: float | None) -> float:
    """Map a peer-standardised NDVI anomaly onto a vegetation hazard in [0, 1].

        h = 1 / (1 + exp((z - SEVERE_ANOMALY_Z) / ANOMALY_SOFTNESS))

    h = 0.5 at the severe cut. Shared by both `VEGETATION_HAZARD_SOURCE` options (see
    `serving/pipeline.py`): `model` passes the predicted 30-day `forward_z`, `persistence` passes
    today's observed `ndvi_z_peer`. The rankings are comparable; the magnitudes are not, since a
    regressor's output is compressed (predicted std 0.508 vs observed 1.165), so the model path
    returns smaller hazards for the same field.

    An absent anomaly yields 0.0: no canopy evidence, so the physical hazards carry the assessment.
    """
    if peer_anomaly_z is None or math.isnan(peer_anomaly_z):
        return 0.0
    return _no_saturate(_logistic(-(peer_anomaly_z - SEVERE_ANOMALY_Z) / ANOMALY_SOFTNESS))


def noisy_or(probabilities: list[float]) -> float:
    """Combine independent hazards: 1 - prod(1 - p_i). Two 0.4 hazards give 0.64, so they compound."""
    out = 1.0
    for p in probabilities:
        out *= (1.0 - _clamp01(p))
    return 1.0 - out


# --- Hazard: intensity of an adverse agro-climatic event, from physics and epidemiology, so it
# --- exists for every field with no training labels.

@dataclass
class Hazard:
    drought: float
    disease: float
    heat: float
    vegetation: float
    pest: float
    excess_rain: float
    weeds: float
    combined: float
    dominant: str

    def as_dict(self) -> dict:
        return asdict(self)


def assess_hazard(water_satisfaction: float, dry_spell_days: int,
                  cumulative_dsv: int, heat_days: int,
                  vegetation: float = 0.0,
                  spray_threshold: int = 18,
                  gdd_since_onset: float | None = None,
                  rain_anomaly_mm: float | None = None,
                  weed_pressure: float | None = None) -> Hazard:
    """Map agronomic indicators onto hazard intensities in [0, 1].

    `vegetation` is the canopy hazard from `vegetation_hazard_from_anomaly`; leave it at 0 for the
    pure physics/epidemiology baseline. The mappings are monotone priors, to be replaced component
    by component as outcome labels accumulate (docs/model-design.md, phase 2).
    """
    # Water stress: satisfaction 1.0 is no hazard, 0.4 is severe. A 10+ day dry spell is damaging
    # even when the seasonal total looks adequate, so it enters separately.
    drought = _soft_ramp((1.0 - water_satisfaction - 0.15) / 0.5)
    drought = max(drought, _soft_ramp((dry_spell_days - 7) / 14.0))

    # Disease: the accumulated severity value relative to the published spray threshold.
    disease = _soft_ramp(cumulative_dsv / max(1, spray_threshold))

    # Heat: days above the pollen-viability threshold during flowering. Three such days is severe.
    heat = _soft_ramp(heat_days / 3.0)

    # The terms below contribute ONLY when their upstream is supplied. A component with no data must
    # add nothing, not a constant: `noisy_or` compounds, so a constant would raise every field's
    # combined hazard without separating any of them.

    # Pest: fall armyworm degree-day generations. One generation is the scouting trigger; three is
    # heavy pressure.
    if gdd_since_onset is None:
        pest = 0.0
    else:
        generations = agronomy.fall_armyworm_generations(gdd_since_onset)
        pest = _soft_ramp((generations - 1.0) / 2.0)

    # Excess rain: waterlogging and lodging, which `water_satisfaction` (a ratio capped at 1.0)
    # cannot express. Measured as an anomaly against the site's own climatology.
    if rain_anomaly_mm is None:
        excess_rain = 0.0
    else:
        excess_rain = _soft_ramp((rain_anomaly_mm - 50.0) / 100.0)

    # Weeds: no feed carries a weeding signal, so this stays inert unless a caller supplies survey
    # data.
    weeds = 0.0 if weed_pressure is None else _soft_ramp(float(weed_pressure))

    parts = {"drought": drought, "disease": disease, "heat": heat,
             "vegetation": _no_saturate(_clamp01(vegetation)),
             "pest": pest, "excess_rain": excess_rain, "weeds": weeds}
    dominant = max(parts, key=parts.get) if max(parts.values()) > 0.05 else "none"

    # Round BEFORE the saturation guard: round(x, 3) or noisy_or of capped components can reach
    # exactly 1.0 in float64, so the guard must be the last thing to touch the value.
    # 6dp because `combined` is ranked and rounding generates ties (3dp collapsed 140 values to 8).
    return Hazard(
        drought=_no_saturate(round(drought, 6)),
        disease=_no_saturate(round(disease, 6)),
        heat=_no_saturate(round(heat, 6)),
        vegetation=_no_saturate(round(_clamp01(vegetation), 6)),
        pest=round(pest, 6),
        excess_rain=round(excess_rain, 6),
        weeds=round(weeds, 6),
        combined=_no_saturate(round(noisy_or(list(parts.values())), 6)),
        dominant=dominant,
    )


# --- Exposure: the value at stake, in currency, which makes the score rankable across farmers.

@dataclass
class Exposure:
    area_ha: float
    expected_yield_t_ha: float
    price_per_t: float
    value_at_risk: float

    def as_dict(self) -> dict:
        return asdict(self)


def assess_exposure(area_ha: float, expected_yield_t_ha: float, price_per_t: float) -> Exposure:
    return Exposure(
        area_ha=area_ha,
        expected_yield_t_ha=expected_yield_t_ha,
        price_per_t=price_per_t,
        value_at_risk=round(max(0.0, area_ha * expected_yield_t_ha * price_per_t), 2),
    )


# --- Vulnerability: inability to absorb the shock, in [0, 1], built only from attributes a farmer
# --- or programme can change.

# Coping-capacity weight per factor.
COPING_FACTORS = {
    "has_irrigation": 1.0,
    "has_extension_access": 0.8,
    "received_credit": 0.7,
    "used_fertilizer": 0.5,
    "crop_diversity": 0.8,   # normalised 0-1 upstream
    "asset_score": 1.0,      # normalised 0-1 upstream
    "market_access": 0.6,    # normalised 0-1 upstream
}

# Wording for a gap in each factor. Kept beside COPING_FACTORS so a missing label is obvious; a
# mechanically derived phrase read "Limited coping capacity: has irrigation", inverting the meaning.
COPING_GAP_LABELS = {
    "has_irrigation": "No irrigation available",
    "has_extension_access": "No contact with an extension officer",
    "received_credit": "No access to credit",
    "used_fertilizer": "No fertiliser applied",
    "crop_diversity": "Little crop diversification",
    "asset_score": "Few productive assets",
    "market_access": "Poor market access",
}


def describe_gap(factor: str) -> str:
    """Wording for a coping-capacity gap; an unlabelled factor reads "Missing: <factor>"."""
    return COPING_GAP_LABELS.get(factor, f"Missing: {factor.replace('_', ' ')}")


@dataclass
class Vulnerability:
    score: float
    coping_capacity: float
    gaps: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def assess_vulnerability(signals: dict[str, float]) -> Vulnerability:
    """Weighted coping capacity, inverted. `signals` values are 0-1 (booleans as 0/1).

    Raises on a protected attribute: a fairness constraint that is only a comment gets violated the
    first time someone adds a column.
    """
    leaked = PROTECTED_ATTRIBUTES & signals.keys()
    if leaked:
        raise ValueError(f"protected attributes must not drive vulnerability: {sorted(leaked)}")

    weighted = 0.0
    total_weight = 0.0
    gaps = []
    for name, weight in COPING_FACTORS.items():
        value = _clamp01(float(signals.get(name, 0.0)))
        weighted += weight * value
        total_weight += weight
        if value < 0.34:
            gaps.append(name)

    capacity = weighted / total_weight if total_weight else 0.0
    return Vulnerability(
        score=round(1.0 - capacity, 3),
        coping_capacity=round(capacity, 3),
        gaps=gaps,
    )


# --- Composition ----------------------------------------------------------------------------------

@dataclass
class RiskAssessment:
    risk_score: float            # 0-100, the *rate* of expected loss — comparable across farms
    expected_loss: float         # currency — what to rank a triage queue by
    severity: str
    hazard: Hazard
    exposure: Exposure
    vulnerability: Vulnerability

    def as_dict(self) -> dict:
        return {
            "risk_score": self.risk_score,
            "expected_loss": self.expected_loss,
            "severity": self.severity,
            "hazard": self.hazard.as_dict(),
            "exposure": self.exposure.as_dict(),
            "vulnerability": self.vulnerability.as_dict(),
        }


# Crop fraction lost when the hazard fully materialises on a maximally vulnerable farm. A stated
# constant until realised harvest outcomes exist to calibrate it.
MAX_LOSS_FRACTION = 0.6

# Severity bands on `risk_score` as `(lower_bound, name)`, highest first. UNCALIBRATED: `risk_score`
# is bimodal (p50 89.2, p25 7.6), so the cuts sit in a region holding ~8% of fields and the output
# is near-binary (63% CRITICAL / 29% NORMAL). Moving the cuts cannot fix that; band by capacity
# (quantiles of the served population) once `predictions` has traffic.
SEVERITY_BANDS = ((65.0, "CRITICAL"), (35.0, "ELEVATED"), (15.0, "WATCH"), (float("-inf"), "NORMAL"))


def assess_risk(hazard: Hazard, exposure: Exposure, vulnerability: Vulnerability) -> RiskAssessment:
    """Compose the three terms into a loss rate and an absolute expected loss.

    Vulnerability modulates (0.5 + 0.5v) rather than multiplies, so a well-resourced farm facing a
    severe hazard is still flagged.
    """
    loss_rate = hazard.combined * (0.5 + 0.5 * vulnerability.score) * MAX_LOSS_FRACTION
    exact = 100.0 * _clamp01(loss_rate / MAX_LOSS_FRACTION)

    # 4dp: `risk_score` is the ranked queue key and 1dp left ties (the 50th and 51st farmer tied).
    # Display rounding belongs to whatever renders it.
    score = round(exact, 4)

    # Severity reads `exact` so display rounding can never decide a band.
    severity = next(name for cut, name in SEVERITY_BANDS if exact >= cut)

    return RiskAssessment(
        risk_score=score,
        expected_loss=round(exposure.value_at_risk * loss_rate, 2),
        severity=severity,
        hazard=hazard,
        exposure=exposure,
        vulnerability=vulnerability,
    )
