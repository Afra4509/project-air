"""
Water Quality Synthetic Dataset Generator
==========================================
ESP32 IoT Water Quality Classification Project — Kota Pasuruan
CITE UP 2026 / Lomba Unper

WHAT THIS IS:
A rule-based synthetic data generator. Thresholds are drawn directly from
standards_reference.json (WHO, EPA, Permenkes RI 32/2017, PP No. 22/2021).
Every row's classification is computed transparently from those rules, NOT
copied from any real measurement claiming to be field data.

WHAT THIS IS NOT:
This is NOT a scrape of real sensor logs. No row should be presented as an
actual field measurement. The "source" field on each row cites the STANDARD
used to derive its classification, not a literal sensor reading citation.

WHY SYNTHETIC IS THE RIGHT CALL HERE:
Public literature does not contain bulk, machine-readable, row-level raw
sensor logs at competition scale. Treating literature-cited single data
points (n=1 per paper) as a "dataset" would be a few dozen rows at best
and would require fabricating the other 99% anyway. This generator instead
encodes the verified thresholds as a rule engine and samples realistically
around them — the standard, honest approach for bootstrapping an ML
classifier before real ESP32 field logs are available.

WHEN YOU GET REAL DATA:
Merge your real Pasuruan ESP32 logs in via merge_real_data() at the bottom.
Real rows should be tagged source="field_measurement_pasuruan" so they're
distinguishable from synthetic rows in the source field.
"""

import json
import random
import csv
import math

random.seed(42)  # reproducibility

# ---------------------------------------------------------------------------
# THRESHOLDS — pulled from standards_reference.json (cited sources)
# ---------------------------------------------------------------------------

THRESHOLDS = {
    "ph": {
        "excellent": (6.8, 7.6),       # WHO/EPA/Permenkes safe band, tight
        "good": (6.5, 8.5),            # full EPA secondary / Permenkes 32/2017 band
        "fair": (6.0, 9.0),            # mild deviation, recoverable with monitoring
        "poor": (5.0, 9.5),            # PP 22/2021 Kelas III/IV territory
        # outside poor band -> dangerous
        "source": "WHO GDWQ 4th ed.; US EPA Secondary DW Standards; Permenkes RI No.32/2017"
    },
    "turbidity_ntu": {
        "excellent": (0, 1),           # EPA filtered-system ceiling
        "good": (0, 5),                # EPA absolute ceiling / BIS exceptional allowance
        "fair": (5, 25),               # Permenkes 32/2017 air bersih ceiling
        "poor": (25, 50),              # PP 22/2021 Kelas III-IV river turbidity territory
        # > 50 -> dangerous
        "source": "US EPA 40 CFR Part 141; Permenkes RI No.32/2017 (25 NTU air bersih ceiling)"
    },
    "tds_ppm": {
        "excellent": (0, 300),         # WHO excellent / Permenkes 32/2017 ceiling
        "good": (300, 600),            # WHO good band
        "fair": (600, 900),            # WHO poor band starts
        "poor": (900, 1200),           # WHO unacceptable starts
        # > 1200 -> dangerous
        "source": "WHO TDS classification; Permenkes RI No.32/2017 (300 mg/L air bersih ceiling)"
    },
    "temperature_c": {
        # Modeled as deviation from tropical ambient baseline (~27C), per
        # PP 22/2021's "deviation from natural temperature" principle —
        # NOT a fixed absolute WHO number (none exists).
        "baseline_c": 27.0,
        "excellent_dev": 2.0,
        "good_dev": 3.0,               # PP 22/2021 "Dev 3" criterion
        "fair_dev": 5.0,
        "poor_dev": 8.0,
        "source": "PP No.22/2021 Lampiran VI (temperature deviation principle, Dev 3 criterion)"
    },
    "water_level_cm": {
        # NOTE: no water-quality literature assigns a "safe range" to this —
        # it's a hydrological/flood parameter. Modeled here only as a
        # PLAUSIBILITY range for sensor simulation (typical small river/
        # drainage channel in an Indonesian urban context), not a quality
        # threshold. It contributes a small hazard flag only at extremes
        # (near-dry or near-overflow), never to the core quality_score.
        "typical_min": 5,
        "typical_max": 250,
        "low_flag": 10,     # near-dry, sensor/ecological stress flag only
        "high_flag": 200,   # near-overflow flood-risk flag only
        "source": "No universal water-quality standard exists for this parameter (see standards_reference.json); range is a plausibility/simulation envelope only, not a cited threshold"
    }
}

CLASS_ORDER = ["Excellent", "Good", "Fair", "Poor", "Dangerous"]


def score_param(value, bands, lower_is_band=False):
    """
    Returns (sub_score 0-100, band_label) for a parameter given its
    excellent/good/fair/poor bands (tuples of (low, high)).
    """
    ex_lo, ex_hi = bands["excellent"]
    gd_lo, gd_hi = bands["good"]
    fr_lo, fr_hi = bands["fair"]
    pr_lo, pr_hi = bands["poor"]

    if ex_lo <= value <= ex_hi:
        # scale 90-100 within excellent band, centered
        center = (ex_lo + ex_hi) / 2
        spread = max((ex_hi - ex_lo) / 2, 1e-6)
        closeness = 1 - min(abs(value - center) / spread, 1)
        return 90 + 10 * closeness, "Excellent"
    elif gd_lo <= value <= gd_hi:
        # distance into the "good but not excellent" zone
        dist = min(abs(value - ex_lo), abs(value - ex_hi))
        span = max((gd_hi - gd_lo) - (ex_hi - ex_lo), 1e-6) / 2
        closeness = 1 - min(dist / span, 1)
        return 70 + 19 * closeness, "Good"
    elif fr_lo <= value <= fr_hi:
        dist = min(abs(value - gd_lo), abs(value - gd_hi))
        span = max((fr_hi - fr_lo) - (gd_hi - gd_lo), 1e-6) / 2
        closeness = 1 - min(dist / span, 1)
        return 45 + 24 * closeness, "Fair"
    elif pr_lo <= value <= pr_hi:
        dist = min(abs(value - fr_lo), abs(value - fr_hi))
        span = max((pr_hi - pr_lo) - (fr_hi - fr_lo), 1e-6) / 2
        closeness = 1 - min(dist / span, 1)
        return 20 + 24 * closeness, "Poor"
    else:
        # Dangerous: decay further the further out of range
        if value < pr_lo:
            overshoot = (pr_lo - value) / max(pr_lo, 1e-6)
        else:
            overshoot = (value - pr_hi) / max(pr_hi, 1e-6)
        sc = max(0, 19 - 19 * min(overshoot, 1))
        return sc, "Dangerous"


def score_temperature(value, t):
    dev = abs(value - t["baseline_c"])
    if dev <= t["excellent_dev"]:
        return 90 + 10 * (1 - dev / t["excellent_dev"]), "Excellent"
    elif dev <= t["good_dev"]:
        frac = (dev - t["excellent_dev"]) / (t["good_dev"] - t["excellent_dev"])
        return 70 + 19 * (1 - frac), "Good"
    elif dev <= t["fair_dev"]:
        frac = (dev - t["good_dev"]) / (t["fair_dev"] - t["good_dev"])
        return 45 + 24 * (1 - frac), "Fair"
    elif dev <= t["poor_dev"]:
        frac = (dev - t["fair_dev"]) / (t["poor_dev"] - t["fair_dev"])
        return 20 + 24 * (1 - frac), "Poor"
    else:
        overshoot = (dev - t["poor_dev"]) / t["poor_dev"]
        return max(0, 19 - 19 * min(overshoot, 1)), "Dangerous"


WEIGHTS = {"ph": 0.28, "turbidity_ntu": 0.27, "tds_ppm": 0.27, "temperature_c": 0.18}
CLASS_RANK = {c: i for i, c in enumerate(CLASS_ORDER)}


def classify_row(ph, turbidity, tds, temperature, water_level):
    s_ph, b_ph = score_param(ph, THRESHOLDS["ph"])
    s_turb, b_turb = score_param(turbidity, THRESHOLDS["turbidity_ntu"])
    s_tds, b_tds = score_param(tds, THRESHOLDS["tds_ppm"])
    s_temp, b_temp = score_temperature(temperature, THRESHOLDS["temperature_c"])

    quality_score = round(
        s_ph * WEIGHTS["ph"] + s_turb * WEIGHTS["turbidity_ntu"] +
        s_tds * WEIGHTS["tds_ppm"] + s_temp * WEIGHTS["temperature_c"], 1
    )

    # Overall classification = worst-offender-aware: take the weighted score
    # band, but never let it look better than the worst parameter's band by
    # more than one tier, and never softer than the SECOND-worst parameter's
    # band at all (prevents two simultaneously-poor parameters being averaged
    # away into a falsely comfortable "Fair" result).
    bands = [b_ph, b_turb, b_tds, b_temp]
    ranked_bands = sorted((CLASS_RANK[b] for b in bands), reverse=True)
    worst_rank = ranked_bands[0]
    second_worst_rank = ranked_bands[1]

    if quality_score >= 90:
        score_band = "Excellent"
    elif quality_score >= 70:
        score_band = "Good"
    elif quality_score >= 45:
        score_band = "Fair"
    elif quality_score >= 20:
        score_band = "Poor"
    else:
        score_band = "Dangerous"

    score_rank = CLASS_RANK[score_band]
    # floor: can't be more than 1 tier better than the single worst parameter
    floor_vs_worst = worst_rank - 1
    # floor: can't be ANY tier better than the second-worst parameter
    # (i.e. two simultaneously-bad params should not get averaged away)
    floor_vs_second = second_worst_rank
    final_rank = max(score_rank, floor_vs_worst, floor_vs_second)
    final_class = CLASS_ORDER[min(final_rank, len(CLASS_ORDER) - 1)]

    # water_level hazard flag (does not change quality_score, only reason text)
    wl = THRESHOLDS["water_level_cm"]
    level_note = ""
    if water_level <= wl["low_flag"]:
        level_note = " Water level critically low (possible drought/blockage stress)."
    elif water_level >= wl["high_flag"]:
        level_note = " Water level critically high (flood risk, not a quality indicator)."

    reasons = []
    param_labels = {"ph": f"pH {ph}", "turbidity_ntu": f"turbidity {turbidity} NTU",
                     "tds_ppm": f"TDS {tds} ppm", "temperature_c": f"temperature {temperature}\u00b0C"}
    param_keys = ["ph", "turbidity_ntu", "tds_ppm", "temperature_c"]
    band_by_key = dict(zip(param_keys, bands))
    worst_label = CLASS_ORDER[worst_rank]
    offending_params = [k for k in param_keys if CLASS_RANK[band_by_key[k]] == worst_rank]
    second_offending_params = [k for k in param_keys if CLASS_RANK[band_by_key[k]] == second_worst_rank and k not in offending_params]

    if worst_rank >= CLASS_RANK["Poor"]:
        flagged = offending_params + second_offending_params
        reasons.append(f"{', '.join(param_labels[k] for k in flagged)} outside Permenkes/WHO/EPA safe range ({worst_label.lower()} tier)")
    else:
        reasons.append(f"All measured parameters within {final_class.lower()} tier per WHO/EPA/Permenkes RI 32/2017 thresholds")
    reason = "; ".join(reasons) + "." + level_note

    sources_used = sorted(set([
        THRESHOLDS["ph"]["source"], THRESHOLDS["turbidity_ntu"]["source"],
        THRESHOLDS["tds_ppm"]["source"], THRESHOLDS["temperature_c"]["source"]
    ]))

    return {
        "quality_score": quality_score,
        "classification": final_class,
        "reason": reason,
        "source": " | ".join(sources_used),
        "confidence": round(0.78 + 0.15 * random.random(), 2)  # synthetic-data confidence, see note below
    }


def sample_value(low, high, mode_bias=None):
    """Triangular-ish sampling for more realistic clustering than uniform."""
    if mode_bias is None:
        mode_bias = (low + high) / 2
    return round(random.triangular(low, high, mode_bias), 2)


def generate_row():
    """
    Sample sensor values across the full plausible spectrum (clean to
    heavily polluted) so the resulting dataset has balanced class coverage
    for ML training, not just "normal tap water" clustering.
    """
    regime = random.choices(
        ["clean", "mild", "moderate", "polluted", "extreme"],
        weights=[0.22, 0.20, 0.20, 0.20, 0.18]
    )[0]

    if regime == "clean":
        ph = sample_value(6.8, 7.6)
        turbidity = sample_value(0.1, 3, mode_bias=0.8)
        tds = sample_value(30, 280, mode_bias=120)
        temperature = sample_value(25, 29, mode_bias=27)
    elif regime == "mild":
        ph = sample_value(6.3, 8.7)
        turbidity = sample_value(1, 10, mode_bias=4)
        tds = sample_value(200, 600, mode_bias=350)
        temperature = sample_value(23, 31, mode_bias=27.5)
    elif regime == "moderate":
        ph = sample_value(5.8, 9.3)
        turbidity = sample_value(8, 30, mode_bias=18)
        tds = sample_value(500, 950, mode_bias=700)
        temperature = sample_value(21, 33, mode_bias=28)
    elif regime == "polluted":
        ph = sample_value(4.8, 10.2)
        turbidity = sample_value(20, 60, mode_bias=38)
        tds = sample_value(850, 1400, mode_bias=1050)
        temperature = sample_value(18, 36, mode_bias=29)
    else:  # extreme
        ph = sample_value(2.5, 12.5)
        turbidity = sample_value(45, 120, mode_bias=70)
        tds = sample_value(1200, 3200, mode_bias=1700)
        temperature = sample_value(15, 40, mode_bias=30)

    water_level = round(random.triangular(3, 260, 80), 1)

    ph = round(ph, 2)
    turbidity = round(max(0, turbidity), 2)
    tds = round(max(0, tds), 1)
    temperature = round(temperature, 1)

    result = classify_row(ph, turbidity, tds, temperature, water_level)

    return {
        "ph": ph,
        "turbidity_ntu": turbidity,
        "water_level_cm": water_level,
        "temperature_c": temperature,
        "tds_ppm": tds,
        "quality_score": result["quality_score"],
        "classification": result["classification"],
        "reason": result["reason"],
        "source": result["source"],
        "data_type": "synthetic_rule_based",
        "confidence_score": result["confidence"]
    }


def generate_dataset(n=5200):
    rows = [generate_row() for _ in range(n)]
    # report class balance
    from collections import Counter
    counts = Counter(r["classification"] for r in rows)
    return rows, counts


def merge_real_data(synthetic_rows, real_csv_path):
    """
    Call this later once you have actual ESP32 logs from Pasuruan.
    Expects a CSV with columns: ph,turbidity_ntu,water_level_cm,temperature_c,tds_ppm
    Classifies them with the SAME rule engine (for label consistency) but
    tags them as real field data in the source/data_type fields.
    """
    merged = list(synthetic_rows)
    with open(real_csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ph = float(row["ph"]); turb = float(row["turbidity_ntu"])
            tds = float(row["tds_ppm"]); temp = float(row["temperature_c"])
            wl = float(row["water_level_cm"])
            result = classify_row(ph, turb, tds, temp, wl)
            merged.append({
                "ph": ph, "turbidity_ntu": turb, "water_level_cm": wl,
                "temperature_c": temp, "tds_ppm": tds,
                "quality_score": result["quality_score"],
                "classification": result["classification"],
                "reason": result["reason"],
                "source": "field_measurement_pasuruan_esp32",
                "data_type": "real_field_measurement",
                "confidence_score": 0.95
            })
    return merged


if __name__ == "__main__":
    rows, counts = generate_dataset(5200)
    print("Class balance:", dict(counts))

    with open("water_quality_dataset.json", "w") as f:
        json.dump({
            "_meta": {
                "total_rows": len(rows),
                "data_type": "synthetic_rule_based (see README.md before using for any non-training purpose)",
                "class_balance": dict(counts),
                "generated_from": "standards_reference.json thresholds (WHO, US EPA, Permenkes RI No.32/2017, PP No.22/2021)",
                "generator_seed": 42
            },
            "data": rows
        }, f, indent=2)

    with open("water_quality_dataset.csv", "w", newline="") as f:
        fieldnames = ["ph", "turbidity_ntu", "water_level_cm", "temperature_c", "tds_ppm",
                      "quality_score", "classification", "reason", "source", "data_type", "confidence_score"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print("Done.")
