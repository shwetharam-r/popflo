"""Pure-Python cycle analytics & phase engine (stdlib only, plain Python types)."""

from __future__ import annotations

import math
import statistics
from datetime import date, timedelta

# Embedded population baseline for Standard mode when < 3 personal cycles exist.
BASELINE_STANDARD = {
    "mean": 27.55,
    "median": 28.0,
    "std": 2.05,
    "min_range": 22,
    "max_range": 36,
}

PERIMENOPAUSE_MIN_DATA_MSG = (
    "Log at least 3 cycles to see your personal variability range."
)

PERIMENOPAUSE_FOCUS_SYMPTOMS = [
    "hot_flashes",
    "night_sweats",
    "sleep_disruption",
    "joint_aches",
]

SYMPTOM_LABELS = {
    "cramps": "Cramps",
    "headache": "Headache",
    "bloating": "Bloating",
    "fatigue": "Fatigue",
    "acne": "Acne",
    "backache": "Backache",
    "cravings": "Cravings",
    "hot_flashes": "Hot Flashes",
    "night_sweats": "Night Sweats",
    "sleep_disruption": "Sleep Disruption",
    "joint_aches": "Joint Aches",
}

PHASE_INFO = {
    "Menstrual": {
        "short": "Rest & replenish",
        "tip": "Prioritize warmth, iron-rich foods, gentle stretching, and extra rest as hormone levels reset.",
        "fertile": "Low fertility",
        "color": "#5A1E2B",
    },
    "Follicular": {
        "short": "Rising energy",
        "tip": "Estrogen is climbing. A good window for creative work, strength training, and trying new routines.",
        "fertile": "Approaching fertile window",
        "color": "#6F8578",
    },
    "Ovulation Window": {
        "short": "Peak vitality",
        "tip": "Energy and focus often peak near ovulation. Stay hydrated and notice subtle body temperature or mood cues.",
        "fertile": "Fertile window",
        "color": "#B87D7B",
    },
    "Luteal": {
        "short": "Wind-down & care",
        "tip": "Progesterone leads. Favor steady meals, magnesium-rich snacks, lighter workouts, and earlier sleep.",
        "fertile": "Low fertility",
        "color": "#7A2E3E",
    },
}


def _quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile for a sorted non-empty list."""
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _iqr_bounds(values: list[int | float]) -> tuple[float, float, float, float]:
    """Return (q1, q3, iqr, fence_low, fence_high) -> simplified to (q1, q3, low, high)."""
    s = sorted(float(v) for v in values)
    q1 = _quantile(s, 0.25)
    q3 = _quantile(s, 0.75)
    iqr = q3 - q1
    return q1, q3, q1 - 1.5 * iqr, q3 + 1.5 * iqr


def _sample_skewness(values: list[int | float]) -> float:
    """Compute Pearson/Fisher moment skewness safely."""
    n = len(values)
    if n < 3:
        return 0.0
    mean = statistics.fmean(values)
    std = statistics.stdev(values)
    if std == 0:
        return 0.0
    m3 = sum((x - mean) ** 3 for x in values) / n
    return float(m3 / (std ** 3))


def extract_cycle_gaps(
    start_dates: list[date],
    mode: str = "standard",
) -> list[dict]:
    """Build chronological cycle intervals and flag valid gaps & IQR outliers.

    Gaps allowed:
    - standard: 15-90 days
    - perimenopause: 15-180 days (skips are valid natural patterns, never errors)
    """
    unique_sorted = sorted(set(start_dates))
    max_gap = 180 if mode == "perimenopause" else 90
    min_gap = 15

    raw_gaps = []
    for i in range(1, len(unique_sorted)):
        prev_d = unique_sorted[i - 1]
        curr_d = unique_sorted[i]
        gap = (curr_d - prev_d).days
        in_range = min_gap <= gap <= max_gap
        raw_gaps.append({
            "start_date": prev_d,
            "end_date": curr_d,
            "length": gap,
            "in_range": in_range,
            "is_outlier": False,
        })

    valid_lengths = [g["length"] for g in raw_gaps if g["in_range"]]
    if len(valid_lengths) >= 4:
        _, _, low, high = _iqr_bounds(valid_lengths)
        for g in raw_gaps:
            if g["in_range"] and (g["length"] < low or g["length"] > high):
                g["is_outlier"] = True

    return raw_gaps


def predict_next_cycle(
    cycle_lengths: list[int],
    mode: str = "standard",
    user_features: dict | None = None,
) -> dict:
    """Forecast next cycle length and window from historical cycle lengths.

    Isolated plug-in slot: a future ML model can replace this function while
    preserving the exact plain-Python dictionary return contract.
    """
    mode = "perimenopause" if mode == "perimenopause" else "standard"
    user_features = user_features or {}
    min_gap = 15
    max_gap = 180 if mode == "perimenopause" else 90

    in_range = [int(c) for c in cycle_lengths if min_gap <= int(c) <= max_gap]
    outlier_values: list[int] = []

    if len(in_range) >= 4:
        q1, q3, low, high = _iqr_bounds(in_range)
        outlier_values = [c for c in in_range if c < low or c > high]
        clean_for_standard = [c for c in in_range if low <= c <= high]
    else:
        clean_for_standard = list(in_range)

    # Exclude IQR outliers from standard forecasts; preserve full variability in perimenopause.
    working = clean_for_standard if (mode == "standard" and clean_for_standard) else in_range

    last_start: date | None = user_features.get("last_start_date")
    avg_period_len = int(user_features.get("avg_period_length") or 5)
    today: date = user_features.get("today") or date.today()
    days_since_last = (today - last_start).days if last_start else None

    rolling_3_std = None
    if len(in_range) >= 3:
        rolling_3_std = round(float(statistics.stdev(in_range[-3:])), 2)
    elif len(in_range) == 2:
        rolling_3_std = round(float(statistics.stdev(in_range)), 2)

    # Fewer than 3 valid cycles
    if len(in_range) < 3:
        if mode == "perimenopause":
            return {
                "ready": False,
                "source": "insufficient_data",
                "mode": mode,
                "cycle_count": len(in_range),
                "message": PERIMENOPAUSE_MIN_DATA_MSG,
                "predicted_length": None,
                "method": "none",
                "spread_days": None,
                "center_stat": None,
                "variability_stat": None,
                "skewness": None,
                "rolling_3_std": rolling_3_std,
                "outliers": outlier_values,
                "days_since_last": days_since_last,
                "next_period_start": None,
                "next_period_end": None,
                "window_start": None,
                "window_end": None,
                "variability_note": PERIMENOPAUSE_MIN_DATA_MSG,
                "min_range": None,
                "max_range": None,
            }

        # Standard baseline constant (< 3 cycles only)
        base_center = BASELINE_STANDARD["mean"]
        base_spread = max(2, int(round(BASELINE_STANDARD["std"])))
        pred_len = int(round(base_center))
        next_start = (last_start + timedelta(days=pred_len)) if last_start else None
        next_end = (next_start + timedelta(days=max(avg_period_len - 1, 0))) if next_start else None
        return {
            "ready": True,
            "source": "baseline",
            "mode": mode,
            "cycle_count": len(in_range),
            "message": "Using baseline cycle estimate (27.6d mean) until you log 3 cycles.",
            "predicted_length": pred_len,
            "method": "mean_std",
            "spread_days": base_spread,
            "center_stat": BASELINE_STANDARD["mean"],
            "variability_stat": BASELINE_STANDARD["std"],
            "skewness": 0.0,
            "rolling_3_std": rolling_3_std,
            "outliers": outlier_values,
            "days_since_last": days_since_last,
            "next_period_start": next_start,
            "next_period_end": next_end,
            "window_start": (next_start - timedelta(days=base_spread)) if next_start else None,
            "window_end": (next_start + timedelta(days=base_spread)) if next_start else None,
            "variability_note": f"Reference range {BASELINE_STANDARD['min_range']}–{BASELINE_STANDARD['max_range']} days.",
            "min_range": BASELINE_STANDARD["min_range"],
            "max_range": BASELINE_STANDARD["max_range"],
        }

    # 3+ valid cycles: choose median+IQR if |skew| > 0.5, else mean+std
    skew = _sample_skewness(working)
    if abs(skew) > 0.5:
        s_work = sorted(float(x) for x in working)
        center = _quantile(s_work, 0.5)
        iqr = _quantile(s_work, 0.75) - _quantile(s_work, 0.25)
        variability = iqr
        method = "median_iqr"
        spread_raw = max(iqr / 2.0, 1.0)
    else:
        center = float(statistics.fmean(working))
        variability = float(statistics.stdev(working)) if len(working) > 1 else 2.0
        method = "mean_std"
        spread_raw = max(variability, 1.0)

    # Wider honest range in perimenopause mode
    if mode == "perimenopause":
        spread_days = max(4, int(math.ceil(spread_raw * 1.35)))
        if rolling_3_std and rolling_3_std >= 10:
            variability_note = (
                f"High cycle variability (±{spread_days}d). Skipped or long cycles are common in perimenopause."
            )
        else:
            variability_note = (
                f"Wider transition window (±{spread_days}d) reflecting natural hormone shifts."
            )
    else:
        spread_days = max(1, int(math.ceil(spread_raw)))
        variability_note = (
            f"Based on {len(working)} regular cycle{'s' if len(working) != 1 else ''}"
            + (f" ({len(outlier_values)} outlier excluded)." if outlier_values else ".")
        )

    pred_len = int(round(center))
    next_start = (last_start + timedelta(days=pred_len)) if last_start else None
    next_end = (next_start + timedelta(days=max(avg_period_len - 1, 0))) if next_start else None

    return {
        "ready": True,
        "source": "personal",
        "mode": mode,
        "cycle_count": len(in_range),
        "message": variability_note,
        "predicted_length": pred_len,
        "method": method,
        "spread_days": spread_days,
        "center_stat": round(center, 2),
        "variability_stat": round(variability, 2),
        "skewness": round(skew, 3),
        "rolling_3_std": rolling_3_std,
        "outliers": outlier_values,
        "days_since_last": days_since_last,
        "next_period_start": next_start,
        "next_period_end": next_end,
        "window_start": (next_start - timedelta(days=spread_days)) if next_start else None,
        "window_end": (next_start + timedelta(days=spread_days)) if next_start else None,
        "variability_note": variability_note,
        "min_range": min(in_range),
        "max_range": max(in_range),
    }


def determine_phase_for_day(
    cycle_day: int,
    cycle_length: int,
    period_length: int = 5,
) -> str:
    """Map a 1-indexed cycle day to one of the 4 physiological phases."""
    if cycle_day <= max(period_length, 1):
        return "Menstrual"
    ov_day = max(period_length + 3, cycle_length - 14)
    ov_start = max(period_length + 1, ov_day - 2)
    ov_end = ov_day + 2
    if cycle_day < ov_start:
        return "Follicular"
    if cycle_day <= ov_end:
        return "Ovulation Window"
    return "Luteal"


def map_date_to_phase(
    target_date: date,
    sorted_starts: list[date],
    default_cycle_len: int = 28,
    default_period_len: int = 5,
) -> tuple[str | None, int | None]:
    """Find the cycle phase and cycle day for a given historical date."""
    if not sorted_starts:
        return None, None
    prior_idx = None
    for i, s in enumerate(sorted_starts):
        if s <= target_date:
            prior_idx = i
        else:
            break
    if prior_idx is None:
        return None, None

    start = sorted_starts[prior_idx]
    day_in_cycle = (target_date - start).days + 1
    if prior_idx + 1 < len(sorted_starts):
        c_len = (sorted_starts[prior_idx + 1] - start).days
    else:
        c_len = default_cycle_len
    if c_len < 15 or c_len > 180:
        c_len = default_cycle_len
    return determine_phase_for_day(day_in_cycle, c_len, default_period_len), day_in_cycle


def build_dashboard_analytics(
    cycles: list[dict],
    daily_logs: list[dict],
    mode: str = "standard",
    today: date | None = None,
) -> dict:
    """Compute complete plain-Python analytics payload for dashboard & history views."""
    today = today or date.today()
    mode = "perimenopause" if mode == "perimenopause" else "standard"

    cycles_asc = sorted(cycles, key=lambda c: c["start_date"])
    start_dates = [c["start_date"] for c in cycles_asc]
    period_lengths = [int(c.get("period_length") or 5) for c in cycles_asc]
    avg_period_len = int(round(statistics.fmean(period_lengths))) if period_lengths else 5

    gaps = extract_cycle_gaps(start_dates, mode=mode)
    valid_lengths = [g["length"] for g in gaps if g["in_range"]]

    last_start = start_dates[-1] if start_dates else None
    forecast = predict_next_cycle(
        valid_lengths,
        mode=mode,
        user_features={
            "last_start_date": last_start,
            "avg_period_length": avg_period_len,
            "today": today,
        },
    )

    days_since_last = (today - last_start).days if last_start else None
    cycle_day = (days_since_last + 1) if days_since_last is not None and days_since_last >= 0 else None
    est_cycle_len = forecast["predicted_length"] or (int(round(statistics.fmean(valid_lengths))) if valid_lengths else 28)

    if mode == "perimenopause":
        phase_name = "Transition Tracking"
        if cycle_day is not None and cycle_day <= avg_period_len:
            phase_name = "Menstrual"
        phase_tip = (
            "Focus on patterns rather than strict dates: track hot flashes, night sweats, "
            "sleep shifts, and joint aches to share at check-ups."
        )
        fertile_status = "Variability focus"
        ring_progress = 0.0
        if days_since_last is not None and forecast["min_range"] and forecast["max_range"]:
            denom = max(forecast["max_range"], 35)
            ring_progress = min(max(days_since_last / denom, 0.06), 1.0)
        elif days_since_last is not None:
            ring_progress = min(max(days_since_last / 45.0, 0.06), 1.0)
        ovulation_window = None
    else:
        if cycle_day is not None:
            phase_name = determine_phase_for_day(cycle_day, est_cycle_len, avg_period_len)
            ring_progress = min(max(cycle_day / max(est_cycle_len, 1), 0.05), 1.0)
        else:
            phase_name = "Ready to start"
            ring_progress = 0.0
        info = PHASE_INFO.get(phase_name, {"tip": "Log your latest period start date to unlock phase guidance.", "fertile": "Log cycle to estimate"})
        phase_tip = info["tip"]
        fertile_status = info["fertile"]
        if last_start:
            ov_day = max(avg_period_len + 3, est_cycle_len - 14)
            ovulation_window = {
                "start": last_start + timedelta(days=max(ov_day - 3, 1)),
                "end": last_start + timedelta(days=max(ov_day + 1, 1)),
                "peak": last_start + timedelta(days=max(ov_day - 1, 1)),
            }
        else:
            ovulation_window = None

    # Symptom frequency & phase mapping
    symptom_counts: dict[str, int] = {}
    phase_symptoms: dict[str, dict[str, int]] = {}
    six_months_ago = today - timedelta(days=183)
    recent_symptom_counts: dict[str, int] = {}
    recent_mood_counts: dict[str, int] = {}
    recent_energies: list[int] = []

    for log in daily_logs:
        log_date = log["date"]
        syms = log.get("symptoms") or []
        phase_label, _ = map_date_to_phase(log_date, start_dates, est_cycle_len, avg_period_len)
        for s in syms:
            if s not in SYMPTOM_LABELS:
                continue
            symptom_counts[s] = symptom_counts.get(s, 0) + 1
            if phase_label:
                bucket = phase_symptoms.setdefault(phase_label, {})
                bucket[s] = bucket.get(s, 0) + 1
            if log_date >= six_months_ago:
                recent_symptom_counts[s] = recent_symptom_counts.get(s, 0) + 1

        if log_date >= six_months_ago:
            mood = log.get("mood")
            if mood:
                recent_mood_counts[mood] = recent_mood_counts.get(mood, 0) + 1
            if log.get("energy_level") is not None:
                recent_energies.append(int(log["energy_level"]))

    sorted_symptoms = sorted(symptom_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    symptom_chart = {
        "labels": [SYMPTOM_LABELS[k] for k, _ in sorted_symptoms[:8]],
        "counts": [v for _, v in sorted_symptoms[:8]],
    }

    recurring_by_phase = []
    for p_name in ("Menstrual", "Follicular", "Ovulation Window", "Luteal"):
        counts = phase_symptoms.get(p_name, {})
        if counts:
            top = sorted(counts.items(), key=lambda kv: -kv[1])[:3]
            recurring_by_phase.append({
                "phase": p_name,
                "symptoms": [{"label": SYMPTOM_LABELS[k], "count": v} for k, v in top],
            })

    peri_focus_stats = [
        {"code": code, "label": SYMPTOM_LABELS[code], "count": symptom_counts.get(code, 0)}
        for code in PERIMENOPAUSE_FOCUS_SYMPTOMS
    ]

    # Cycle trend chart payload (up to last 12 valid gaps)
    chart_gaps = [g for g in gaps if g["in_range"]][-12:]
    trend_chart = {
        "labels": [g["end_date"].strftime("%b %d") for g in chart_gaps],
        "lengths": [g["length"] for g in chart_gaps],
        "outliers": [g["is_outlier"] for g in chart_gaps],
        "show_normal_band": mode == "standard",
    }

    # 6-month Doctor Visit Summary
    recent_cycles = [c for c in cycles_asc if c["start_date"] >= six_months_ago]
    recent_gaps = [g["length"] for g in gaps if g["in_range"] and g["end_date"] >= six_months_ago]
    top_recent_symptoms = [
        {"label": SYMPTOM_LABELS[k], "count": v}
        for k, v in sorted(recent_symptom_counts.items(), key=lambda kv: -kv[1])[:5]
    ]
    top_mood = max(recent_mood_counts.items(), key=lambda kv: kv[1])[0] if recent_mood_counts else None

    doctor_summary = {
        "period_count": len(recent_cycles),
        "avg_period_length": round(statistics.fmean([c["period_length"] for c in recent_cycles]), 1) if recent_cycles else None,
        "min_cycle": min(recent_gaps) if recent_gaps else None,
        "max_cycle": max(recent_gaps) if recent_gaps else None,
        "avg_cycle": round(statistics.fmean(recent_gaps), 1) if recent_gaps else None,
        "std_cycle": round(statistics.stdev(recent_gaps), 1) if len(recent_gaps) >= 2 else None,
        "skipped_or_long_count": sum(1 for g in recent_gaps if g > 40),
        "top_symptoms": top_recent_symptoms,
        "top_mood": top_mood.title() if top_mood else None,
        "avg_energy": round(statistics.fmean(recent_energies), 1) if recent_energies else None,
        "heavy_flow_count": sum(1 for c in recent_cycles if c.get("flow") == "heavy"),
        "date_from": six_months_ago,
        "date_to": today,
    }

    return {
        "mode": mode,
        "today": today,
        "last_start": last_start,
        "days_since_last": days_since_last,
        "cycle_day": cycle_day,
        "avg_period_length": avg_period_len,
        "phase_name": phase_name,
        "phase_tip": phase_tip,
        "fertile_status": fertile_status,
        "ring_progress": round(ring_progress, 3),
        "ring_dasharray": 565.48,  # 2 * pi * 90
        "ring_dashoffset": round(565.48 * (1.0 - ring_progress), 2),
        "ovulation_window": ovulation_window,
        "forecast": forecast,
        "gaps": list(reversed(gaps)),
        "trend_chart": trend_chart,
        "symptom_chart": symptom_chart,
        "recurring_by_phase": recurring_by_phase,
        "peri_focus_stats": peri_focus_stats,
        "doctor_summary": doctor_summary,
    }
