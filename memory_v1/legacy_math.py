"""Verified audit math excerpts; no app imports or I/O. See legacy_provenance.json."""

def _memory_rerank_debug_values(strength, importance, base_score):
    """Expose bounded memory rerank math without changing retrieval order."""
    def clamp(value, lower, upper):
        return max(lower, min(upper, value))

    try:
        strength_value = float(strength if strength is not None else 1.0)
    except (TypeError, ValueError):
        strength_value = 1.0
    try:
        importance_value = float(importance if importance is not None else 0.5)
    except (TypeError, ValueError):
        importance_value = 0.5
    try:
        base_value = float(base_score)
    except (TypeError, ValueError):
        base_value = 0.0

    strength_norm = clamp(strength_value, 0.0, 1.0)
    importance_norm = clamp(importance_value, 0.0, 1.0)
    memory_weight = clamp(
        0.85 + 0.15 * strength_norm + 0.06 * (importance_norm - 0.5),
        0.85,
        1.06,
    )
    return {
        "strength": strength_value,
        "importance": importance_value,
        "memory_weight": memory_weight,
        "base_score": base_value,
        "rerank_score": base_value * memory_weight,
    }


def _decay_schedule_target(age_days, half_life_days, archive_after_days):
    """Return the absolute, age-based strength target and its reason."""
    if age_days < 7:
        return 1.0, "under_7_days_keep_strength"
    if age_days < 14:
        return 0.85, "7_to_14_days_light_decay"
    if age_days < archive_after_days:
        decay_steps = max(1.0, (age_days - 14.0) / max(1.0, half_life_days))
        return 0.5 ** decay_steps, "14_to_archive_days_clear_decay"
    return 0.25, "over_archive_after_days_lower_strength_no_archive"


