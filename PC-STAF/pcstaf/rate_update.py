"""Post-gap update of the three-day increment (Eq. 24 and Eqs. S13-S14)."""

import numpy as np


def final_increments(projected, history, local, edge, short_share, short_count=4):
    """Preserve the day-one increment. All rates are in mm/day, gaps in days.

    local is the same-batch weight and edge is the neighbouring-point weight.
    short_share is the contribution weight of the target point's short-term
    rate before applying daily report coverage.
    """
    first, third = projected
    gap = history["gap"]
    rates = history["short"]
    if (gap <= 1 or history["reports"] <= 0 or history["net"] <= 0
            or first <= 0 or third < first or len(rates) != short_count):
        return projected
    previous = history["rate"][-2]
    recent = float(np.mean(rates))
    if previous <= 0 or recent <= 0:
        return projected
    coverage = history["reports"] / (gap - 1)
    spatial = (1 - edge) * local
    if spatial + short_share * coverage <= 1e-10:
        return projected

    # Eq. S13. A lower interval rate or older observations reduce persistence.
    current = history["net"] / gap
    reliability = (3.0 / (3.0 + history["lag"])) * min(1.0, current / previous)
    reference = current + 0.5 * reliability * (recent - current)

    # Eq. S14. Only a short, fully reported gap with local support permits growth.
    daily = (1 - coverage) * (third - first) / 2.0 + coverage * reference
    if not (spatial > 1e-10 and gap <= 3 and coverage == 1):
        daily = min(first, daily)
    return np.array([first, first + 2.0 * max(0.0, daily)], dtype=float)


def finish_forecast(projected, history, state, long_weight):
    short_share = state["share"] * (1 - long_weight) * state["point"]
    return final_increments(projected, history, state["local"], state["edge"], short_share)
