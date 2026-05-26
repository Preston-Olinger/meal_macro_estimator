def validate(items: list[dict], totals: dict, warnings: list[str]) -> dict:
    """
    Run bounds checks on per-item and meal-level values.
    Appends warnings in-place. Never raises, never removes items.
    Returns full validated result dict.
    """
    warnings = list(warnings)  # copy to avoid mutating caller's list

    for item in items:
        name = item.get("name", "unknown")
        weight = item.get("weight_g")
        kcal = item.get("kcal")
        confidence = item.get("confidence", "")

        if weight is not None:
            if weight < 10:
                warnings.append(
                    f"{name}: weight estimate very low ({weight}g) — may be inaccurate"
                )
            elif weight > 1000:
                warnings.append(
                    f"{name}: weight estimate very high ({weight}g) — verify"
                )

        if kcal is not None and kcal > 1200:
            warnings.append(
                f"{name}: calorie estimate exceeds 1200kcal for a single item"
            )

        if confidence == "low":
            warnings.append(f"{name}: low confidence classification")

    total_kcal = totals.get("total_kcal", 0.0) or 0.0
    total_protein = totals.get("total_protein_g", 0.0) or 0.0

    if total_kcal < 50:
        warnings.append("Total meal calories very low (<50kcal) — possible detection failure")
    elif total_kcal > 3000:
        warnings.append("Total meal calories very high (>3000kcal) — verify portion estimates")

    if total_protein > 200:
        warnings.append("Total protein >200g — unusually high")

    # Check for any items with no USDA match
    has_null_match = any(item.get("usda_match") is None for item in items)

    n_warnings = len(warnings)
    has_low_overall = any(
        item.get("confidence") == "low" for item in items
    )

    if n_warnings == 0 and not has_null_match:
        overall_quality = "good"
    elif n_warnings > 3 or has_low_overall or has_null_match:
        overall_quality = "low_confidence"
    else:
        overall_quality = "check_warnings"

    return {
        "items": items,
        "totals": totals,
        "warnings": warnings,
        "overall_quality": overall_quality,
    }
