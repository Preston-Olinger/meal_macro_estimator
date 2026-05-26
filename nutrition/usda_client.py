import os

import requests


_USDA_SEARCH_URL = "https://api.nal.usda.gov/fdc/v1/foods/search"

_NUTRIENT_MAP = {
    "kcal":      ["Energy"],
    "protein_g": ["Protein"],
    "carbs_g":   ["Carbohydrate, by difference"],
    "fat_g":     ["Total lipid (fat)"],
}


def _extract_nutrient(food: dict, names: list[str]) -> float | None:
    """Pull the first matching nutrient value (per 100g) from a USDA food entry."""
    for nutrient in food.get("foodNutrients", []):
        nutrient_name = nutrient.get("nutrientName", "")
        for name in names:
            if name.lower() in nutrient_name.lower():
                value = nutrient.get("value")
                if value is not None:
                    return float(value)
    return None


def lookup_macros(food_name: str, weight_g: float) -> tuple[dict, list[str]]:
    """
    Query USDA FoodData Central for a food name and scale macros by weight_g.
    Returns (macro_dict, warnings).
    """
    warnings = []
    api_key = os.environ.get("USDA_API_KEY", "")

    params = {
        "query": food_name,
        "dataType": "Foundation,SR Legacy",
        "pageSize": 1,
        "api_key": api_key,
    }

    try:
        resp = requests.get(_USDA_SEARCH_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as e:
        warnings.append(f"USDA lookup failed for '{food_name}': {e}")
        return _null_result(food_name, weight_g), warnings

    foods = data.get("foods", [])
    if not foods:
        warnings.append(f"No USDA match found for '{food_name}' — macros set to null")
        return _null_result(food_name, weight_g), warnings

    food = foods[0]
    usda_name = food.get("description", food_name)
    fdc_id = food.get("fdcId")

    scale = weight_g / 100.0
    result = {
        "name": food_name,
        "usda_match": usda_name,
        "weight_g": weight_g,
        "kcal": None,
        "protein_g": None,
        "carbs_g": None,
        "fat_g": None,
        "usda_fdc_id": fdc_id,
    }

    for field, names in _NUTRIENT_MAP.items():
        per_100g = _extract_nutrient(food, names)
        if per_100g is not None:
            result[field] = round(per_100g * scale, 2)

    return result, warnings


def sum_macros(items: list[dict]) -> dict:
    """Sum macros across all items, skipping nulls."""
    totals = {
        "total_kcal": 0.0,
        "total_protein_g": 0.0,
        "total_carbs_g": 0.0,
        "total_fat_g": 0.0,
    }
    field_map = {
        "total_kcal": "kcal",
        "total_protein_g": "protein_g",
        "total_carbs_g": "carbs_g",
        "total_fat_g": "fat_g",
    }
    for item in items:
        for total_key, item_key in field_map.items():
            val = item.get(item_key)
            if val is not None:
                totals[total_key] += val

    for k in totals:
        totals[k] = round(totals[k], 2)

    return totals


def _null_result(food_name: str, weight_g: float) -> dict:
    return {
        "name": food_name,
        "usda_match": None,
        "weight_g": weight_g,
        "kcal": None,
        "protein_g": None,
        "carbs_g": None,
        "fat_g": None,
        "usda_fdc_id": None,
    }
