import json
import os
from datetime import datetime, timezone

from calibration.card_detector import detect_card
from classification.gpt4o_classifier import classify_meal
from correction.color import normalize_color
from correction.geometry import correct_geometry
from nutrition.usda_client import lookup_macros, sum_macros
from qc.validator import validate


def run(top_path: str, front_path: str, side_path: str, card_path: str, output_path: str) -> dict:
    all_warnings = []

    print("[1/6] Calibrating card...")
    cal = detect_card(card_path)
    print(f"      → px/cm: {cal['px_per_cm']:.2f}, confidence: {cal['confidence']}")

    print("[2/6] Correcting geometry...")
    top_geo = correct_geometry(top_path, cal["homography_matrix"])
    front_geo = correct_geometry(front_path, cal["homography_matrix"])
    side_geo = correct_geometry(side_path, cal["homography_matrix"])

    print("[3/6] Normalizing color...")
    top_img, w1 = normalize_color(top_geo, card_path)
    front_img, w2 = normalize_color(front_geo, card_path)
    side_img, w3 = normalize_color(side_geo, card_path)
    all_warnings.extend(w1 + w2 + w3)

    print("[4/6] Classifying food (GPT-4o)...")
    classification = classify_meal(top_img, front_img, side_img, cal["px_per_cm"])
    all_warnings.extend(classification.get("warnings", []))

    classified_items = classification.get("items", [])
    overall_confidence = classification.get("overall_confidence", "low")

    print(f"      → {len(classified_items)} item(s) identified")

    print("[5/6] Looking up macros (USDA)...")
    macro_items = []
    for item in classified_items:
        macro, item_warnings = lookup_macros(item["name"], item["weight_g"])
        macro["confidence"] = item.get("confidence", "low")
        macro["notes"] = item.get("notes")
        all_warnings.extend(item_warnings)
        macro_items.append(macro)

    totals = sum_macros(macro_items)

    print("[6/6] Running QC checks...")
    qc_result = validate(macro_items, totals, all_warnings)

    output = {
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "calibration_confidence": cal["confidence"],
            "px_per_cm": round(cal["px_per_cm"], 4),
        },
        "items": qc_result["items"],
        "totals": qc_result["totals"],
        "warnings": qc_result["warnings"],
        "overall_quality": qc_result["overall_quality"],
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nDone. Results written to: {output_path}")
    print(f"Overall quality: {output['overall_quality']}")
    if output["warnings"]:
        print(f"Warnings ({len(output['warnings'])}):")
        for w in output["warnings"]:
            print(f"  • {w}")

    return output
