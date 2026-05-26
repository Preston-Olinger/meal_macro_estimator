# meal-macro-estimator

A CLI tool that estimates macronutrients from meal photos. Point it at three JPEG photos of your meal (top-down, 45° front, side profile) plus a photo of your calibration card, and it returns a JSON file with identified food items, estimated weights, and full macronutrient breakdowns (kcal, protein, carbs, fat).

---

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env and fill in your API keys
```

### Getting API keys

**OpenAI API key:**
- Get one at https://platform.openai.com/api-keys
- The tool uses `gpt-4o` via the standard chat completions endpoint

**USDA FoodData Central API key (free):**
- Register at https://fdc.nal.usda.gov/api-guide.html
- Click "Get an API Key" — instant, no credit card required

---

## Usage

```bash
python cli.py \
  --top photos/top.jpg \
  --front photos/front.jpg \
  --side photos/side.jpg \
  --card photos/card.jpg \
  --output output/result.json
```

The tool will print progress through each of the 6 pipeline stages and write the result to the specified output path.

---

## Calibration Card

The calibration card must have these specific features (used for scale and perspective correction):

- **4 crosshair/bullseye targets** at the four corners (inset ~10mm from edges), with 50mm horizontal spacing and 20mm vertical spacing between them
- **8cm reference bar** across the upper portion
- **Checkerboard strip** along the top edge
- **Color calibration patches** along the bottom row: red, yellow, green, blue (left to right)
- **Neutral gray patch** in the upper-left quadrant
- Approximately credit-card sized (85.6mm × 54mm), rigid plastic

Place the card flat in the frame alongside the meal — all three photos should include it.

---

## Output JSON

```json
{
  "meta": {
    "timestamp": "2024-01-01T12:00:00+00:00",
    "calibration_confidence": "high",
    "px_per_cm": 47.23
  },
  "items": [
    {
      "name": "grilled chicken breast",
      "usda_match": "Chicken, broilers or fryers, breast, meat only, cooked, roasted",
      "weight_g": 165.0,
      "kcal": 272.25,
      "protein_g": 51.05,
      "carbs_g": 0.0,
      "fat_g": 5.94,
      "usda_fdc_id": 331960,
      "confidence": "high",
      "notes": null
    }
  ],
  "totals": {
    "total_kcal": 272.25,
    "total_protein_g": 51.05,
    "total_carbs_g": 0.0,
    "total_fat_g": 5.94
  },
  "warnings": [],
  "overall_quality": "good"
}
```

| Field | Description |
|---|---|
| `meta.calibration_confidence` | `high` (crosshairs detected), `medium` (8cm bar), or `low` (fallback) |
| `items[].confidence` | GPT-4o's confidence in identifying and weighing this item |
| `overall_quality` | `good` (no warnings), `check_warnings` (1–3 warnings), `low_confidence` (>3 warnings or low confidence) |
| `warnings` | List of QC and data quality messages |

---

## Accuracy Limitations

- **Weight estimates depend on photo quality.** All three angles should be in sharp focus, well-lit, and include the calibration card fully in frame.
- **Homogeneous foods estimate better than layered/mixed dishes.** A bowl of stew or a sandwich is harder to estimate than a plate with distinct items.
- **USDA macros are averages.** Actual macros vary based on preparation method, fat content of specific cuts, ripeness, etc.
- **Calibration card placement matters.** The card must lie flat in the same plane as the food — propping it up at an angle will skew the scale reference.
- **Low calibration confidence** (`medium` or `low`) means perspective correction was minimal or skipped; weight estimates may be less accurate.
- This tool is designed for estimation, not clinical precision. Treat results as informed approximations.
