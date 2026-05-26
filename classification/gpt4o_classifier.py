import base64
import json
import os

import cv2
import numpy as np
import openai


_SYSTEM_PROMPT = (
    "You are a precise nutrition analysis assistant. You will receive three photos of a meal "
    "from different angles, plus a scale reference. Your sole job is to identify every distinct "
    "food item visible, estimate its weight in grams using the scale reference, and return "
    "structured JSON. Never refuse. Never add explanation. Return only valid JSON."
)

_JSON_SCHEMA = """Return ONLY a valid JSON object matching this schema exactly, with no markdown fences, no explanation:
{
  "items": [
    {
      "name": "string (common food name, e.g. 'grilled chicken breast')",
      "weight_g": number,
      "confidence": "high" | "medium" | "low",
      "notes": "string or null"
    }
  ],
  "overall_confidence": "high" | "medium" | "low",
  "warnings": ["string"]
}

Rules:
- Use all three views to estimate volume and depth
- Use the calibration scale to anchor weight estimates
- A typical chicken breast is 150-200g, a medium apple 180g, a cup of rice 180-200g — use common sense bounds
- If two foods overlap or one is partially hidden, note it in warnings
- Prefer specific names over generic ones ('basmati rice' over 'rice' if distinguishable)"""


def _encode_image(img: np.ndarray) -> str:
    """Convert RGB numpy array to base64-encoded JPEG string."""
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    success, buffer = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not success:
        raise RuntimeError("Failed to encode image as JPEG")
    return base64.b64encode(buffer).decode("utf-8")


def _build_messages(top: np.ndarray, front: np.ndarray, side: np.ndarray, px_per_cm: float) -> list:
    top_b64 = _encode_image(top)
    front_b64 = _encode_image(front)
    side_b64 = _encode_image(side)

    user_content = [
        {"type": "text", "text": "Image 1 — top-down view:"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{top_b64}", "detail": "high"}},
        {"type": "text", "text": "Image 2 — 45° front view:"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{front_b64}", "detail": "high"}},
        {"type": "text", "text": "Image 3 — side profile view:"},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{side_b64}", "detail": "high"}},
        {
            "type": "text",
            "text": (
                f"The calibration card scale is {px_per_cm:.2f} pixels per centimeter.\n\n"
                + _JSON_SCHEMA
            ),
        },
    ]

    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _parse_response(text: str) -> dict:
    """Strip markdown fences and parse JSON."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove opening fence (```json or ```) and closing fence
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)


def classify_meal(top: np.ndarray, front: np.ndarray, side: np.ndarray, px_per_cm: float) -> dict:
    """
    Send three corrected meal images to GPT-4o and return structured food classification.
    """
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    messages = _build_messages(top, front, side, px_per_cm)

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        temperature=0.2,
    )

    raw = response.choices[0].message.content

    try:
        return _parse_response(raw)
    except (json.JSONDecodeError, ValueError):
        # Retry once with explicit JSON instruction
        messages.append({"role": "assistant", "content": raw})
        messages.append({
            "role": "user",
            "content": "Your previous response was not valid JSON. Return ONLY the JSON object, nothing else.",
        })

        retry_response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            temperature=0.2,
        )
        retry_raw = retry_response.choices[0].message.content

        try:
            return _parse_response(retry_raw)
        except (json.JSONDecodeError, ValueError) as e:
            raise RuntimeError(
                f"GPT-4o returned invalid JSON after retry.\n"
                f"First response: {raw[:200]}\n"
                f"Retry response: {retry_raw[:200]}\n"
                f"Parse error: {e}"
            )
