import argparse
import os
import sys

from dotenv import load_dotenv

load_dotenv()


def main():
    parser = argparse.ArgumentParser(
        description="Estimate meal macronutrients from multi-angle photos and a calibration card."
    )
    parser.add_argument("--top",    required=True, help="Path to top-down JPEG photo")
    parser.add_argument("--front",  required=True, help="Path to 45° front JPEG photo")
    parser.add_argument("--side",   required=True, help="Path to side profile JPEG photo")
    parser.add_argument("--card",   required=True, help="Path to calibration card JPEG photo")
    parser.add_argument("--output", default="output/result.json", help="Output JSON file path")
    args = parser.parse_args()

    for label, path in [("--top", args.top), ("--front", args.front),
                        ("--side", args.side), ("--card", args.card)]:
        if not os.path.isfile(path):
            print(f"Error: {label} file not found: {path}", file=sys.stderr)
            sys.exit(1)

    if not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY is not set. Add it to your .env file.", file=sys.stderr)
        sys.exit(1)

    if not os.environ.get("USDA_API_KEY"):
        print("Error: USDA_API_KEY is not set. Add it to your .env file.", file=sys.stderr)
        sys.exit(1)

    try:
        from pipeline import run
        run(args.top, args.front, args.side, args.card, args.output)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
