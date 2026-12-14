"""Write web/data/reference.json from references.json, coach_config.json, and HINTS."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from asl_coach_experiment import FINGERS, HINTS

POLICY_KEYS = (
    "z_thresh",
    "persist_k",
    "sigma",
    "buffer",
    "min_frames",
    "conf_min",
    "min_hand_frac",
    "border_margin",
)


def main():
    with open(os.path.join(ROOT, "references.json"), encoding="utf-8") as handle:
        letters = json.load(handle)
    with open(os.path.join(ROOT, "coach_config.json"), encoding="utf-8") as handle:
        config = json.load(handle)
    payload = {
        "fingers": list(FINGERS),
        "order": sorted(letters),
        "letters": letters,
        "policy": {key: config[key] for key in POLICY_KEYS},
        "hints": {f"{finger}|{direction}": text for (finger, direction), text in HINTS.items()},
        "hold_ms": 1000,
    }
    dest = os.path.join(ROOT, "web", "data", "reference.json")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(f"Wrote {dest} ({len(letters)} letters)")


if __name__ == "__main__":
    main()
