"""Report independent annotation capacity. Never select objects or inspect predictions."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

TREATMENTS = ("watered", "drought_stressed")


def capacity(plants, counts):
    """Minimum extra usable objects for the simultaneous coverage constraints."""
    if len(plants) != 32 or set(plants.values()) != set(TREATMENTS):
        raise ValueError("Expected 32 plants and both treatments")
    if set(counts) - plants.keys() or any(n < 0 for n in counts.values()):
        raise ValueError("Invalid plant counts")
    deficits = {p: 3 - counts.get(p, 0) for p in plants if counts.get(p, 0) < 3}
    totals = Counter()
    for p, treatment in plants.items():
        totals[treatment] += counts.get(p, 0) + deficits.get(p, 0)
    treatment_shortfall = {t: max(0, 60 - totals[t]) for t in TREATMENTS}
    extra = max(128 - sum(counts.values()), sum(deficits.values()) +
                sum(treatment_shortfall.values()))
    return dict(available=sum(counts.values()), plant_shortfalls=deficits,
                treatment_shortfall_after_plant_minima=treatment_shortfall,
                minimum_additional_usable_objects=extra, feasible_if_all_usable=extra == 0)


# Pin the exclusion identities for callers supplying parsed records too.
REVIEW_IDS_SHA256 = "1475a95f12488511e669f2ea11b1ea7f078806f70c65dc8f510999f1700147fa"


def review_digest(ids):
    return hashlib.sha256("".join(f"{key}\n" for key in sorted(ids)).encode()).hexdigest()


def plan(manifest, all_boxes, queue, reviews):
    plants = {m["plant_unit_id"]: m["water_status"] for m in manifest}
    if len(plants) != len(manifest):
        raise ValueError("Duplicate plant in manifest")
    index = {x["object_id"]: x for x in all_boxes}
    sample = {x["object_id"] for x in queue}
    if len(index) != len(all_boxes) or len(sample) != len(queue) or not sample <= index.keys():
        raise ValueError("Duplicate or unknown box in sampling frame")
    seen = {}
    for row in reviews:
        key = row["object_id"]
        if key in seen or key not in index or row["status"] not in ("complete", "skipped"):
            raise ValueError(f"Invalid review {key}")
        if any(row[f] != index[key][f] for f in ("image", "plant_unit_id", "water_status", "box")):
            raise ValueError(f"Box identity changed for {key}")
        seen[key] = row["status"]
    if review_digest(seen) != REVIEW_IDS_SHA256:
        raise ValueError("Incomplete or changed development review IDs")

    def summarize(keys):
        remaining = keys - seen.keys()
        counts = Counter(index[k]["plant_unit_id"] for k in remaining)
        return {**capacity(plants, counts),
                "by_treatment": dict(Counter(plants[index[k]["plant_unit_id"]] for k in remaining)),
                "by_plant": {p: counts[p] for p in sorted(plants)}}

    reviewed = sample & seen.keys()
    usable = sum(seen[k] == "complete" for k in reviewed)
    random_pool = summarize(sample)
    rate = usable / len(reviewed) if reviewed else None
    return {
        "excluded": dict(Counter(seen.values())),
        "original_random_frame": random_pool,
        "all_boxes_in_existing_images": summarize(index.keys()),
        "fresh_usable_target": 128,
        "historical_random_completion_fraction": rate,
        "expected_usable_in_remaining_queue": random_pool["available"] * rate if rate else 0 if reviewed else None,
        "reviews_for_128_in_expectation": math.ceil(128 / rate) if rate else None,
        "limitations": "Object-level separation only. Same plants and images. "
                       "Historical completion is a workload scenario, not a guarantee. "
                       "Review totals ignore plant and treatment shortfalls.",
    }


# SHA-256 of the ordered sha256sum inventory for the frozen 8b2bcf5 cohort.
# Update only after independent review of the entire sampling frame and exclusions.
FRAME_SHA256 = "91805c967a37e73f3ecdef92d28d93f022e85fc1ac7391e19b4af929ab58bfe9"


def verify_frame(root):
    reviews = sorted((root / "complex_mask_annotations").glob("*.json"))
    boxes = sorted((root / "box_annotations").glob("*.json"))
    digest = hashlib.sha256()
    for path in [*reviews, *boxes, root / "combined_study_manifest.csv"]:
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update(f"{checksum}  {path.relative_to(root).as_posix()}\n".encode())
    if len(reviews) != 131 or digest.hexdigest() != FRAME_SHA256:
        raise ValueError("Incomplete or changed development history or sampling frame")
    return reviews


def main():
    from complex_mask_annotator import balanced_queue
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    review_paths = verify_frame(root)
    with (root / "combined_study_manifest.csv").open(encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))
    boxes = root / "box_annotations"
    full = balanced_queue(manifest, boxes, 10**9, 20260729)
    queue = balanced_queue(manifest, boxes, 8, 20260729)
    reviews = [json.loads(p.read_text()) for p in review_paths]
    print(json.dumps(plan(manifest, full, queue, reviews), indent=2))


if __name__ == "__main__":
    main()
