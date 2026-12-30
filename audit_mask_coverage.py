"""Audit blinded review coverage using the original deterministic sampling frame."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from complex_mask_annotator import balanced_queue


def audit(root):
    with (root / "combined_study_manifest.csv").open(encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))
    queue = balanced_queue(manifest, root / "box_annotations", 8, 20260729)
    annotations = {}
    for path in (root / "complex_mask_annotations").glob("*.json"):
        row = json.loads(path.read_text())
        key = row["object_id"]
        if key in annotations or row["status"] not in ("complete", "skipped"):
            raise ValueError(f"Duplicate or invalid record: {key}")
        if row["status"] == "complete" and len(row.get("polygon", [])) < 3:
            raise ValueError(f"Missing polygon: {key}")
        annotations[key] = row
    pilot = root / "validation_artifacts/complex_mask_proposals_v1/json"
    counts = Counter()
    by_plant = {m["plant_unit_id"]: Counter() for m in manifest}
    strata = Counter()
    for item in queue:
        key = item["object_id"]
        proposal = json.loads((pilot / (key.replace(":", "_") + ".json")).read_text())
        row = annotations.get(key)
        for record in [proposal] + ([row] if row else []):
            for field in ("object_id", "image", "plant_unit_id", "water_status", "box"):
                if record[field] != item[field]:
                    raise ValueError(f"Mismatch: {key} {field}")
        status = row["status"] if row else "unreviewed"
        if status == "complete" and row.get("annotation_blinded_to_proposal") is not True:
            status = "unblinded"
        counts[status] += 1
        by_plant[item["plant_unit_id"]][status] += 1
        if status == "complete":
            strata[item["water_status"]] += 1
    return {
        "reviews": dict(Counter((r.get("selection_method") or "unspecified") + "/" +
                                r["status"] for r in annotations.values())),
        "queue_size": len(queue), "in_queue": dict(counts),
        "completed_in_queue_by_treatment": dict(strata),
        "plants_with_completed_masks": sum(c["complete"] > 0 for c in by_plant.values()),
        "plants_below_three": sum(c["complete"] < 3 for c in by_plant.values()),
        "plants_unable_to_reach_three_without_replacement": [
            p for p,c in by_plant.items() if c["complete"] + c["unreviewed"] < 3],
        "by_plant": by_plant,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2))
