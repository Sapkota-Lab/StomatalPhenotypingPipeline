#!/usr/bin/env python3
"""Refined SAM2 prompt-scale sweep, multimask verification, and plant-grouped CV."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from complex_mask_annotator import balanced_queue
from validate_complex_masks import compare_polygons, shape_metrics
from propose_complex_masks import (
    crop_bounds,
    scale_box,
    prompted_polygon,
)


SCALES_FINE = [round(0.70 + 0.01 * i, 2) for i in range(11)]
EXTRA_SCALES = [0.85, 0.90, 1.00]
ALL_SCALES = SCALES_FINE + EXTRA_SCALES


def oriented_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        return np.asarray(ImageOps.exif_transpose(source).convert("RGB"))


def find_image(root: Path, filename: str) -> Path:
    matches = [
        p for p in root.rglob(filename)
        if p.is_file() and p.name.lower() == filename.lower()
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected 1 image named {filename}, found {len(matches)}")
    return matches[0]


def geometry_mask(mask_u8, expert_box, geometry_mode):
    polygon = prompted_polygon(mask_u8, expert_box, True, geometry_mode)
    return rasterize(mask_u8.shape, polygon)


def rasterize(shape, polygon):
    out = np.zeros(shape, dtype=np.uint8)
    if polygon is not None:
        cv2.fillPoly(out, [polygon.astype(np.int32)], 1)
    return out


def score_prediction(raw, box, mode, manual, manual_mask, left, top):
    """Use the release validator on full-image polygons; retain old pixel counts."""
    polygon = prompted_polygon(raw, box, True, mode)
    mask = rasterize(raw.shape, polygon)
    raster = eval_mask(mask, manual_mask)
    area = shape_metrics(manual)["area_px2"]
    if area <= 0:
        raise ValueError("Manual area must be positive")
    # Empty predictions must count as complete misses, never disappear.
    points = [] if polygon is None else (polygon + [left, top]).tolist()
    scores = compare_polygons(manual, points) if points else {}
    row = dict(raster)
    for key in ("manual_area", "pred_area", "rel_area_err", "abs_pct_err"):
        row["raster_" + key] = raster[key]
    row.update(manual_area=area, pred_area=scores.get("proposed_area_px2", 0.0),
               rel_area_err=scores.get("relative_area_error", -1.0),
               abs_pct_err=scores.get("absolute_percentage_area_error", 100.0),
               iou=scores.get("mask_iou", 0.0), dice=scores.get("mask_dice", 0.0),
               missing_prediction=not points)
    return row


def eval_mask(pred: np.ndarray, manual: np.ndarray) -> dict[str, float]:
    ma = int((manual > 0).sum())
    pa = int((pred > 0).sum())
    inter = int(np.logical_and(pred > 0, manual > 0).sum())
    union = int(np.logical_or(pred > 0, manual > 0).sum())
    rel = (pa - ma) / ma if ma > 0 else 0.0
    return {
        "iou": inter / union if union else 0.0,
        "dice": 2.0 * inter / (ma + pa) if (ma + pa) else 0.0,
        "precision": inter / pa if pa else 0.0,
        "recall": inter / ma if ma else 0.0,
        "rel_area_err": rel,
        "abs_pct_err": abs(rel) * 100.0,
        "manual_area": float(ma),
        "pred_area": float(pa),
    }


def summarize_metrics(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {}
    arr = lambda k: np.asarray([float(r[k]) for r in rows], dtype=float)
    wat = [r for r in rows if r["water_status"] == "watered"]
    drg = [r for r in rows if r["water_status"] == "drought_stressed"]
    w_bias = float(np.mean([float(r["rel_area_err"]) for r in wat]) * 100.0) if wat else 0.0
    d_bias = float(np.mean([float(r["rel_area_err"]) for r in drg]) * 100.0) if drg else 0.0
    return {
        "n": len(rows),
        "med_iou": float(np.median(arr("iou"))),
        "med_dice": float(np.median(arr("dice"))),
        "med_prec": float(np.median(arr("precision"))),
        "med_rec": float(np.median(arr("recall"))),
        "mean_bias_pct": float(arr("rel_area_err").mean() * 100.0),
        "watered_bias_pct": w_bias,
        "drought_bias_pct": d_bias,
        "treatment_bias_gap_pp": abs(w_bias - d_bias),
        "med_abs_err_pct": float(np.median(arr("abs_pct_err"))),
        "p90_abs_err_pct": float(np.quantile(arr("abs_pct_err"), 0.90)),
        "frac_oversized": float((arr("rel_area_err") > 0).mean()),
    }


def objective_score(summary: dict[str, float]) -> float:
    """Lower is better: balances P90AE, MedAE, |mean bias|, and treatment gap."""
    return (
        summary["p90_abs_err_pct"]
        + 1.0 * summary["med_abs_err_pct"]
        + 1.0 * abs(summary["mean_bias_pct"])
        + 0.5 * summary["treatment_bias_gap_pp"]
    )


def make_plant_folds(plant_ids: list[str], n_folds: int = 5) -> list[set[str]]:
    unique = sorted(set(plant_ids))
    folds: list[set[str]] = [set() for _ in range(min(n_folds, len(unique)))]
    for idx, pid in enumerate(unique):
        folds[idx % len(folds)].add(pid)
    return folds


def collapse_guardrail_pick(
    records_by_scale: dict[float, dict],
    base_scale: float,
    fill_threshold: float,
    fallback_scale: float = 0.85,
) -> dict:
    row = records_by_scale[base_scale]
    if row["fill_ratio"] < fill_threshold:
        return records_by_scale[fallback_scale]
    return row


def tightness_step_pick(
    records_by_scale: dict[float, dict],
    fill100_threshold: float,
    scale_low_fill: float,
    scale_high_fill: float,
) -> dict:
    fill100 = records_by_scale[1.0]["fill_ratio"]
    if fill100 < fill100_threshold:
        return records_by_scale[scale_low_fill]
    return records_by_scale[scale_high_fill]


def run_plant_grouped_cv(
    per_object: dict[str, dict[float, dict]],
    n_folds: int = 5,
    mode: str = "external_contour",
) -> dict:
    obj_meta = {oid: next(iter(smap.values())) for oid, smap in per_object.items()}
    folds = make_plant_folds([m["plant_unit_id"] for m in obj_meta.values()], n_folds)

    oof_fixed: list[dict] = []
    oof_guard: list[dict] = []
    oof_tight: list[dict] = []
    chosen_fixed: list[float] = []
    chosen_guard: list[tuple[float, float]] = []
    chosen_tight: list[tuple[float, float, float]] = []

    for test_plants in folds:
        train_ids = [oid for oid, m in obj_meta.items() if m["plant_unit_id"] not in test_plants]
        test_ids = [oid for oid, m in obj_meta.items() if m["plant_unit_id"] in test_plants]

        # 1) Best fixed scale in [0.70, 0.80]
        best_s = min(
            SCALES_FINE,
            key=lambda s: objective_score(summarize_metrics([per_object[oid][s] for oid in train_ids])),
        )
        chosen_fixed.append(best_s)
        oof_fixed.extend(per_object[oid][best_s] for oid in test_ids)

        # 2) Collapse guardrail (base_scale, fill_threshold -> 0.85 fallback)
        best_g = None
        best_g_score = math.inf
        for bs in (0.70, 0.72, 0.73, 0.74, 0.75, 0.76, 0.78):
            for tau in (0.16, 0.20, 0.24, 0.28):
                rows_tr = [collapse_guardrail_pick(per_object[oid], bs, tau, 0.85) for oid in train_ids]
                sc = objective_score(summarize_metrics(rows_tr))
                if sc < best_g_score:
                    best_g_score = sc
                    best_g = (bs, tau)
        assert best_g is not None
        chosen_guard.append(best_g)
        oof_guard.extend(
            collapse_guardrail_pick(per_object[oid], best_g[0], best_g[1], 0.85)
            for oid in test_ids
        )

        # 3) Two-step adaptive scale from fill_100 (strictly inference-time)
        best_t = None
        best_t_score = math.inf
        for th in (0.50, 0.55, 0.60, 0.65):
            for s_lo in (0.72, 0.74, 0.75, 0.78, 0.80):
                for s_hi in (0.70, 0.72, 0.74, 0.75, 0.78):
                    rows_tr = [tightness_step_pick(per_object[oid], th, s_lo, s_hi) for oid in train_ids]
                    sc = objective_score(summarize_metrics(rows_tr))
                    if sc < best_t_score:
                        best_t_score = sc
                        best_t = (th, s_lo, s_hi)
        assert best_t is not None
        chosen_tight.append(best_t)
        oof_tight.extend(
            tightness_step_pick(per_object[oid], best_t[0], best_t[1], best_t[2])
            for oid in test_ids
        )

    return {
        "geometry_mode": mode,
        "n_folds": len(folds),
        "fixed_cv": {
            "chosen_scales": chosen_fixed,
            "oof": summarize_metrics(oof_fixed),
        },
        "collapse_guardrail_cv": {
            "chosen_params": chosen_guard,
            "oof": summarize_metrics(oof_guard),
        },
        "tightness_two_step_cv": {
            "chosen_params": chosen_tight,
            "oof": summarize_metrics(oof_tight),
        },
    }


def predict_sam_with_postprocess(pred, im, box_xyxy: np.ndarray, orig_hw: tuple[int, int], multimask: bool):
    """Run SAM2 prompt decoder and unpad/resize masks identically to Ultralytics postprocess."""
    import torch
    from ultralytics.utils import ops

    bboxes = np.asarray([box_xyxy], dtype=np.float32)
    raw_masks, raw_scores = pred.prompt_inference(im, bboxes=bboxes, multimask_output=multimask)
    # raw_masks has shape (N, C, H, W) or (C, H, W)
    if raw_masks.ndim == 3:
        raw_masks = raw_masks.unsqueeze(0)
    h, w = orig_hw
    scaled = ops.scale_masks(raw_masks.float(), (h, w), padding=False)
    # scaled shape: (N, C, h, w)
    threshold = float(getattr(pred.model, "mask_threshold", 0.0))
    masks_np = (scaled[0].detach().cpu().numpy() > threshold).astype(np.uint8)
    scores_np = raw_scores.detach().cpu().numpy().reshape(-1).astype(float)
    return masks_np, scores_np, tuple(raw_masks.shape), float(raw_masks.min()), float(raw_masks.max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--manual-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    from ultralytics import SAM

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.repo_root / "combined_study_manifest.csv").open(encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))
    queue = balanced_queue(manifest, args.repo_root / "box_annotations", 8, 20260729)
    queue_ids = {item["object_id"] for item in queue}

    items_by_img = defaultdict(list)
    for mp in sorted(args.manual_dir.glob("*.json")):
        m = json.loads(mp.read_text())
        if m.get("status") != "complete":
            continue
        m["in_random_queue"] = m["object_id"] in queue_ids
        items_by_img[m["image"]].append(m)

    model = SAM(str(args.model))
    per_obj_by_mode: dict[str, dict[str, dict[float, dict]]] = {
        "external_contour": defaultdict(dict),
        "convex_hull": defaultdict(dict),
    }
    mm_rows: dict[str, list[dict]] = defaultdict(list)
    mm_debug_printed = False
    parity_ious: list[float] = []

    for img_name in sorted(items_by_img):
        img = oriented_rgb(find_image(args.repo_root / "Stomata_Images", img_name))
        h, w = img.shape[:2]
        for item in items_by_img[img_name]:
            oid = item["object_id"]
            box = item["box"]
            left, top, right, bottom = crop_bounds(box, w, h, 0.75)
            crop = img[top:bottom, left:right]
            ch, cw = crop.shape[:2]
            ebox = np.asarray(
                [box["x1"] - left, box["y1"] - top, box["x2"] - left, box["y2"] - top],
                dtype=float,
            )
            bw = float(ebox[2] - ebox[0])
            bh = float(ebox[3] - ebox[1])
            box_area = bw * bh
            box_ar = max(bw, bh) / max(1.0, min(bw, bh))

            mpoly = np.asarray(item["polygon"], dtype=np.float32) - np.asarray([left, top], dtype=np.float32)
            manual_mask = np.zeros((ch, cw), dtype=np.uint8)
            cv2.fillPoly(manual_mask, [np.round(mpoly).astype(np.int32)], 1)

            # Prime predictor & cache image encoder features once per crop
            r_ref = model.predict(crop, bboxes=[ebox.tolist()], device=args.device, verbose=False)[0]
            pred = model.predictor
            im = pred.preprocess([crop])
            pred.features = pred.get_im_features(im)

            # Parity check: prompt_inference(multimask=False) vs model.predict()
            ref_mask = (r_ref.masks.data[0].detach().cpu().numpy() > 0.5).astype(np.uint8)
            pi_masks, pi_scores, raw_shape, rmin, rmax = predict_sam_with_postprocess(
                pred, im, ebox, (ch, cw), multimask=False
            )
            inter = int(np.logical_and(ref_mask > 0, pi_masks[0] > 0).sum())
            union = int(np.logical_or(ref_mask > 0, pi_masks[0] > 0).sum())
            parity_ious.append(inter / union if union else 0.0)

            # Verify multimask_output=True with PROPER unpadded scaling
            for mm_label, mm_scale in (("box100", 1.00), ("box75", 0.75)):
                mb = scale_box(ebox, mm_scale)
                mms, mscores, mm_shape, mm_min, mm_max = predict_sam_with_postprocess(
                    pred, im, mb, (ch, cw), multimask=True
                )
                if not mm_debug_printed:
                    print(
                        f"[MM VERIFY] {mm_label} crop=({ch},{cw}) raw_shape={mm_shape} "
                        f"logit_range=[{mm_min:.2f},{mm_max:.2f}] scores={mscores.round(3).tolist()} "
                        f"areas={[int(m.sum()) for m in mms]}",
                        flush=True,
                    )
                if len(mms) != 3 or len(mscores) != 3:
                    raise ValueError("Expected exactly three SAM2 masks and scores")
                best_score_idx = int(np.argmax(mscores))
                best_oracle = None
                for k in range(mms.shape[0]):
                    ev = score_prediction(mms[k], ebox, "external_contour",
                                          item["polygon"], manual_mask, left, top)
                    ev.update(slot=k, scale=mm_scale, image=img_name,
                              in_random_queue=item["in_random_queue"])
                    ev.update(
                        object_id=oid,
                        plant_unit_id=item["plant_unit_id"],
                        water_status=item["water_status"],
                        sam_score=float(mscores[k]),
                    )
                    mm_rows[f"{mm_label}_mm_{k}"].append(ev)
                    if k == best_score_idx:
                        mm_rows[f"{mm_label}_mm_top_score"].append(ev)
                    if best_oracle is None or ev["dice"] > best_oracle["dice"]:
                        best_oracle = ev
                if best_oracle is not None:
                    mm_rows[f"{mm_label}_mm_oracle"].append(best_oracle)
            mm_debug_printed = True

            # Fine-grained prompt-scale sweep
            for sc in ALL_SCALES:
                sbox = scale_box(ebox, sc)
                smasks, sscores, _, _, _ = predict_sam_with_postprocess(
                    pred, im, sbox, (ch, cw), multimask=False
                )
                raw_m = smasks[0]
                for mode in ("external_contour", "convex_hull"):
                    ev = score_prediction(raw_m, ebox, mode, item["polygon"],
                                          manual_mask, left, top)
                    ev.update(
                        object_id=oid,
                        image=img_name,
                        plant_unit_id=item["plant_unit_id"],
                        variety=item["variety"],
                        water_status=item["water_status"],
                        in_random_queue=item["in_random_queue"],
                        scale=sc,
                        geometry_mode=mode,
                        box_area=box_area,
                        box_aspect_ratio=box_ar,
                        manual_box_ratio=ev["manual_area"] / max(1.0, box_area),
                        fill_ratio=ev["raster_pred_area"] / max(1.0, box_area),
                        sam_score=float(sscores[0]),
                    )
                    per_obj_by_mode[mode][oid][sc] = ev

            # Clear cached features before moving to next crop
            pred.features = None

        print(f"Done {img_name} ({len(items_by_img[img_name])} objs), elapsed={time.time()-t0:.1f}s", flush=True)

    print(f"\n=== API PARITY CHECK (prompt_inference vs model.predict) ===", flush=True)
    print(f"  n={len(parity_ious)} min_IoU={min(parity_ious):.6f} med_IoU={float(np.median(parity_ious)):.6f}", flush=True)
    if parity_ious and min(parity_ious) < 0.99:
        raise RuntimeError(f"API parity failed: min_IoU={min(parity_ious):.6f}")

    print(f"\n=== MULTIMASK VERIFICATION (proper ops.scale_masks) ===", flush=True)
    mm_summary = {}
    for k, rows in mm_rows.items():
        s = summarize_metrics(rows)
        mm_summary[k] = s
        print(
            f"  {k:22s} n={s['n']:2d} IoU={s['med_iou']:.3f} Dice={s['med_dice']:.3f} "
            f"Prec={s['med_prec']:.3f} Rec={s['med_rec']:.3f} Bias={s['mean_bias_pct']:+6.1f}% "
            f"MedAE={s['med_abs_err_pct']:5.1f}% P90AE={s['p90_abs_err_pct']:5.1f}%",
            flush=True,
        )

    sweep_summary: dict[str, dict[str, dict]] = {}
    cv_summary: dict[str, dict] = {}
    for mode in ("external_contour", "convex_hull"):
        print(f"\n=== SCALE SWEEP ({mode}, center_cc=True, all 97) ===", flush=True)
        print(
            f"{'scale':>6s} {'IoU':>6s} {'Dice':>6s} {'Prec':>6s} {'Rec':>6s} "
            f"{'Bias%':>7s} {'Wat%':>7s} {'Drg%':>7s} {'Gap':>5s} {'MedAE%':>7s} {'P90AE%':>7s}",
            flush=True,
        )
        sweep_summary[mode] = {}
        for sc in ALL_SCALES:
            rows = [per_obj_by_mode[mode][oid][sc] for oid in sorted(per_obj_by_mode[mode])]
            s = summarize_metrics(rows)
            sweep_summary[mode][f"{sc:.2f}"] = s
            print(
                f"{sc:6.2f} {s['med_iou']:6.3f} {s['med_dice']:6.3f} {s['med_prec']:6.3f} {s['med_rec']:6.3f} "
                f"{s['mean_bias_pct']:+7.1f} {s['watered_bias_pct']:+7.1f} {s['drought_bias_pct']:+7.1f} "
                f"{s['treatment_bias_gap_pp']:5.1f} {s['med_abs_err_pct']:7.1f} {s['p90_abs_err_pct']:7.1f}",
                flush=True,
            )

        cv_5 = run_plant_grouped_cv(per_obj_by_mode[mode], n_folds=5, mode=mode)
        cv_16 = run_plant_grouped_cv(per_obj_by_mode[mode], n_folds=16, mode=mode)
        cv_summary[mode] = {"5_fold_plant_grouped": cv_5, "16_fold_plant_grouped": cv_16}
        print(f"\n=== PLANT-GROUPED CV ({mode}, 5-fold) ===", flush=True)
        for name in ("fixed_cv", "collapse_guardrail_cv", "tightness_two_step_cv"):
            oof = cv_5[name]["oof"]
            print(
                f"  {name:24s} IoU={oof['med_iou']:.3f} Dice={oof['med_dice']:.3f} "
                f"Rec={oof['med_rec']:.3f} Bias={oof['mean_bias_pct']:+6.1f}% "
                f"Gap={oof['treatment_bias_gap_pp']:4.1f}pp MedAE={oof['med_abs_err_pct']:5.1f}% "
                f"P90AE={oof['p90_abs_err_pct']:5.1f}% params={cv_5[name].get('chosen_scales') or cv_5[name].get('chosen_params')}",
                flush=True,
            )

    # Worst-performing objects at scale=0.75 (external_contour)
    rows_75 = [per_obj_by_mode["external_contour"][oid][0.75] for oid in sorted(per_obj_by_mode["external_contour"])]
    worst_75 = sorted(rows_75, key=lambda r: r["abs_pct_err"], reverse=True)[:12]
    print("\n=== TOP 12 WORST OBJECTS AT scale=0.75 (external_contour) ===", flush=True)
    for r in worst_75:
        print(
            f"  {r['object_id']:18s} {r['water_status']:16s} q={str(r['in_random_queue']):5s} "
            f"IoU={r['iou']:.3f} err={r['rel_area_err']*100:+6.1f}% man/box={r['manual_box_ratio']:.2f} "
            f"fill75={r['fill_ratio']:.2f} ar={r['box_aspect_ratio']:.2f} score={r['sam_score']:.3f}",
            flush=True,
        )

    with (args.output_dir / "multimask_per_object.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", *mm_rows["box75_mm_2"][0]])
        writer.writeheader()
        for method, records in sorted(mm_rows.items()):
            for record in records:
                writer.writerow(dict(record, method=method))
    out_json = {
        "area_endpoint": "validate_complex_masks.compare_polygons (px2)",
        "raster_area_diagnostic": {
            method: summarize_metrics([dict(r, rel_area_err=r["raster_rel_area_err"],
                                            abs_pct_err=r["raster_abs_pct_err"]) for r in records])
            for method, records in mm_rows.items()
        },
        "elapsed_s": round(time.time() - t0, 1),
        "parity_min_iou": min(parity_ious) if parity_ious else None,
        "parity_med_iou": float(np.median(parity_ious)) if parity_ious else None,
        "multimask_verification": mm_summary,
        "scale_sweep": sweep_summary,
        "plant_grouped_cv": cv_summary,
        "worst_12_at_075_external_contour": worst_75,
    }
    (args.output_dir / "refinement_summary.json").write_text(json.dumps(out_json, indent=2) + "\n")
    fieldnames = list(rows_75[0].keys())
    with (args.output_dir / "refinement_per_object.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for mode in ("external_contour", "convex_hull"):
            for oid in sorted(per_obj_by_mode[mode]):
                for sc in ALL_SCALES:
                    writer.writerow(per_obj_by_mode[mode][oid][sc])
    print(f"\nSaved refinement_summary.json and refinement_per_object.csv to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
