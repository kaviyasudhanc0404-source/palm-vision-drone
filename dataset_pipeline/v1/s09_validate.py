"""Stage 09 - Automated validation, reports and visual previews.

Validation is independent of the build logic where possible: labels are
re-parsed from disk, images re-opened, leakage re-checked with orientation-
invariant perceptual hashes across splits, and every file is re-verified with
Ultralytics' own `verify_image_label`.
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import yaml
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset_pipeline.config import (
    OUTPUT_ROOT,
    REPORTS_DIR,
    SEED,
    SOURCES,
    UNIFIED_NAMES,
    VIS_DIR,
    WORK_DIR,
)
from dataset_pipeline.core.charts import INK, INK2, MUTED, SURFACE, grouped_hbar, stacked_hbar
from dataset_pipeline.core.common import get_logger, lp, parse_final_label, perceptual_hashes, read_image
from dataset_pipeline.core.contact_sheet import draw_boxes, make_sheet
from dataset_pipeline.core.duplicates import candidate_pairs, fine_similarity, hash_matrix, score_pairs

log = get_logger("validate", WORK_DIR / "pipeline.log")
SPLITS = ["train", "val", "test"]
NAMES = [UNIFIED_NAMES[i] for i in range(5)]


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail=""):
        self.rows.append((name, bool(ok), detail))
        log.info("[%s] %s %s", "PASS" if ok else "FAIL", name, detail)

    @property
    def all_ok(self):
        return all(ok for _, ok, _ in self.rows)


# --- loading ---
def load_split(split):
    imgs = sorted((OUTPUT_ROOT / "images" / split).glob("*"))
    lbls = sorted((OUTPUT_ROOT / "labels" / split).glob("*.txt"))
    return imgs, lbls


# --- main ---
def main():
    C = Checks()
    man = pd.read_csv(REPORTS_DIR / "manifest.csv")
    man["is_aug"] = man.augmented_from.fillna("") != ""

    # --- 1. files / pairing ---
    all_names, records, label_errors = [], [], []
    for s in SPLITS:
        imgs, lbls = load_split(s)
        istems = {p.stem for p in imgs}
        lstems = {p.stem for p in lbls}
        C.add(f"{s}: every image has a label file", istems <= lstems, f"{len(istems - lstems)} missing")
        C.add(f"{s}: every label file has an image", lstems <= istems, f"{len(lstems - istems)} orphan")
        all_names += [p.name for p in imgs]
        for p in imgs:
            rows, errs = parse_final_label(OUTPUT_ROOT / "labels" / s / f"{p.stem}.txt")
            label_errors += [(s, p.name, e) for e in errs]
            records.append({"split": s, "file": p.name, "rows": rows})
    C.add(
        "no duplicate filenames across splits",
        len(all_names) == len(set(all_names)),
        f"{len(all_names) - len(set(all_names))} duplicates",
    )
    C.add(
        "all label rows valid (5 fields, class 0-4, normalized, inside image)",
        not label_errors,
        f"{len(label_errors)} errors",
    )
    empty = [r for r in records if not r["rows"]]
    C.add(
        "no unintended empty label files (dataset has no negative samples by design)", not empty, f"{len(empty)} empty"
    )

    # --- 2. images open / sizes / EXIF ---
    bad, exif_rot, size_mismatch = [], [], []
    mdims = {Path(p).name: (w, h) for p, w, h in zip(man.image, man.width, man.height)}
    for r in records:
        p = OUTPUT_ROOT / "images" / r["split"] / r["file"]
        try:
            with Image.open(lp(p)) as im:
                im.verify()
            with Image.open(lp(p)) as im:
                if im.getexif().get(274, 1) not in (1, None):
                    exif_rot.append(r["file"])
                if (im.width, im.height) != mdims.get(r["file"]):
                    size_mismatch.append(r["file"])
        except Exception as e:  # noqa: BLE001
            bad.append((r["file"], str(e)))
    C.add("all images open and verify", not bad, f"{len(bad)} unreadable")
    C.add("no EXIF orientation tags (labels match stored pixel orientation)", not exif_rot, f"{len(exif_rot)}")
    C.add("image sizes match manifest", not size_mismatch, f"{len(size_mismatch)} mismatches")

    # --- 3. Ultralytics verification ---
    try:
        from ultralytics.data.utils import check_det_dataset, verify_image_label

        nc_bad, msgs = 0, []
        for r in records:
            im = str(OUTPUT_ROOT / "images" / r["split"] / r["file"])
            lb = str(OUTPUT_ROOT / "labels" / r["split"] / (Path(r["file"]).stem + ".txt"))
            out = verify_image_label((im, lb, "", False, 5, 0, 0, False))
            # returns (im_file, lb, shape, segments, keypoints, nm, nf, ne, nc, msg)
            nm, nf, ne, nc, msg = out[5:10]
            if out[0] is None or nm or ne or nc or not nf or len(out[1]) != len(r["rows"]):
                nc_bad += 1
            if msg:
                msgs.append(msg)
        C.add(
            "Ultralytics verify_image_label accepts every image/label (no missing/empty/corrupt, no rows dropped)",
            nc_bad == 0,
            f"{nc_bad} rejected",
        )
        C.add("Ultralytics raised no warnings (e.g. duplicate labels, restored JPEG)", not msgs, f"{msgs[:3]}")
        d = check_det_dataset(str(OUTPUT_ROOT / "data.yaml"), autodownload=False)
        C.add(
            "Ultralytics check_det_dataset accepts data.yaml",
            d["nc"] == 5 and list(d["names"].values()) == NAMES,
            f"nc={d['nc']} names={list(d['names'].values())}",
        )
    except Exception as e:  # noqa: BLE001
        C.add("Ultralytics verification", False, repr(e))

    # --- 4. data.yaml ---
    y = yaml.safe_load(open(OUTPUT_ROOT / "data.yaml", encoding="utf-8"))
    C.add("data.yaml: absolute path exists", Path(y["path"]).is_absolute() and Path(y["path"]).exists(), y["path"])
    C.add("data.yaml: split dirs", (y["train"], y["val"], y["test"]) == ("images/train", "images/val", "images/test"))
    C.add("data.yaml: exact class order", y["names"] == UNIFIED_NAMES, str(y["names"]))

    # --- 5. class coverage / mapping ---
    cls_split = {s: Counter() for s in SPLITS}
    img_split = {s: Counter() for s in SPLITS}
    for r in records:
        cls_split[r["split"]].update(c for c, *_ in r["rows"])
        img_split[r["split"]].update({c for c, *_ in r["rows"]})
    for s in SPLITS:
        missing = [NAMES[c] for c in range(5) if cls_split[s][c] == 0]
        C.add(f"{s}: all five classes present", not missing, f"missing {missing}" if missing else "")
    lab_vs_man = man.groupby("split")[[f"n_{n}" for n in NAMES]].sum()
    disk = pd.DataFrame({s: [cls_split[s][c] for c in range(5)] for s in SPLITS}, index=[f"n_{n}" for n in NAMES]).T
    C.add(
        "label files on disk agree with manifest class counts",
        (lab_vs_man.loc[SPLITS].to_numpy() == disk.loc[SPLITS].to_numpy()).all(),
    )
    cm = pd.read_csv(REPORTS_DIR / "class_mapping.csv")
    okmap = cm[cm.unified_class != "EXCLUDED"]
    C.add(
        "class mapping consistent (every mapped name/id matches data.yaml)",
        all(UNIFIED_NAMES[int(i)] == n for i, n in zip(okmap.unified_id, okmap.unified_class)),
    )

    # --- 6. leakage ---
    C.add("augmented images only in train", man[man.is_aug].split.eq("train").all(), f"{man.is_aug.sum()} augmented")
    gsplit = man[~man.is_aug].groupby("group_id").split.nunique()
    C.add(
        "every leakage group (video/session/sequence/near-dup) in exactly one split",
        (gsplit == 1).all(),
        f"{(gsplit > 1).sum()} groups span splits",
    )
    # independent perceptual-hash scan across splits (original images only)
    base = man[~man.is_aug].reset_index(drop=True)
    hrows, thumbs = [], []
    for p in base.image:
        img = read_image(OUTPUT_ROOT / p)
        phs, dh, th, cb = perceptual_hashes(img, (0, 0, img.shape[1], img.shape[0]))
        hrows.append({f"ph{t}": f"{v:016x}" for t, v in enumerate(phs)})
        thumbs.append(th)
    H = pd.DataFrame(hrows)
    P = score_pairs(candidate_pairs(hash_matrix(H), 8), np.stack(thumbs))
    P = P[base.split.values[P.i] != base.split.values[P.j]]
    P = P[P.ncc >= 0.85]
    leaks = []
    for p in P.itertuples():
        a = read_image(OUTPUT_ROOT / base.image[p.i])
        b = read_image(OUTPUT_ROOT / base.image[p.j])
        fn, en = fine_similarity(a, (0, 0, a.shape[1], a.shape[0]), b, (0, 0, b.shape[1], b.shape[0]), int(p.t))
        leaks.append(
            {
                "image_a": base.image[p.i],
                "split_a": base.split[p.i],
                "image_b": base.image[p.j],
                "split_b": base.split[p.j],
                "phash_dist": p.dist,
                "ncc48": round(p.ncc, 3),
                "fine_ncc": round(fn, 3),
                "edge_ncc": round(en, 3),
                "verdict": "DUPLICATE" if en >= 0.93 else "similar scene (different photo)",
            }
        )
    L = pd.DataFrame(
        leaks,
        columns=["image_a", "split_a", "image_b", "split_b", "phash_dist", "ncc48", "fine_ncc", "edge_ncc", "verdict"],
    )
    L.to_csv(REPORTS_DIR / "cross_split_similarity_check.csv", index=False)
    ndup = int((L.verdict == "DUPLICATE").sum()) if len(L) else 0
    C.add(
        "no duplicate image shared between train/val/test (independent pHash + edge-NCC scan)",
        ndup == 0,
        f"{ndup} duplicates; {len(L) - ndup} visually-similar-but-different pairs listed for review",
    )

    # --- 7. exclusions documented ---
    inv = pd.read_csv(WORK_DIR / "inventory.csv")
    M = pd.read_csv(WORK_DIR / "unit_members.csv")
    kept = set(man[~man.is_aug].representative_uid)
    excl = M[M.status == "excluded"]
    accounted = set(excl.uid) | kept
    C.add(
        "every source image is either in the dataset or documented as excluded",
        set(inv.uid) <= accounted and len(inv) == len(excl) + len(kept & set(inv.uid)),
        f"{len(inv)} source files = {len(kept & set(inv.uid))} kept + {len(excl)} excluded "
        f"(+ {sum(1 for k in kept if k.startswith('ptd__'))} originals recovered from palm_images)",
    )

    # --- reports ---
    ex = excl.merge(inv[["uid", "image_path"]], on="uid", how="left")
    ex["dataset"] = ex.source.map(lambda s: SOURCES[s]["folder"])
    ex["category"] = ex.reason.str.extract(r"^(duplicate|Roboflow augmented|empty label|no target)", expand=False).map(
        {
            "duplicate": "duplicate",
            "Roboflow augmented": "augmented export copy",
            "empty label": "empty label file (unlabelled positives)",
            "no target": "no target classes",
        }
    )
    ex = ex.merge(inv[["uid", "label_empty"]], on="uid", how="left")
    ex["source_label_file_empty"] = ex.label_empty.fillna(False).astype(bool)
    ex[["dataset", "orig_split", "file", "category", "reason", "source_label_file_empty", "image_path"]].to_csv(
        REPORTS_DIR / "excluded_samples.csv", index=False
    )

    rows = []
    for s in SPLITS + ["ALL"]:
        sub = man if s == "ALL" else man[man.split == s]
        for part, d in (("original", sub[~sub.is_aug]), ("augmented", sub[sub.is_aug]), ("total", sub)):
            r = {"split": s, "subset": part, "images": len(d), "boxes": int(d.n_boxes.sum())}
            for n in NAMES:
                r[f"{n}_boxes"] = int(d[f"n_{n}"].sum())
                r[f"{n}_images"] = int((d[f"n_{n}"] > 0).sum())
            r["multi_class_images"] = int(((d[[f"n_{n}" for n in NAMES]] > 0).sum(1) >= 2).sum())
            rows.append(r)
    CD = pd.DataFrame(rows)
    CD.to_csv(REPORTS_DIR / "class_distribution.csv", index=False)

    srows = []
    orig = man[~man.is_aug]
    for (src, s), d in list(orig.groupby(["source_dataset", "split"])) + [
        ((src, "ALL"), d) for src, d in orig.groupby("source_dataset")
    ]:
        r = {"source_dataset": src, "split": s, "images": len(d), "boxes": int(d.n_boxes.sum())}
        for n in NAMES:
            r[f"{n}_boxes"] = int(d[f"n_{n}"].sum())
            r[f"{n}_images"] = int((d[f"n_{n}"] > 0).sum())
        srows.append(r)
    SD = pd.DataFrame(srows).sort_values(["source_dataset", "split"])
    SD.to_csv(REPORTS_DIR / "source_distribution.csv", index=False)

    # --- charts ---
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": SURFACE})
    tot = CD[CD.subset == "total"].set_index("split")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    grouped_hbar(
        axes[0],
        pd.DataFrame({s: [tot.loc[s, f"{n}_boxes"] for n in NAMES] for s in SPLITS}, index=NAMES),
        SPLITS,
        "Object instances (boxes) per class",
        "boxes",
    )
    grouped_hbar(
        axes[1],
        pd.DataFrame({s: [tot.loc[s, f"{n}_images"] for n in NAMES] for s in SPLITS}, index=NAMES),
        SPLITS,
        "Images containing each class",
        "images",
    )
    axes[0].legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK2)
    fig.suptitle(
        "UNIFIED_PALM_YOLO26 - class distribution by split (train includes 184 flower augmentations)",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(VIS_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    sall = SD[SD.split == "ALL"].set_index("source_dataset")
    srcs = list(sall.index)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    stacked_hbar(
        axes[0],
        pd.DataFrame({s: [sall.loc[s, f"{n}_boxes"] for n in NAMES] for s in srcs}, index=NAMES),
        srcs,
        "Boxes per class by source dataset (originals only)",
        "boxes",
    )
    stacked_hbar(
        axes[1],
        pd.DataFrame({s: [sall.loc[s, f"{n}_images"] for n in NAMES] for s in srcs}, index=NAMES),
        srcs,
        "Images per class by source dataset (originals only)",
        "images",
    )
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=9, loc="lower center", ncol=len(srcs), labelcolor=INK2)
    fig.text(
        0.01,
        0.005,
        "Note: all 590 oil-palm-plantation images also exist in Unified-Palm-Dataset; the aspect-"
        "correct Unified copy was kept, so their content is counted under Unified-Palm-Dataset.",
        fontsize=8,
        color=MUTED,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(VIS_DIR / "source_distribution.png", dpi=150)
    plt.close(fig)

    # --- sample previews ---
    rng = np.random.default_rng(SEED)
    for s in SPLITS:
        out = VIS_DIR / f"sample_{s}_annotations"
        if out.exists():
            for f in out.glob("*"):
                f.unlink()
        out.mkdir(parents=True, exist_ok=True)
        sheet = []
        sub = man[(man.split == s) & ~man.is_aug]
        for n in NAMES:
            cand = sub[sub[f"n_{n}"] > 0]
            for _, r in cand.sample(min(4, len(cand)), random_state=int(rng.integers(1e9))).iterrows():
                img = read_image(OUTPUT_ROOT / r.image)
                rows, _ = parse_final_label(OUTPUT_ROOT / r.label)
                k = min(1.0, 1000 / max(img.shape[:2]))
                if k < 1:
                    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                vis = draw_boxes(img, rows, UNIFIED_NAMES, thick=2)
                name = f"{n}__{Path(r.image).stem[:70]}.jpg"
                cv2.imencode(".jpg", vis)[1].tofile(lp(out / name))
                sheet.append((vis, [], f"[{n}] {r.source_key} {Path(r.image).stem[:30]}"))
        for src in sorted(sub.source_key.unique()):
            cand = sub[sub.source_key == src]
            for _, r in cand.sample(min(2, len(cand)), random_state=int(rng.integers(1e9))).iterrows():
                img = read_image(OUTPUT_ROOT / r.image)
                rows, _ = parse_final_label(OUTPUT_ROOT / r.label)
                vis = draw_boxes(img, rows, UNIFIED_NAMES, thick=max(2, img.shape[1] // 400))
                cv2.imencode(".jpg", vis)[1].tofile(lp(out / f"source_{src}__{Path(r.image).stem[:60]}.jpg"))
        make_sheet(sheet, WORK_DIR / "review" / f"final_{s}_sheet.jpg", cols=5, tile=300)
    aug = man[man.is_aug].head(10)
    make_sheet(
        [
            (read_image(OUTPUT_ROOT / r.image), parse_final_label(OUTPUT_ROOT / r.label)[0], Path(r.image).stem[-40:])
            for r in aug.itertuples()
        ],
        WORK_DIR / "review" / "final_aug_sheet.jpg",
        cols=5,
        tile=300,
        names=UNIFIED_NAMES,
    )

    # --- validation report ---
    lines = [
        "UNIFIED_PALM_YOLO26 - automated validation report",
        f"generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"dataset:   {OUTPUT_ROOT}",
        "",
    ]
    for name, ok, det in C.rows:
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({det})" if det else ""))
    lines += [
        "",
        f"OVERALL: {'ALL CHECKS PASSED' if C.all_ok else 'FAILURES PRESENT'}",
        "",
        "Split totals (images / boxes):",
    ]
    for s in SPLITS:
        t = tot.loc[s]
        lines.append(
            f"  {s:5s}: {int(t.images):5d} images, {int(t.boxes):6d} boxes  | "
            + ", ".join(f"{n}={int(t[f'{n}_boxes'])}" for n in NAMES)
        )
    if label_errors:
        lines += ["", "Label errors:"] + [f"  {a} {b}: {c}" for a, b, c in label_errors[:50]]
    (REPORTS_DIR / "validation_checks.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return C.all_ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
