"""Stage 03 (v2) - Write UNIFIED_PALM_YOLO26_V2, validate it, report.

* v1 (UNIFIED_PALM_YOLO26) is copied byte-for-byte with its splits unchanged, so
  results on the v1 part stay comparable.
* New palm_tree images: black padding cropped, salt&pepper removed (Roboflow
  noise), downscaled to MAX_SIDE if larger, JPEG q95.
* Balance: the new images are mature plantation palms, the view v1 lacked. Each
  new TRAIN image gets NEW_TRAIN_AUG box-exact augmented variants (train only).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset_pipeline.config_v2 import (
    MAX_SIDE,
    NEAR_DUP,
    NEW_SOURCES,
    PALM_TREE_ID,
    SEED,
    UNIFIED_NAMES,
    V1_ROOT,
    V2_REPORTS,
    V2_ROOT,
    V2_VIS,
    V2_WORK,
)
from dataset_pipeline.core.augment import augment, write_label
from dataset_pipeline.core.charts import grouped_hbar, stacked_hbar
from dataset_pipeline.core.common import file_md5, get_logger, lp, parse_final_label, read_image, write_image
from dataset_pipeline.core.contact_sheet import make_sheet
from dataset_pipeline.core.derotate import apply_image, plan
from dataset_pipeline.core.duplicates import candidate_pairs, hash_matrix, score_pairs
from dataset_pipeline.core.rendering import remove_salt_pepper

log = get_logger("v2_build", V2_WORK / "pipeline_v2.log")
SPLITS = ["train", "val", "test"]
NAMES = [UNIFIED_NAMES[i] for i in range(5)]
NEW_TRAIN_AUG = 1  # augmented variants per new train image (oversampling of mature palm trees)


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, name, ok, detail=""):
        self.rows.append((name, bool(ok), detail))
        log.info("[%s] %s %s", "PASS" if ok else "FAIL", name, detail)


def out_name(source, stem, uid):
    clean = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)[:60]
    return f"{source}__{clean}__{hashlib.md5(uid.encode()).hexdigest()[:8]}"


def render_new(r):
    img = read_image(Path(r.image_path))
    if abs(float(r.derotate_deg)) > 0:  # every copy was rotated by an augmentation -> rotate back
        img = apply_image(img, plan(img, angle=r.derotate_deg))
    elif isinstance(r.crop, str) and r.crop:
        x0, y0, x1, y1 = (int(v) for v in r.crop.strip("()").split(","))
        img = img[y0:y1, x0:x1]
    if bool(r.sp_clean):
        img = remove_salt_pepper(img)
    s = MAX_SIDE / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return img, s < 1


# --- build ---
def build():
    assert V2_ROOT.name == "UNIFIED_PALM_YOLO26_V2"
    if V2_ROOT.exists():
        shutil.rmtree(lp(V2_ROOT))
    for s in SPLITS:
        for k in ("images", "labels"):
            (V2_ROOT / k / s).mkdir(parents=True, exist_ok=True)
    V2_REPORTS.mkdir(parents=True, exist_ok=True)

    # ---- v1, byte-for-byte
    man1 = pd.read_csv(V1_ROOT / "reports" / "manifest.csv")
    for r in man1.itertuples():
        shutil.copyfile(lp(V1_ROOT / r.image), lp(V2_ROOT / r.image))
        shutil.copyfile(lp(V1_ROOT / r.label), lp(V2_ROOT / r.label))
    man1 = man1.assign(part="v1", new_source="", group_id_v2="")
    log.info("copied %d v1 images", len(man1))

    # ---- new palm_tree images
    U = pd.read_csv(V2_WORK / "units_new.csv")
    rng = np.random.default_rng(SEED)
    rows = []
    for r in U.itertuples():
        img, resized = render_new(r)
        h, w = img.shape[:2]
        name = out_name(r.source, r.stem, r.uid)
        write_image(V2_ROOT / "images" / r.split / f"{name}.jpg", img, 95)
        boxes = [tuple(b) for b in json.loads(r.boxes_json)]
        n, dropped = write_label(V2_ROOT / "labels" / r.split / f"{name}.txt", boxes, w, h)
        assert dropped == 0, r.uid
        base = dict(
            split=r.split,
            width=w,
            height=h,
            n_boxes=n,
            n_trunk=0,
            n_ffb=0,
            n_frond=0,
            n_flower=0,
            n_palm_tree=n,
            source_dataset=NEW_SOURCES[r.source]["folder"],
            source_key=r.source,
            representative_uid=r.uid,
            original_image_path=r.image_path,
            original_split=r.orig_split,
            group_id="",
            duplicate_copies_merged=int(r.n_copies),
            duplicate_member_files=r.duplicate_files,
            letterbox_crop=r.crop if isinstance(r.crop, str) else "",
            orientation_fix="",
            salt_pepper_cleaned=bool(r.sp_clean),
            labels_transferred_from_duplicates="",
            label_repair="",
            augmented_from="",
            augmentation="",
            part="new",
            new_source=NEW_SOURCES[r.source]["title"],
            group_id_v2=r.group_id,
            resized_to_max_side=MAX_SIDE if resized else "",
            flags=r.flags if isinstance(r.flags, str) else "",
        )
        rows.append({**base, "image": f"images/{r.split}/{name}.jpg", "label": f"labels/{r.split}/{name}.txt"})
        if r.split == "train":
            for k in range(1, NEW_TRAIN_AUG + 1):
                aimg, aboxes, params = augment(img, boxes, rng)
                ah, aw = aimg.shape[:2]
                an = f"{name}__aug{k}"
                write_image(V2_ROOT / "images" / "train" / f"{an}.jpg", aimg, 95)
                na, dropped = write_label(V2_ROOT / "labels" / "train" / f"{an}.txt", aboxes, aw, ah)
                assert dropped == 0 and na == n, r.uid
                rows.append(
                    {
                        **base,
                        "width": aw,
                        "height": ah,
                        "image": f"images/train/{an}.jpg",
                        "label": f"labels/train/{an}.txt",
                        "augmented_from": f"images/train/{name}.jpg",
                        "augmentation": json.dumps(params),
                        "duplicate_copies_merged": 0,
                        "duplicate_member_files": "",
                    }
                )
    man = pd.concat([man1, pd.DataFrame(rows)], ignore_index=True)
    man.to_csv(V2_REPORTS / "manifest.csv", index=False)
    yaml.safe_dump(
        {
            "path": V2_ROOT.as_posix(),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": dict(UNIFIED_NAMES),
        },
        open(V2_ROOT / "data.yaml", "w", encoding="utf-8"),
        sort_keys=False,
    )
    log.info(
        "added %d new images (%d originals + %d training augmentations)",
        len(rows),
        int((pd.DataFrame(rows).augmented_from == "").sum()),
        int((pd.DataFrame(rows).augmented_from != "").sum()),
    )
    return man


# --- validate ---
def validate(man):
    C = Checks()
    files = {s: sorted(p.name for p in (V2_ROOT / "images" / s).iterdir()) for s in SPLITS}
    lbls = {s: sorted(p.name for p in (V2_ROOT / "labels" / s).glob("*.txt")) for s in SPLITS}
    pair_bad = sum(len({Path(f).stem for f in files[s]} ^ {Path(f).stem for f in lbls[s]}) for s in SPLITS)
    C.add("every image has exactly one label file and vice versa", pair_bad == 0, f"{pair_bad} unpaired")
    C.add(
        "manifest lists every file",
        sum(map(len, files.values())) == len(man),
        f"{sum(map(len, files.values()))} files / {len(man)} manifest rows",
    )

    bad, empty, rows_by = [], 0, {}
    for s in SPLITS:
        for f in lbls[s]:
            rows, errs = parse_final_label(V2_ROOT / "labels" / s / f)
            rows_by[(s, Path(f).stem)] = rows
            empty += not rows
            if errs:
                bad.append((s, f, errs[:2]))
    C.add("all label rows valid (5 tokens, class 0-4, normalised, inside image)", not bad, f"{len(bad)} files")
    C.add("no empty label files", empty == 0, f"{empty}")

    new = man[man.part == "new"]
    new_cls = set()
    for s, img in zip(new.split, new.image):
        new_cls |= {row[0] for row in rows_by[(s, Path(img).stem)]}
    C.add("new images carry only palm_tree (class 4)", new_cls <= {PALM_TREE_ID}, f"classes {sorted(new_cls)}")

    v1 = man[man.part == "v1"]
    mism = [p for p in list(v1.image) + list(v1.label) if file_md5(V1_ROOT / p) != file_md5(V2_ROOT / p)]
    C.add("v1 part is byte-identical to UNIFIED_PALM_YOLO26 (same files, same splits)", not mism, f"{len(mism)} differ")
    C.add("augmented images only in train", (man[man.augmented_from.fillna("") != ""].split == "train").all())
    g = new[new.augmented_from.fillna("") == ""].groupby("group_id_v2").split.nunique()
    C.add("every new leakage group lies in one split", g.max() == 1 if len(g) else True)

    try:
        from ultralytics.data.utils import check_det_dataset, verify_image_label

        nbad, msgs = 0, []
        for r in man.itertuples():
            out = verify_image_label((str(V2_ROOT / r.image), str(V2_ROOT / r.label), "", False, 5, 0, 0, False))
            nm, nf, ne, nc, msg = out[5:10]
            if out[0] is None or nm or ne or nc or not nf or len(out[1]) != r.n_boxes:
                nbad += 1
            if msg:
                msgs.append(msg)
        C.add("Ultralytics verify_image_label accepts every image/label", nbad == 0, f"{nbad} rejected")
        C.add("Ultralytics raised no warnings", not msgs, f"{msgs[:3]}")
        d = check_det_dataset(str(V2_ROOT / "data.yaml"), autodownload=False)
        C.add(
            "Ultralytics check_det_dataset accepts data.yaml",
            d["nc"] == 5 and list(d["names"].values()) == NAMES,
            f"nc={d['nc']}",
        )
    except Exception as e:  # noqa: BLE001
        C.add("Ultralytics verification", False, repr(e))

    for s in SPLITS:
        q = man[(man.split == s)]
        miss = [n for n in NAMES if q[f"n_{n}"].sum() == 0]
        C.add(f"all 5 classes present in {s}", not miss, f"missing {miss}")

    # independent cross-split near-duplicate scan: new originals vs every v1/new original
    inv = pd.read_csv(V2_WORK / "inventory.csv")
    thumbs = np.load(V2_WORK / "thumbs48.npy")
    U = pd.read_csv(V2_WORK / "units_new.csv")
    split_of = dict(zip(U.uid, U.split))
    v1s = dict(
        zip(
            "v1__" + man[(man.part == "v1")].image.str.split("/").str[-1].str.rsplit(".", n=1).str[0],
            man[man.part == "v1"].split,
        )
    )
    keep = inv.uid.isin(split_of) | inv.uid.isin(v1s)
    sub = inv[keep].reset_index()
    P = score_pairs(candidate_pairs(hash_matrix(sub), 14), thumbs[sub["index"].to_numpy()])
    P = P[[any(d <= c["dist"] and n >= c["ncc"] for c in NEAR_DUP) for d, n in zip(P.dist, P.ncc)]]
    sp = [split_of.get(u, v1s.get(u)) for u in sub.uid]
    isnew = [u in split_of for u in sub.uid]
    leak = P[[(isnew[i] or isnew[j]) and sp[i] != sp[j] for i, j in zip(P.i, P.j)]]
    C.add(
        "no near-duplicate of a new image in another split (independent pHash scan)",
        leak.empty,
        f"{len(leak)} cross-split pairs",
    )
    return C


# --- reports ---
def distributions(man):
    rows = []
    for part, q0 in [("total", man), ("original", man[man.augmented_from.fillna("") == ""])]:
        for s in SPLITS + ["ALL"]:
            q = q0 if s == "ALL" else q0[q0.split == s]
            r = {"subset": part, "split": s, "images": len(q), "boxes": int(q.n_boxes.sum())}
            for n in NAMES:
                r[f"{n}_boxes"] = int(q[f"n_{n}"].sum())
                r[f"{n}_images"] = int((q[f"n_{n}"] > 0).sum())
            rows.append(r)
    CD = pd.DataFrame(rows)
    CD.to_csv(V2_REPORTS / "class_distribution.csv", index=False)
    o = man[man.augmented_from.fillna("") == ""]
    SD = (
        o.groupby(["source_dataset", "split"])
        .agg(images=("image", "size"), palm_tree_boxes=("n_palm_tree", "sum"), boxes=("n_boxes", "sum"))
        .reset_index()
    )
    SD.to_csv(V2_REPORTS / "source_distribution.csv", index=False)

    V2_VIS.mkdir(parents=True, exist_ok=True)
    tot = CD[CD.subset == "total"].set_index("split")
    data = pd.DataFrame({s: [tot.loc[s, f"{n}_boxes"] for n in NAMES] for s in SPLITS}, index=NAMES)
    v1cd = pd.read_csv(V1_ROOT / "reports" / "class_distribution.csv")
    v1t = v1cd[(v1cd.subset == "total") & (v1cd.split == "ALL")].iloc[0]
    comp = pd.DataFrame(
        {"v1": [v1t[f"{n}_boxes"] for n in NAMES], "v2": [tot.loc["ALL", f"{n}_boxes"] for n in NAMES]}, index=NAMES
    )
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), facecolor="#fcfcfb")
    grouped_hbar(ax[0], data, SPLITS, "V2 boxes per class and split (incl. train augmentation)", "boxes")
    grouped_hbar(ax[1], comp, ["v1", "v2"], "Boxes per class: v1 vs v2 (all splits)", "boxes")
    for a in ax:
        a.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(V2_VIS / "class_distribution.png", dpi=150)
    plt.close(fig)

    pt = o.pivot_table(index="source_dataset", columns="split", values="n_palm_tree", aggfunc="sum", fill_value=0)
    pt = pt[SPLITS].loc[pt.sum(1).sort_values(ascending=False).index]
    pt = pt[pt.sum(1) > 0]
    fig, ax = plt.subplots(figsize=(10, 3.2), facecolor="#fcfcfb")
    stacked_hbar(ax, pt, SPLITS, "palm_tree boxes per source dataset (original images)", "palm_tree boxes")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(V2_VIS / "palm_tree_sources.png", dpi=150)
    plt.close(fig)

    new = man[man.part == "new"]
    for s in SPLITS:
        q = new[(new.split == s) & (new.augmented_from.fillna("") == "")].head(16)
        items = [
            (V2_ROOT / r.image, [tuple(x) for x in parse_final_label(V2_ROOT / r.label)[0]], Path(r.image).stem)
            for r in q.itertuples()
        ]
        if items:
            make_sheet(items, V2_VIS / f"new_palm_tree_samples_{s}.jpg", cols=4, tile=360, names=UNIFIED_NAMES)
    aug = new[new.augmented_from.fillna("") != ""].head(8)
    items = []
    for r in aug.itertuples():
        src = man[man.image == r.augmented_from].iloc[0]
        items += [
            (V2_ROOT / src.image, [tuple(x) for x in parse_final_label(V2_ROOT / src.label)[0]], "original"),
            (V2_ROOT / r.image, [tuple(x) for x in parse_final_label(V2_ROOT / r.label)[0]], "train augmentation"),
        ]
    if items:
        make_sheet(items, V2_VIS / "new_palm_tree_augmentation.jpg", cols=4, tile=360, names=UNIFIED_NAMES)
    return CD, SD


def audit_reports():
    inv = pd.read_csv(V2_WORK / "inventory.csv")
    M = pd.read_csv(V2_WORK / "members_new.csv")
    rows = []
    for key, s in NEW_SOURCES.items():
        q, m = inv[inv.source == key], M[M.source == key]
        rows.append(
            {
                "source": s["title"],
                "folder": s["folder"],
                "license": s["license"],
                "palm_class_used": s["names"][s["palm_class"]],
                "files": len(q),
                "unique_photos": q.stem.nunique(),
                "files_with_palm_class": int((q.n_palm_rows > 0).sum()),
                "palm_boxes_in_files": int(q.n_palm_rows.sum()),
                **{
                    f"{c}": int((m.category == c).sum())
                    for c in ["kept", "duplicate of v1", "duplicate", "no palm_tree label", "invalid", "leakage"]
                },
                "note": s["note"],
            }
        )
    A = pd.DataFrame(rows)
    A.to_csv(V2_REPORTS / "new_sources_audit.csv", index=False)
    M[M.status == "excluded"].to_csv(V2_REPORTS / "excluded_new_samples.csv", index=False)
    return A, M


def final_report(man, C, CD, A, M):
    tot = CD[CD.subset == "total"].set_index("split")
    org = CD[CD.subset == "original"].set_index("split")
    v1cd = pd.read_csv(V1_ROOT / "reports" / "class_distribution.csv")
    v1t = v1cd[(v1cd.subset == "total")].set_index("split")
    U = pd.read_csv(V2_WORK / "units_new.csv")
    L = []
    w = L.append
    w("=" * 96)
    w("UNIFIED_PALM_YOLO26_V2 - DATASET REPORT")
    w("=" * 96)
    w(f"Location : {V2_ROOT}")
    w(f"Config   : {V2_ROOT / 'data.yaml'}   (classes 0 trunk, 1 ffb, 2 frond, 3 flower, 4 palm_tree)")
    w(
        "Built by : python -m dataset_pipeline v2  (inputs read-only: UNIFIED_PALM_YOLO26 and the three palm-tree sources)"
    )
    w("")
    w("1. WHAT V2 IS")
    w("   V2 = UNIFIED_PALM_YOLO26 (v1, byte-identical, same train/val/test files)")
    w("        + new palm_tree images from three public datasets (only the palm class of each source -> class 4).")
    w("")
    w("2. NEW SOURCES - WHAT WAS FOUND AND USED")
    for _, r in A.iterrows():
        w(f"   {r['source']} ({r['folder']}, class '{r['palm_class_used']}', {r['license']})")
        w(
            f"     files {r['files']}, unique photos {r['unique_photos']}, files with palm class "
            f"{r['files_with_palm_class']} ({r['palm_boxes_in_files']} boxes)"
        )
        w(
            f"     kept {r['kept']} | already in v1 {r['duplicate of v1']} | duplicate copies {r['duplicate']} | "
            f"no palm label {r['no palm_tree label']} | invalid {r['invalid']} | leakage {r['leakage']}"
        )
        w(f"     {r['note']}")
    w("")
    w("   KEY FINDING: every one of the 2,409 'Oil palm v1' images with a palm-tree box is the SAME photo")
    w("   (pixel match, NCC 1.00) as an image already in v1 (via Unified-Palm-Dataset), with the same boxes")
    w("   (box IoU 0.995) and a LOWER resolution (480 px vs 512 px). It adds no new palm trees and was not")
    w("   added again. Its other 253 images only carry health classes (beath/death/health/nohealth) on")
    w("   fronds or dead crowns, not palm-tree boxes, and were excluded as instructed.")
    w("   New, unique palm-tree data therefore comes from large-tree (mature plantation palms) and")
    w("   medium-tree - exactly the mature-tree view that v1 was missing.")
    w("")
    w("3. PROCESSING OF THE NEW IMAGES")
    w("   - Roboflow 3x augmented copies collapsed to one photo (copy kept: not rotated > least salt&pepper >")
    w("     sharpest); salt&pepper noise removed (selective median); black padding cropped where present;")
    w(f"     downscaled to max side {MAX_SIDE} px (aspect kept; training runs at 640).")
    inv = pd.read_csv(V2_WORK / "inventory.csv")
    rl = inv[inv.source.isin(["lrg", "med"])]
    rotated = (rl.rot_angle.abs() >= 1) | rl.corner_fill.astype(bool)
    kept = inv[inv.uid.isin(U.uid)]
    w(
        f"   - Rotation augmentation: {int(rotated.sum())} of {len(rl)} large/medium-tree copies are rotated"
        f" (fill wedges, enlarged boxes)."
    )
    w(
        f"     Every photo had an unrotated copy, which was kept: rotated images kept = "
        f"{int(((kept.rot_angle.abs() >= 1) | kept.corner_fill.astype(bool)).sum())}, "
        f"rotated back = {int((U.derotate_deg.abs() > 0).sum())}."
    )
    w(
        "   - Duplicate check against all v1 images (orientation-invariant pHash + pixel NCC): "
        f"{int((M.category == 'duplicate of v1').sum())} new files were already in v1."
    )
    w(
        f"   - Leakage groups (camera counter sequences, WhatsApp series, video frames, near-duplicates): "
        f"{U.group_id.nunique()} groups for {len(U)} new photos; each group in one split."
    )
    w(f"   - Balance: each new TRAIN image gets {NEW_TRAIN_AUG} label-exact augmented variant (crop/flip/colour) to")
    w("     raise the share of mature palm trees during training. No augmentation in val/test.")
    w("")
    w("4. FINAL SIZE")
    w(f"   {'split':6s}{'images':>8s}{'(original)':>12s}{'boxes':>8s}" + "".join(f"{n:>11s}" for n in NAMES))
    for s in SPLITS + ["ALL"]:
        w(
            f"   {s:6s}{int(tot.loc[s, 'images']):8d}{int(org.loc[s, 'images']):12d}{int(tot.loc[s, 'boxes']):8d}"
            + "".join(f"{int(tot.loc[s, n + '_boxes']):11d}" for n in NAMES)
        )
    w("   v1 for comparison:")
    for s in SPLITS + ["ALL"]:
        w(
            f"   {s:6s}{int(v1t.loc[s, 'images']):8d}{'':12s}{int(sum(v1t.loc[s, n + '_boxes'] for n in NAMES)):8d}"
            + "".join(f"{int(v1t.loc[s, n + '_boxes']):11d}" for n in NAMES)
        )
    tr = tot.loc["train"]
    shares = {n: tr[f"{n}_boxes"] / tr.boxes for n in NAMES}
    w("   train box share: " + ", ".join(f"{n} {100 * v:.1f}%" for n, v in shares.items()))
    w(
        f"   palm_tree boxes: v1 {int(v1t.loc['ALL', 'palm_tree_boxes'])} -> v2 {int(tot.loc['ALL', 'palm_tree_boxes'])}"
        f" (+{int(tot.loc['ALL', 'palm_tree_boxes'] - v1t.loc['ALL', 'palm_tree_boxes'])});"
        f" palm_tree is now within the trunk/ffb/frond range; flower stays the minority class."
    )
    w("")
    w("5. VALIDATION")
    for name, ok, det in C.rows:
        w(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({det})" if det else ""))
    w("")
    w("6. KNOWN LIMITATIONS (human attention)")
    w("   - large/medium-tree boxes cover trunk + crown base (narrow), like the Unified palm_tree boxes; they")
    w("     do not include the full frond spread. Your own images box the full tree. palm_tree is still not")
    w("     drawn one consistent way across sources.")
    w("   - large/medium-tree images show visible trunks that are not boxed as 'trunk' (partial labels), and")
    w("     some background palms are not boxed at all. This can slightly lower trunk/palm_tree recall.")
    w("   - medium-tree images were stretched to 512x512 by their source export (original aspect unknown).")
    w("   - Rotations below ~2 deg are not detectable; a few large-tree photos (e.g. IMG_5628) keep a thin")
    w("     dark edge from such a slight rotation.")
    w("   - Still no drone imagery; v2 adds ground-level mature palms only.")
    w("")
    w("7. TRAIN (local venv)")
    w(
        f'   yolo detect train data="{(V2_ROOT / "data.yaml").as_posix()}" model=yolo26s.pt imgsz=640 epochs=150 '
        "patience=30 flipud=0.0 seed=0"
    )
    w("   Compare with v1 on the SAME v1 test images (they are unchanged in v2) plus the new test images.")
    (V2_REPORTS / "final_report_v2.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def main():
    man = build()
    C = validate(man)
    CD, SD = distributions(man)
    A, M = audit_reports()
    final_report(man, C, CD, A, M)
    if not all(ok for _, ok, _ in C.rows):
        sys.exit("validation failed")


if __name__ == "__main__":
    main()
