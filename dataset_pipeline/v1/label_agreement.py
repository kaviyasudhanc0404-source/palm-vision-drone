"""Box agreement between duplicate copies of the same photo.

Two copies of one photo should carry the same boxes once the copy's rotation / flip is undone.
A low agreement for a 90/180-degree rotated copy means its labels were not rotated together
with the image (an export error in one of the sources); s06_transfer_labels repairs those.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dataset_pipeline.config import CLASS_MAP, WORK_DIR
from dataset_pipeline.core.common import dihedral_box, iou_xywh


class LabelAgreement:
    def __init__(self):
        inv = pd.read_csv(WORK_DIR / "inventory.csv")
        self.uids = inv.uid.values  # row order == thumbnail / pair index
        self.inv = inv.set_index("uid")
        ann = pd.read_csv(WORK_DIR / "annotations.csv")
        ann = ann[ann.valid == True]  # noqa: E712 - column is read back as object
        ann["cls"] = [CLASS_MAP[s].get(int(c)) for s, c in zip(ann.source, ann.orig_cls)]
        ann = ann[ann.cls.notna()]
        self.boxes = {u: g[["cls", "xc", "yc", "w", "h"]].values for u, g in ann.groupby("uid")}

    def content_norm(self, uid, b):
        """Image-normalised box -> content-box-normalised box (letterbox removed)."""
        r = self.inv.loc[uid]
        W, H = r.width, r.height
        x0, y0 = (r.cx0, r.cy0) if pd.notna(r.cx0) else (0, 0)
        cw, ch = (r.content_w, r.content_h) if pd.notna(r.content_w) else (W, H)
        return (b[1] * W - x0) / cw, (b[2] * H - y0) / ch, b[3] * W / cw, b[4] * H / ch

    def __call__(self, ui, uj, t) -> tuple[float, int]:
        """Mean best-IoU of the boxes of classes present in both copies, after mapping copy j by t."""
        bi, bj = self.boxes.get(ui), self.boxes.get(uj)
        if bi is None or bj is None:
            return np.nan, 0
        common = set(bi[:, 0]) & set(bj[:, 0])
        if not common:
            return np.nan, 0
        A = [(b[0], self.content_norm(ui, b)) for b in bi if b[0] in common]
        B = [(b[0], dihedral_box(int(t), *self.content_norm(uj, b))) for b in bj if b[0] in common]
        s = [max([iou_xywh(a, b) for cb, b in B if cb == ca] or [0]) for ca, a in A]
        s += [max([iou_xywh(b, a) for ca, a in A if ca == cb] or [0]) for cb, b in B]
        return float(np.mean(s)), len(s)
