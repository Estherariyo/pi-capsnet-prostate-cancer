"""Approach A v2, lever #5: same pipeline as preprocess_picai_cv.py, but the
per-slice crop is sized to the zonal mask's own bounding box (plus a margin)
and RESIZED to a fixed 100x100 output, instead of a fixed 100x100 PHYSICAL
window centered on the mask's centroid.

Root cause this fixes: the old fixed-size crop clips peripheral anatomy (and
any lesion in it) for patients with an unusually large prostate -- this is
the same mechanism blamed for the 17/425 (4.0%) csPCa patients whose lesion
file is non-empty but produces zero pixels after the crop (see the coverage
diagnostic printed by preprocess_picai_cv.py). Sizing the crop to the mask's
own extent means the WHOLE gland is always visible in the fixed output
frame, at a per-patient zoom level, rather than a fixed physical size that
can clip larger anatomy. This is leakage-free: the zonal (prostate) mask is
anatomical and available at inference time without knowing lesion location,
unlike centering the crop on the lesion itself (rejected for that reason --
see chat).

Everything else (T2W+ADC+zonal-mask input, ADC resampled onto the T2W grid,
Pooch25 lesion-source fix, ISUP-to-ordinal-rank mapping, coverage diagnostic)
is unchanged from preprocess_picai_cv.py -- see that file's docstring.
"""
import argparse
import os

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import SimpleITK as sitk
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

PATCH = 100
MARGIN_FRAC = 0.15  # fraction of the bbox's own height/width added on each side
ISUP_TO_RANK = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 5}


def load_img(path):
    return sitk.ReadImage(path)


def resample_to_reference(moving, reference):
    return sitk.Resample(moving, reference, sitk.Transform(), sitk.sitkLinear, 0.0, moving.GetPixelID())


def normalize(img, pmin=0.5, pmax=99.5):
    lo, hi = np.percentile(img, [pmin, pmax])
    img = np.clip(img, lo, hi)
    if hi > lo:
        img = (img - lo) / (hi - lo)
    return img.astype(np.float32)


def bbox_crop_resize(zmask2d, arrays_and_orders, patch=PATCH, margin_frac=MARGIN_FRAC):
    """zmask2d defines the crop region (its own bounding box + margin);
    arrays_and_orders is a list of (arr2d, interp_order) pairs sharing
    zmask2d's (H,W) -- order=1 for continuous images, order=0 for binary
    masks, so masks stay exactly binary after resizing. Returns a list of
    (patch,patch) arrays in the same order as arrays_and_orders."""
    h, w = zmask2d.shape
    ys, xs = np.nonzero(zmask2d)
    y0b, y1b = int(ys.min()), int(ys.max())
    x0b, x1b = int(xs.min()), int(xs.max())
    bh, bw = y1b - y0b + 1, x1b - x0b + 1
    my, mx = int(round(bh * margin_frac)), int(round(bw * margin_frac))
    y0, y1 = max(0, y0b - my), min(h, y1b + my + 1)
    x0, x1 = max(0, x0b - mx), min(w, x1b + mx + 1)

    out = []
    for arr, order in arrays_and_orders:
        # Clamp to THIS array's own shape, not just zmask2d's -- a few
        # patients have a slight grid-size mismatch between the zonal mask
        # and the T2W/ADC arrays (the original fixed-crop code tolerated
        # this implicitly since crop_or_pad clamped per-array; this crop
        # region is derived from zmask2d, so it must be independently
        # clamped for every other array it's applied to). Without this, a
        # crop region valid for zmask2d can be out-of-bounds or degenerate
        # (zero height/width) for a same-index array with different shape,
        # crashing with ZeroDivisionError in the zoom-factor computation.
        ah, aw = arr.shape
        ay0, ay1 = min(y0, ah), min(y1, ah)
        ax0, ax1 = min(x0, aw), min(x1, aw)
        if ay1 <= ay0 or ax1 <= ax0:
            cropped = arr  # degenerate crop for this array -- fall back to the whole array
        else:
            cropped = arr[ay0:ay1, ax0:ax1]
        ch, cw = cropped.shape
        zy, zx = patch / ch, patch / cw
        resized = ndi.zoom(cropped, (zy, zx), order=order)
        # zoom's output size can be off by a pixel from rounding; force exact
        resized = resized[:patch, :patch]
        if resized.shape != (patch, patch):
            padded = np.zeros((patch, patch), dtype=resized.dtype)
            padded[:resized.shape[0], :resized.shape[1]] = resized
            resized = padded
        if order == 0:
            resized = (resized > 0.5).astype(arr.dtype)
        out.append(resized)
    return out


def find_patient_dir(images_root, patient_id):
    d = os.path.join(images_root, str(patient_id))
    return d if os.path.isdir(d) else None


def find_lesion_path(lesion_roots, prefix):
    for root in lesion_roots:
        candidate = os.path.join(root, f"{prefix}.nii.gz")
        if os.path.exists(candidate):
            return candidate
    return None


def process_case(row, images_root, zonal_root, lesion_roots, out_dir):
    """Returns (saved_files, diagnostic); saved_files is always a list."""
    pid, sid = int(row["patient_id"]), int(row["study_id"])
    case_isup = int(row["case_ISUP"])
    case_cspca = row["case_csPCa"] == "YES"
    rank_case = ISUP_TO_RANK[case_isup]

    diag = {"case_cspca": case_cspca, "lesion_file_found": False, "max_lesion_pixels": 0.0}

    pdir = find_patient_dir(images_root, pid)
    if pdir is None:
        return [], diag
    prefix = f"{pid}_{sid}"
    t2w_path = os.path.join(pdir, f"{prefix}_t2w.mha")
    adc_path = os.path.join(pdir, f"{prefix}_adc.mha")
    zonal_path = os.path.join(zonal_root, f"{prefix}.nii.gz")
    lesion_path = find_lesion_path(lesion_roots, prefix)
    diag["lesion_file_found"] = lesion_path is not None
    if not (os.path.exists(t2w_path) and os.path.exists(adc_path) and os.path.exists(zonal_path)):
        return [], diag

    t2w_im = load_img(t2w_path)
    adc_im = resample_to_reference(load_img(adc_path), t2w_im)
    zonal_im = load_img(zonal_path)

    t2 = sitk.GetArrayFromImage(t2w_im).astype(np.float32)
    adc = sitk.GetArrayFromImage(adc_im).astype(np.float32)
    zonal_bin = (sitk.GetArrayFromImage(zonal_im).astype(np.float32) > 0).astype(np.float32)

    if lesion_path is not None:
        lesion_im = load_img(lesion_path)
        tumor_bin = (sitk.GetArrayFromImage(lesion_im).astype(np.float32) > 0).astype(np.float32)
    else:
        tumor_bin = np.zeros_like(zonal_bin)

    t2n = normalize(t2)
    adcn = normalize(adc)

    saved_files = []
    for z in range(t2.shape[0]):
        zmask = zonal_bin[z]
        if zmask.sum() < 10:
            continue

        img_ch0, img_ch1, img_ch2, mask2d = bbox_crop_resize(
            zmask,
            [(t2n[z], 1), (adcn[z], 1), (zmask, 0), (tumor_bin[z], 0)],
        )
        image = np.stack([img_ch0, img_ch1, img_ch2], axis=0)
        mask = mask2d[None]

        mask_pixels = float(mask.sum())
        diag["max_lesion_pixels"] = max(diag["max_lesion_pixels"], mask_pixels)
        lesion_present = mask_pixels > 0
        rank = rank_case if lesion_present else 1

        fname = f"{pid}_{sid}_{z:03d}.npz"
        out_path = os.path.join(out_dir, fname)
        np.savez_compressed(out_path, image=image.astype(np.float32),
                             mask=mask.astype(np.float32), rank=np.int64(rank),
                             patient_id=str(pid))
        saved_files.append((fname, rank))
    return saved_files, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-root", default="/workspace/minisegcaps/data/picai_images/extracted")
    ap.add_argument("--labels-root", default="/workspace/minisegcaps/data/picai_labels")
    ap.add_argument("--out-root", default="/workspace/minisegcaps/data/picai_cache_cv_bbox")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    marksheet = pd.read_csv(os.path.join(args.labels_root, "clinical_information", "marksheet.csv"))
    zonal_root = os.path.join(args.labels_root, "anatomical_delineations", "zonal_pz_tz", "AI", "Yuan23")
    lesion_roots = [
        os.path.join(args.labels_root, "csPCa_lesion_delineations", "human_expert", "resampled"),
        os.path.join(args.labels_root, "csPCa_lesion_delineations", "human_expert", "Pooch25"),
    ]
    for r in lesion_roots:
        if not os.path.isdir(r):
            print(f"WARNING: expected lesion-annotation directory not found: {r}")

    all_dir = os.path.join(args.out_root, "all")
    os.makedirs(all_dir, exist_ok=True)

    patient_label = marksheet.groupby("patient_id")["case_csPCa"].agg(lambda s: "YES" if (s == "YES").any() else "NO")
    patient_ids = patient_label.index.to_numpy()
    labels = patient_label.to_numpy()

    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    fold_of_patient = {}
    for fold_idx, (_, val_idx) in enumerate(skf.split(patient_ids, labels)):
        for pid in patient_ids[val_idx]:
            fold_of_patient[int(pid)] = fold_idx

    manifest_rows = []
    total_slices = 0
    cspca_diag = {"total": 0, "no_file": 0, "file_but_empty": 0, "ok": 0}

    for _, row in tqdm(marksheet.iterrows(), total=len(marksheet), desc="PI-CAI cases (bbox crop)"):
        pid = int(row["patient_id"])
        fold = fold_of_patient.get(pid)
        if fold is None:
            continue
        saved, diag = process_case(row, args.images_root, zonal_root, lesion_roots, all_dir)
        for fname, rank in saved:
            manifest_rows.append({"filename": fname, "rank": rank, "patient_id": pid, "fold": fold})
        total_slices += len(saved)

        if diag["case_cspca"]:
            cspca_diag["total"] += 1
            if not diag["lesion_file_found"]:
                cspca_diag["no_file"] += 1
            elif diag["max_lesion_pixels"] <= 0:
                cspca_diag["file_but_empty"] += 1
            else:
                cspca_diag["ok"] += 1

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = os.path.join(args.out_root, "all_manifest.csv")
    manifest.to_csv(manifest_path, index=False)

    print(f"total: {len(manifest_rows)} slices from {manifest['patient_id'].nunique()} patients -> {all_dir}")
    print("fold sizes (patients):", {k: int((patient_label.index.map(fold_of_patient) == k).sum()) for k in range(args.n_folds)})
    print("manifest ->", manifest_path)

    d = cspca_diag
    print("\n=== csPCa (case_csPCa=YES) label-coverage diagnostic, bbox-crop variant (whole dataset) ===")
    print(f"{d['total']} csPCa patients total | {d['ok']} have a usable non-empty lesion mask | "
          f"{d['no_file']} have NO lesion annotation file in any source | "
          f"{d['file_but_empty']} have a file but zero lesion pixels in every retained slice")
    gap = d["no_file"] + d["file_but_empty"]
    if gap > 0:
        pct = 100.0 * gap / max(1, d["total"])
        print(f"  -> {gap}/{d['total']} ({pct:.1f}%) csPCa patients will be trained/evaluated as if benign on every slice. "
              f"Compare this against preprocess_picai_cv.py's 17/425 (4.0%) to check whether bbox-cropping actually "
              f"recovered the patients whose lesion previously fell outside the fixed crop.")


if __name__ == "__main__":
    main()
