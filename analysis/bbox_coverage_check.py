"""Label-only check of the 17 empty-mask csPCa patients: does the leakage-free
prostate-bounding-box crop (preprocess_picai_cv_bbox.py, margin 0.15, resized
to 100x100) keep lesion pixels that the fixed 100x100 centroid crop loses?
Uses only picai_labels (zonal AI masks + lesion masks); the crop logic is
imported verbatim from the two preprocessing scripts."""
import csv, os, sys
import numpy as np, SimpleITK as sitk
sys.path.insert(0, sys.argv[2])
from preprocess_picai_cv import crop_or_pad
from preprocess_picai_cv_bbox import bbox_crop_resize
LAB = sys.argv[1]
zonal_root = os.path.join(LAB, "anatomical_delineations", "zonal_pz_tz", "AI", "Yuan23")
les_roots = [os.path.join(LAB, "csPCa_lesion_delineations", "human_expert", d) for d in ("resampled", "Pooch25")]
rows = [r for r in csv.DictReader(open(os.path.join(LAB, "clinical_information", "marksheet.csv"))) if r["case_csPCa"] == "YES"]
fixed_empty, bbox_empty, results = [], [], []
for r in rows:
    prefix = f"{r['patient_id']}_{r['study_id']}"
    zp = os.path.join(zonal_root, prefix + ".nii.gz")
    lp = next((os.path.join(d, prefix + ".nii.gz") for d in les_roots if os.path.exists(os.path.join(d, prefix + ".nii.gz"))), None)
    if not os.path.exists(zp) or lp is None: continue
    z = (sitk.GetArrayFromImage(sitk.ReadImage(zp)) > 0).astype(np.float32)
    t = (sitk.GetArrayFromImage(sitk.ReadImage(lp)) > 0).astype(np.float32)
    fx = bb = 0.0; nsl = 0
    for k in range(min(z.shape[0], t.shape[0])):
        zm = z[k]
        if zm.sum() < 10: continue
        nsl += 1
        ys, xs = np.nonzero(zm)
        fx = max(fx, float(crop_or_pad(t[k], (ys.mean(), xs.mean())).sum()))
        bb = max(bb, float(bbox_crop_resize(zm, [(t[k], 0)])[0].sum()))
    results.append((int(r["patient_id"]), fx, bb, float(t.sum())))
    if fx == 0: fixed_empty.append(int(r["patient_id"]))
    if bb == 0: bbox_empty.append(int(r["patient_id"]))
print("csPCa studies checked:", len(results))
print("fixed crop: empty", len(fixed_empty), sorted(fixed_empty))
print("bbox crop : empty", len(bbox_empty), sorted(bbox_empty))
rec = sorted(set(fixed_empty) - set(bbox_empty)); lost = sorted(set(bbox_empty) - set(fixed_empty))
print("recovered by bbox among fixed-empty:", len(rec), rec)
print("newly empty under bbox:", len(lost), lost)
for p, fx, bb, tot in results:
    if p in fixed_empty: print(f"  {p}: lesion voxels in volume {tot:.0f}, max lesion px/slice fixed {fx:.0f}, bbox {bb:.0f}")
