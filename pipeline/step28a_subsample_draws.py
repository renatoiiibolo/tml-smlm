#!/usr/bin/env python3
"""New random draws of the capped clouds: persistence diagrams of independent subsamples at the same cap.

Supports: Supplemental Material S2.

Step 1 keeps, for every nucleus, one random subsample of at most 2,000 localizations of the nuclear field and of
at most 5,000 of the unclustered background, and every later step reads that one draw. This step draws again, with
the same caps, the same filtration and the same diagram code as step 1, and writes the diagrams of each new draw to
its own folder, so that the later steps can be run on it unchanged. Each nucleus has its own random stream, set by
the draw number and the name of its file, so that the subsets of different nuclei are independent. A nucleus with
no more points than the cap has only one subsample, itself, and its diagram does not change between draws; the
manifest of the draw states how many nuclei are subsampled.

The nuclear field is drawn for every nucleus. The background is drawn for the nuclei of the markers named with
--noise-markers (default: the gamma-H2AX and Mre11 nuclei of the photon archive, the two partners of the panel of
Fig. 9(c)); the diagrams of the other scales that the later steps do not read are written empty. A nucleus whose
file lacks the background that is now asked for gets it added, with the seed of a fresh draw, and nothing else in
the file changes.

Run from the project directory (the one holding data/ and diagrams/), with OMP_NUM_THREADS=1:
    python step28a_subsample_draws.py --draw 101 --n-jobs 3

Outputs: diagrams_draw<draw>/ (one .npz per nucleus, the keys of step 1) and diagrams_draw<draw>/draw_manifest.json.
A run that stops resumes with the nuclei that are not yet written.
"""

import argparse
import hashlib
import json
import logging
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import step1_topology_features as s1

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

UNSAFE = re.compile(r"[^A-Za-z0-9_.\-]")
EMPTY = np.empty((0, 2))


def stem_of(row) -> str:
    return UNSAFE.sub("_", f"{row['source']}__{row['cell_type']}__{row['marker']}__{row['condition']}__{row['replicate']}")


def nucleus_seed(draw: int, stem: str, scale: str) -> int:
    digest = hashlib.sha256(f"{draw}|{scale}|{stem}".encode()).hexdigest()
    return int(digest[:8], 16)


def draw_one(row: dict, draw: int, out_dir: Path, with_noise: bool) -> dict:
    stem = stem_of(row)
    path = out_dir / f"{stem}.npz"
    existing = None
    if path.exists():
        existing = dict(np.load(path))
        if not with_noise or len(existing["noise_h0"]) + len(existing["noise_h1"]) > 0:
            return {"stem": stem, "status": "present"}
        # the file was written without the background of this nucleus: add it, with the same seed as a fresh draw
    nucleus = s1.load_nucleus(
        source=row["source"],
        cell_type=row["cell_type"],
        marker=row["marker"],
        condition=row["condition"],
        replicate=row["replicate"],
        is_control=bool(row["is_control"]),
        timepoint_h=row["timepoint_h"] if pd.notna(row["timepoint_h"]) else None,
        dose_Gy=row["dose_Gy"] if pd.notna(row["dose_Gy"]) else None,
        nucleus_file=Path(row["nucleus_file"]),
        cluster_file=Path(row["cluster_file"]),
    )
    if existing is None:
        _, dgm_c = s1.scale_c_features(nucleus, seed=nucleus_seed(draw, stem, "scaleC"))
        scale_c_h0, scale_c_h1 = dgm_c["scaleC_h0"], dgm_c["scaleC_h1"]
    else:
        scale_c_h0, scale_c_h1 = existing["scaleC_h0"], existing["scaleC_h1"]
    noise_h0, noise_h1 = EMPTY, EMPTY
    if with_noise:
        _, dgm_n = s1.noise_features(nucleus, seed=nucleus_seed(draw, stem, "noise"))
        noise_h0, noise_h1 = dgm_n["noise_h0"], dgm_n["noise_h1"]
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        scaleB_h0=EMPTY,
        scaleB_h1=EMPTY,
        scaleC_h0=scale_c_h0,
        scaleC_h1=scale_c_h1,
        noise_h0=noise_h0,
        noise_h1=noise_h1,
    )
    tmp.replace(path)
    return {
        "stem": stem,
        "status": "written",
        "subsampled": bool(nucleus.n_localisations > s1.SCALE_C_MAX_PTS),
        "noise_subsampled": bool(with_noise and (nucleus.points["cluster_id"] == -1).sum() > s1.NOISE_MAX_PTS),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-dir", type=Path, default=Path("."))
    ap.add_argument("--draw", type=int, required=True, help="number of the draw; the published diagrams use 42 and 43")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--noise-markers", nargs="*", default=["hahn/yH2AX", "hahn/Mre11"], help="source/marker pairs whose background is drawn")
    ap.add_argument("--trial-fraction", type=float, default=1.0, help="draw only this share of the nuclei (trials)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    manifest = pd.read_csv(args.project_dir / "data/manifest.csv", dtype={"replicate": str})
    out_dir = args.out or args.project_dir / f"diagrams_draw{args.draw}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.trial_fraction < 1.0:
        keep = np.unique(np.linspace(0, len(manifest) - 1, int(len(manifest) * args.trial_fraction)).astype(int))
        manifest = manifest.iloc[keep]
    noise_keys = set(args.noise_markers)
    rows = manifest.to_dict("records")
    flags = [f"{r['source']}/{r['marker']}" in noise_keys for r in rows]
    logger.info(f"draw {args.draw}: {len(rows)} nuclei, background drawn for {sum(flags)}; output {out_dir}")
    started = time.time()
    done = []
    for lo in range(0, len(rows), 200):
        chunk = Parallel(n_jobs=args.n_jobs, backend="loky")(
            delayed(draw_one)(r, args.draw, out_dir, f) for r, f in zip(rows[lo : lo + 200], flags[lo : lo + 200])
        )
        done += chunk
        logger.info(f"  {min(lo + 200, len(rows))}/{len(rows)} nuclei, {time.time() - started:.0f} s")
    written = [d for d in done if d["status"] == "written"]
    summary = {
        "draw": args.draw,
        "caps": {"nuclear_field": s1.SCALE_C_MAX_PTS, "background": s1.NOISE_MAX_PTS},
        "nuclei": len(rows),
        "written_in_this_run": len(written),
        "nuclear_field_subsampled": int(sum(d.get("subsampled", False) for d in written)),
        "background_drawn": int(sum(flags)),
        "background_subsampled": int(sum(d.get("noise_subsampled", False) for d in written)),
        "seconds": round(time.time() - started),
    }
    (out_dir / "draw_manifest.json").write_text(json.dumps(summary, indent=1))
    logger.info(f"draw {args.draw} complete: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
