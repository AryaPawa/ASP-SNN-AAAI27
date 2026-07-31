"""download_datasets.py - Download and prepare the in-scope datasets.

Ported and scrubbed from the source archive (implementation-plan T26). Covers
the two public datasets whose loaders live in this repository:

    ShapeNetPart : direct download from Stanford, Google Drive mirror fallback
    S3DIS        : Google Drive (OpenPoints preprocessed) or raw + preprocess

ModelNet is acquired separately; see experiments/modelnet/README.md for its
expected `modelnet40_normal_resampled` layout.

Usage:
    python tools/download_datasets.py --all
    python tools/download_datasets.py --shapenet
    python tools/download_datasets.py --s3dis
    python tools/download_datasets.py --s3dis_preprocess /path/to/Stanford3dDataset_v1.2_Aligned_Version
"""

import argparse
import os
import zipfile

DATA_ROOT = "data"

SHAPENET_URL = "https://shapenet.cs.stanford.edu/media/shapenet_part_seg_hdf5_data.zip"
SHAPENET_GDRIVE_ID = "1tEnSGAdgfp-NPVS5y_ALD8eF18bzwhM_"
SHAPENET_DIR = "shapenet_part_seg_hdf5_data"

S3DIS_GDRIVE_ID = "1MX3ZCnwqyRztG1vFRiHkKTz68ZJeHS4Y"


def _download_with_progress(url: str, dest: str, timeout: int = 60):
    import socket
    import urllib.request
    socket.setdefaulttimeout(timeout)
    try:
        from tqdm import tqdm

        class _Hook(tqdm):
            def update_to(self, b=1, bsize=1, tsize=None):
                if tsize is not None:
                    self.total = tsize
                self.update(b * bsize - self.n)

        with _Hook(unit="B", unit_scale=True, miniters=1,
                   desc=os.path.basename(dest)) as t:
            urllib.request.urlretrieve(url, dest, reporthook=t.update_to)
    except ImportError:
        print(f"  Downloading {os.path.basename(dest)} (no progress bar) ...")
        urllib.request.urlretrieve(url, dest)
    finally:
        socket.setdefaulttimeout(None)


def download_shapenet() -> bool:
    out_dir = os.path.join(DATA_ROOT, SHAPENET_DIR)
    sentinel = os.path.join(out_dir, "all_object_categories.txt")
    if os.path.exists(sentinel):
        print(f"[ShapeNet] Already present at {out_dir}")
        return True
    os.makedirs(DATA_ROOT, exist_ok=True)
    zip_path = os.path.join(DATA_ROOT, "shapenet_part_seg_hdf5_data.zip")

    print(f"[ShapeNet] Trying Stanford direct ({SHAPENET_URL}) ...")
    try:
        _download_with_progress(SHAPENET_URL, zip_path, timeout=30)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_ROOT)
        os.remove(zip_path)
        if os.path.exists(sentinel):
            print("[ShapeNet] Done (from Stanford)")
            return True
    except Exception as exc:
        print(f"[ShapeNet] Stanford failed: {exc}")
        if os.path.exists(zip_path):
            os.remove(zip_path)

    print("[ShapeNet] Trying Google Drive mirror via gdown ...")
    try:
        import gdown
        gdown.download(id=SHAPENET_GDRIVE_ID, output=zip_path, quiet=False)
        if os.path.exists(zip_path) and os.path.getsize(zip_path) > 1_000_000:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(DATA_ROOT)
            os.remove(zip_path)
            if os.path.exists(sentinel):
                print("[ShapeNet] Done (from gdown mirror)")
                return True
    except ImportError:
        print("[ShapeNet] gdown not installed (pip install gdown)")
    except Exception as exc:
        print(f"[ShapeNet] gdown failed: {exc}")
        if os.path.exists(zip_path):
            os.remove(zip_path)

    print("\n[ShapeNet] Auto-download failed. Manual options:")
    print("  A. Kaggle: pip install kaggle; kaggle datasets download -d mitkir/shapenet -p data/")
    print("     then: python experiments/shapenetpart/convert_shapenet_raw.py ...")
    print(f"  B. Download {SHAPENET_URL} and place the .zip in {DATA_ROOT}/, then re-run.")
    return False


def download_s3dis() -> bool:
    out_dir = os.path.join(DATA_ROOT, "s3dis")
    sentinel = os.path.join(out_dir, "Area_5")
    if os.path.isdir(sentinel):
        import glob
        if glob.glob(os.path.join(sentinel, "*.npy")):
            print(f"[S3DIS] Already present at {out_dir}")
            return True
    os.makedirs(out_dir, exist_ok=True)

    print("[S3DIS] Downloading preprocessed data via gdown ...")
    try:
        import gdown
        zip_path = os.path.join(DATA_ROOT, "s3dis_processed.zip")
        gdown.download(id=S3DIS_GDRIVE_ID, output=zip_path, quiet=False)
        print("[S3DIS] Extracting (this may take a few minutes) ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)
        os.remove(zip_path)
        found = [d for d in os.listdir(out_dir)
                 if d.startswith("Area_") and os.path.isdir(os.path.join(out_dir, d))]
        if len(found) >= 6:
            print(f"[S3DIS] Done: {len(found)} areas")
            return True
        for item in os.listdir(out_dir):
            sub = os.path.join(out_dir, item)
            if os.path.isdir(sub) and item not in found:
                for child in os.listdir(sub):
                    if child.startswith("Area_"):
                        os.rename(os.path.join(sub, child),
                                  os.path.join(out_dir, child))
                        found.append(child)
        if len(found) >= 6:
            print(f"[S3DIS] Done: {len(found)} areas (relocated)")
            return True
    except ImportError:
        print("[S3DIS] gdown not installed. Install with: pip install gdown")
    except Exception as exc:
        print(f"[S3DIS] gdown failed: {exc}")

    print("\n[S3DIS] Auto-download failed. Manual options:")
    print("  1. pip install gdown; python tools/download_datasets.py --s3dis")
    print("  2. Get Stanford3dDataset_v1.2_Aligned_Version from")
    print("     http://buildingparser.stanford.edu/dataset.html and run")
    print("     python tools/download_datasets.py --s3dis_preprocess /path/to/that")
    return False


def preprocess_s3dis_raw(raw_dir: str):
    # Raw: Stanford3dDataset_v1.2_Aligned_Version/Area_N/room/Annotations/*.txt
    # Output: data/s3dis/Area_N/room.npy -> [N, 7] = x,y,z,r,g,b,label
    import numpy as np
    out_dir = os.path.join(DATA_ROOT, "s3dis")
    os.makedirs(out_dir, exist_ok=True)
    class_map = {name: i for i, name in enumerate([
        "ceiling", "floor", "wall", "beam", "column", "window",
        "door", "table", "chair", "sofa", "bookcase", "board", "clutter",
    ])}
    total = 0
    for area_idx in range(1, 7):
        area = f"Area_{area_idx}"
        area_raw = os.path.join(raw_dir, area)
        area_out = os.path.join(out_dir, area)
        os.makedirs(area_out, exist_ok=True)
        if not os.path.isdir(area_raw):
            print(f"[Preprocess] Skipping {area} (not found)")
            continue
        rooms = sorted(d for d in os.listdir(area_raw)
                       if os.path.isdir(os.path.join(area_raw, d)))
        count = 0
        for room in rooms:
            anno = os.path.join(area_raw, room, "Annotations")
            if not os.path.isdir(anno):
                continue
            room_pts = []
            for f in sorted(os.listdir(anno)):
                if not f.endswith(".txt"):
                    continue
                cls = "_".join(f.split("_")[:-1])
                label = class_map.get(cls, class_map["clutter"])
                try:
                    pts = np.loadtxt(os.path.join(anno, f))
                except Exception:
                    continue
                if pts.ndim == 1:
                    pts = pts.reshape(1, -1)
                if pts.shape[1] < 6:
                    continue
                col = np.full((len(pts), 1), label, dtype=np.float32)
                room_pts.append(np.concatenate(
                    [pts[:, :6].astype(np.float32), col], axis=1))
            if room_pts:
                np.save(os.path.join(area_out, f"{room}.npy"),
                        np.concatenate(room_pts, axis=0))
                count += 1
        total += count
        print(f"[Preprocess] {area}: {count} rooms")
    print(f"[Preprocess] Done: {total} rooms in {out_dir}")


def main():
    p = argparse.ArgumentParser(description="Download in-scope ASP-SNN datasets")
    p.add_argument("--all", action="store_true", help="ShapeNetPart + S3DIS")
    p.add_argument("--shapenet", action="store_true")
    p.add_argument("--s3dis", action="store_true")
    p.add_argument("--s3dis_preprocess", type=str, default=None,
                   help="Preprocess raw Stanford S3DIS from the given directory")
    a = p.parse_args()

    if a.s3dis_preprocess:
        preprocess_s3dis_raw(a.s3dis_preprocess)
        return

    results = {}
    if a.all or a.shapenet:
        results["ShapeNetPart"] = download_shapenet()
    if a.all or a.s3dis:
        results["S3DIS"] = download_s3dis()
    if not (a.all or a.shapenet or a.s3dis):
        p.print_help()
        return

    print("\n" + "=" * 40 + "\n  Download Summary\n" + "=" * 40)
    for name, ok in results.items():
        print(f"  {name:<15} {'READY' if ok else 'NEEDS ATTENTION'}")


if __name__ == "__main__":
    main()
