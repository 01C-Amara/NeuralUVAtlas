"""Download standard test meshes for UV unwrapping evaluation.

Downloads the canonical test meshes used across UV unwrapping papers
(SLIM, OptCuts, BFF, Neural Jacobian Fields, etc.) from verified sources:
- Alec Jacobson's common-3d-test-models (direct OBJ)
- libigl tutorial data (camel, fertility)
- OptCuts benchmark (hand)
- Keenan Crane's model repository (bob — zip extraction)
"""

import io
import os
import urllib.request
import zipfile
from pathlib import Path


# ── Standard UV unwrapping test meshes ──────────────────────────────
# Each entry: (local_name, url, why it's used)
MESHES = {
    # ── From Jacobson's common-3d-test-models (direct raw OBJ) ──
    "spot.obj": (
        "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/spot.obj",
        "Genus-0 with reference texture. The #1 hero mesh in modern geometry processing.",
    ),
    "stanford-bunny.obj": (
        "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/stanford-bunny.obj",
        "Iconic standard. ~35K verts, genus-0 with open boundary.",
    ),
    "armadillo.obj": (
        "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/armadillo.obj",
        "Complex articulated pose, thin features (fingers/toes). ~170K verts.",
    ),
    "nefertiti.obj": (
        "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/nefertiti.obj",
        "Smooth surface with fine detail. Tests distortion on cultural heritage scans.",
    ),
    "max-planck.obj": (
        "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/max-planck.obj",
        "Detailed bust with hair/beard. Tests fine surface detail.",
    ),
    "fandisk.obj": (
        "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/fandisk.obj",
        "CAD model with sharp edges/creases. Tests feature preservation.",
    ),
    "ogre.obj": (
        "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/ogre.obj",
        "Complex character with horns, ears, mouth cavity. Tests topology + features.",
    ),
    "cow.obj": (
        "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/cow.obj",
        "Simple organic shape. Quick sanity check mesh.",
    ),
    "horse.obj": (
        "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/horse.obj",
        "Articulated quadruped with thin limbs. ~100K verts.",
    ),
    "beast.obj": (
        "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/beast.obj",
        "Complex organic shape. Tests general robustness.",
    ),
    "cheburashka.obj": (
        "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/cheburashka.obj",
        "Cartoon character. Moderate complexity, good for quick tests.",
    ),
    "igea.obj": (
        "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/igea.obj",
        "Classical bust scan. Dense mesh for scalability testing.",
    ),
    "rocker-arm.obj": (
        "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/rocker-arm.obj",
        "Mechanical part with sharp features. CAD-style benchmark.",
    ),

    # ── From libigl tutorial data ──
    "camel.obj": (
        "https://raw.githubusercontent.com/libigl/libigl-tutorial-data/master/camel_b.obj",
        "Organic quadruped with thin leg protrusions. Stress test for seam placement.",
    ),

    # ── From OptCuts benchmark (decimated to ~5-10K faces) ──
    "hand.obj": (
        "https://raw.githubusercontent.com/liminchen/OptCuts/master/input/benchmark/hand1.obj",
        "Thin tubular fingers create extreme distortion for conformal maps. Key stress test.",
    ),
}

# Fertility is OFF format — needs conversion
FERTILITY_URL = "https://raw.githubusercontent.com/libigl/libigl-tutorial-data/master/fertility.off"

# Bob requires zip extraction from Crane's repository
BOB_ZIP_URL = "https://www.cs.cmu.edu/~kmcrane/Projects/ModelRepository/bob.zip"


def download_file(url: str, dest: str, verbose: bool = True) -> bool:
    """Download a file from URL to destination path."""
    if os.path.exists(dest):
        if verbose:
            print(f"  [skip] {Path(dest).name} (already exists)")
        return True

    if verbose:
        print(f"  Downloading {Path(dest).name}...")

    try:
        urllib.request.urlretrieve(url, dest)
        size_kb = os.path.getsize(dest) / 1024
        if verbose:
            if size_kb > 1024:
                print(f"    -> {size_kb/1024:.1f} MB")
            else:
                print(f"    -> {size_kb:.0f} KB")
        return True
    except Exception as e:
        print(f"    FAILED: {e}")
        if os.path.exists(dest):
            os.remove(dest)
        return False


def convert_off_to_obj(off_path: str, obj_path: str):
    """Convert OFF format to OBJ format."""
    with open(off_path, "r") as f:
        lines = f.readlines()

    # Skip header
    idx = 0
    while idx < len(lines) and lines[idx].strip() in ("OFF", ""):
        idx += 1

    parts = lines[idx].strip().split()
    n_verts = int(parts[0])
    n_faces = int(parts[1])
    idx += 1

    vertices = []
    for i in range(n_verts):
        coords = lines[idx + i].strip().split()
        vertices.append([float(c) for c in coords[:3]])
    idx += n_verts

    faces = []
    for i in range(n_faces):
        parts = lines[idx + i].strip().split()
        n = int(parts[0])
        face = [int(parts[j + 1]) for j in range(n)]
        faces.append(face)

    with open(obj_path, "w") as f:
        for v in vertices:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for face in faces:
            f.write("f " + " ".join(str(idx + 1) for idx in face) + "\n")

    print(f"    Converted OFF -> OBJ ({n_verts} verts, {n_faces} faces)")


def download_bob_from_zip(output_dir: Path):
    """Download and extract Bob from Keenan Crane's repository."""
    dest = output_dir / "bob.obj"
    if dest.exists():
        print(f"  [skip] bob.obj (already exists)")
        return

    print(f"  Downloading bob.zip (Crane's repo)...")
    try:
        data = urllib.request.urlopen(BOB_ZIP_URL).read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            # Find the OBJ file inside the zip
            obj_files = [n for n in z.namelist() if n.endswith(".obj")]
            if obj_files:
                # Extract the first OBJ found
                with z.open(obj_files[0]) as src, open(str(dest), "wb") as dst:
                    dst.write(src.read())
                size_kb = os.path.getsize(str(dest)) / 1024
                print(f"    -> {size_kb:.0f} KB (extracted from {obj_files[0]})")
            else:
                print(f"    FAILED: No OBJ file found in zip")
    except Exception as e:
        print(f"    FAILED: {e}")


def download_fertility(output_dir: Path):
    """Download Fertility model (OFF format) and convert to OBJ."""
    obj_dest = output_dir / "fertility.obj"
    if obj_dest.exists():
        print(f"  [skip] fertility.obj (already exists)")
        return

    off_dest = output_dir / "fertility.off"
    print(f"  Downloading fertility.off (libigl)...")
    try:
        urllib.request.urlretrieve(FERTILITY_URL, str(off_dest))
        convert_off_to_obj(str(off_dest), str(obj_dest))
        os.remove(str(off_dest))  # Clean up OFF file
    except Exception as e:
        print(f"    FAILED: {e}")


def download_all(output_dir: str = "data/meshes"):
    """Download all standard UV unwrapping test meshes."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Downloading standard UV unwrapping test meshes")
    print("=" * 60)

    # Direct OBJ downloads
    success = 0
    for local_name, (url, description) in MESHES.items():
        dest = str(out / local_name)
        if download_file(url, dest):
            success += 1

    # Special cases
    download_fertility(out)
    download_bob_from_zip(out)

    total = len(list(out.glob("*.obj")))
    print(f"\n{'='*60}")
    print(f"Done! {total} meshes in {out}/")
    print(f"{'='*60}")

    # Print summary
    print(f"\nMesh catalog:")
    for obj_file in sorted(out.glob("*.obj")):
        size_kb = obj_file.stat().st_size / 1024
        name = obj_file.stem
        # Look up description
        key = obj_file.name
        desc = ""
        if key in MESHES:
            desc = MESHES[key][1].split(".")[0]
        elif name == "fertility":
            desc = "HIGH GENUS (g=4). Critical topology test"
        elif name == "bob":
            desc = "Humanoid character from Crane's repo"
        if size_kb > 1024:
            print(f"  {name:20s} {size_kb/1024:6.1f} MB  {desc}")
        else:
            print(f"  {name:20s} {size_kb:6.0f} KB  {desc}")


if __name__ == "__main__":
    download_all()
