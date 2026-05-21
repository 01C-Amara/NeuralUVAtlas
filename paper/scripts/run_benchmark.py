"""Run benchmark evaluation across all test meshes.

Evaluates the neural UV reparameterization and baselines on all
meshes in data/meshes/ and generates a summary table + figures.
"""

import json
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.optimize import UVOptimizer
from src.evaluate import compute_metrics, run_all_baselines, format_results_table
from src.visualize import generate_all_figures


def main():
    mesh_dir = Path("data/meshes")
    output_dir = Path("experiments/outputs")
    figure_dir = Path("figures/benchmark")

    if not mesh_dir.exists():
        print(f"Mesh directory not found: {mesh_dir}")
        print("Run 'python scripts/download_meshes.py' first.")
        return

    meshes = sorted(mesh_dir.glob("*.obj"))
    if not meshes:
        print(f"No OBJ files found in {mesh_dir}")
        return

    print(f"Found {len(meshes)} meshes in {mesh_dir}")

    cfg = OmegaConf.load("configs/default.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_results = {}

    for mesh_path in meshes:
        print(f"\n{'='*60}")
        print(f"Processing: {mesh_path.name}")
        print(f"{'='*60}")

        cfg.mesh.path = str(mesh_path)
        cfg.logging.output_dir = str(output_dir / mesh_path.stem)

        try:
            optimizer = UVOptimizer(cfg, device)
            result = optimizer.run()

            metrics = compute_metrics(
                result["uv"], result["vertices"], result["faces"]
            )
            metrics["runtime"] = result["timing"]["total"]

            # Generate per-mesh figures
            mesh_fig_dir = figure_dir / mesh_path.stem
            generate_all_figures(result, output_dir=str(mesh_fig_dir), show=False)

            # Run baselines
            try:
                baselines = run_all_baselines(result["vertices"], result["faces"])
            except Exception:
                baselines = {}

            all_results[mesh_path.stem] = {
                "ours": metrics,
                "baselines": baselines,
                "mesh_stats": result["mesh_stats"],
            }

        except Exception as e:
            print(f"  FAILED: {e}")
            all_results[mesh_path.stem] = {"error": str(e)}

    # Save aggregate results
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "benchmark_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    # Print summary table
    print(f"\n{'='*60}")
    print("BENCHMARK SUMMARY")
    print(f"{'='*60}")
    for mesh_name, res in all_results.items():
        if "error" in res:
            print(f"\n{mesh_name}: FAILED ({res['error']})")
        else:
            m = res["ours"]
            print(f"\n{mesh_name}:")
            print(f"  E_SD={m['E_SD']:.4f}  Conf={m['conformal_distortion']:.4f}  "
                  f"Flip={m['pct_flipped']:.1f}%  Time={m['runtime']:.1f}s")


if __name__ == "__main__":
    main()
