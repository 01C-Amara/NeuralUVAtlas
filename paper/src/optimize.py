"""Neural UV optimization pipeline."""

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from tqdm import tqdm

from .energy import (
    compute_alpha,
    precompute_triangle_data,
    total_loss,
)
from .initialization import build_warmup_target
from .mesh_utils import load_mesh, save_uv_to_obj, compute_mesh_stats
from .model import SIREN
from .spectral import build_vertex_features


class UVOptimizer:
    """Run one neural UV solve."""

    def __init__(self, cfg: DictConfig, device: torch.device = None):
        self.cfg = cfg
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.history = []

    def run(self, mesh_path: str = None) -> dict:
        """Optimize a UV map for one mesh."""
        path = mesh_path or self.cfg.mesh.path
        if path is None:
            raise ValueError("No mesh path provided.")

        print(f"Device: {self.device}")
        print(f"Loading mesh: {path}")

        vertices, faces = load_mesh(path, normalize=self.cfg.mesh.normalize)
        stats = compute_mesh_stats(vertices, faces)
        print(f"  Vertices: {stats['num_vertices']}, "
              f"Faces: {stats['num_faces']}, "
              f"Genus: {stats['genus']}")

        print(f"Computing {self.cfg.spectral.k} LBO eigenfunctions...")
        t0 = time.time()
        features, eigenvalues, eigenvectors = build_vertex_features(
            vertices, faces,
            k=self.cfg.spectral.k,
            normalize=self.cfg.spectral.normalize,
            device=self.device,
        )
        spectral_time = time.time() - t0
        print(f"  Spectral preprocessing: {spectral_time:.2f}s")

        tri_data = precompute_triangle_data(vertices, faces, self.device)

        in_features = 3 + self.cfg.spectral.k
        model = SIREN(
            in_features=in_features,
            hidden_dim=self.cfg.model.hidden_dim,
            num_layers=self.cfg.model.num_layers,
            out_features=self.cfg.model.output_dim,
            omega_0=self.cfg.model.omega_0,
        ).to(self.device)
        print(f"  SIREN parameters: {model.count_parameters():,}")

        optimizer = torch.optim.Adam(
            model.parameters(), lr=self.cfg.optimization.lr
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.cfg.optimization.num_iterations,
            eta_min=self.cfg.optimization.lr_min,
        )

        warmup_cfg = self.cfg.get("warmup", {})
        warmup_target_name = warmup_cfg.get("target", "spectral")
        warmup_mode = warmup_cfg.get("mode", "additive")
        warmup_weight = float(warmup_cfg.get("weight", 1.0))
        fit_output_layer = bool(warmup_cfg.get("fit_output_layer", False))
        residual_target = bool(warmup_cfg.get("residual_target", False))
        require_disk = bool(self.cfg.mesh.get("require_disk", True))
        loss_reduction = self.cfg.get("loss", {}).get("reduction", "sum")
        use_stable_energy = bool(self.cfg.get("loss", {}).get("stable", True))
        epsilon_j = float(self.cfg.get("loss", {}).get("epsilon_j", 1e-4))
        reject_flips = bool(self.cfg.optimization.get("reject_flips", False))
        backtrack_factor = float(self.cfg.optimization.get("backtrack_factor", 0.5))
        min_lr = float(self.cfg.optimization.get("min_lr", 1e-8))
        max_grad_norm = self.cfg.optimization.get("max_grad_norm", None)
        early_stop_cfg = self.cfg.optimization.get("early_stop", {})
        early_stop_enabled = bool(early_stop_cfg.get("enabled", False))
        early_stop_monitor = str(early_stop_cfg.get("monitor", "E_SD"))
        early_stop_min_iters = int(early_stop_cfg.get("min_iterations", 1000))
        early_stop_patience = int(early_stop_cfg.get("patience", 500))
        early_stop_rel_delta = float(early_stop_cfg.get("rel_delta", 1e-5))
        early_stop_check_every = int(early_stop_cfg.get("check_every", 50))
        early_stop_require_valid = bool(early_stop_cfg.get("require_valid", True))
        early_stop_best = None
        early_stop_best_iter = 0
        stop_reason = "max_iterations"

        warmup_target_np = build_warmup_target(
            warmup_target_name,
            vertices,
            faces,
            eigenvectors,
            require_disk=require_disk,
        )
        warmup_target = torch.tensor(warmup_target_np, dtype=torch.float32, device=self.device)

        if warmup_mode not in {"additive", "pretrain"}:
            raise ValueError(f"Unknown warm-up mode: {warmup_mode}")
        if fit_output_layer:
            self._fit_output_layer(model, features, warmup_target)
        if residual_target:
            self._zero_output_layer(model)

        N = self.cfg.optimization.num_iterations
        warmup_iters = self.cfg.optimization.warmup_iterations
        self.history = []

        print(
            f"Optimizing for {N} iterations "
            f"(target={warmup_target_name}, mode={warmup_mode}, reduction={loss_reduction})..."
        )
        t0 = time.time()
        phase_time = {"warmup": 0.0, "energy": 0.0, "joint": 0.0}

        pbar = tqdm(range(1, N + 1), desc="Optimizing", ncols=100)
        for iteration in pbar:
            iteration_t0 = time.perf_counter()
            optimizer.zero_grad()

            uv = self._model_uv(model, features, warmup_target, residual_target)
            alpha = compute_alpha(
                iteration, N,
                alpha_0=self.cfg.optimization.alpha_0,
                alpha_min=self.cfg.optimization.alpha_min,
                decay_rate=self.cfg.optimization.alpha_decay_rate,
            )
            loss, metrics = total_loss(
                uv, tri_data, alpha,
                epsilon=self.cfg.optimization.epsilon,
                stable=use_stable_energy,
                epsilon_j=epsilon_j,
                reduction=loss_reduction,
            )

            warmup_loss = self._warmup_loss(
                uv,
                warmup_target,
                iteration,
                warmup_iters,
                warmup_mode,
                warmup_weight,
            )
            in_warmup = warmup_iters > 0 and iteration <= warmup_iters
            if warmup_mode == "pretrain" and in_warmup:
                total = warmup_loss
                phase = "warmup"
            elif warmup_mode == "pretrain":
                total = loss
                phase = "energy"
            else:
                total = loss + warmup_loss
                phase = "joint"

            model_state = optimizer_state = None
            if reject_flips:
                model_state = {
                    name: param.detach().clone()
                    for name, param in model.named_parameters()
                }
                optimizer_state = copy.deepcopy(optimizer.state_dict())

            total.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
            optimizer.step()

            step_rejected = False
            if reject_flips:
                with torch.no_grad():
                    checked_uv = self._model_uv(model, features, warmup_target, residual_target)
                    _, checked_metrics = total_loss(
                        checked_uv,
                        tri_data,
                        alpha,
                        epsilon=self.cfg.optimization.epsilon,
                        stable=use_stable_energy,
                        epsilon_j=epsilon_j,
                        reduction=loss_reduction,
                    )
                if checked_metrics["num_flipped"] > 0:
                    self._restore_model_state(model, model_state)
                    optimizer.load_state_dict(optimizer_state)
                    for group in optimizer.param_groups:
                        group["lr"] = max(group["lr"] * backtrack_factor, min_lr)
                    step_rejected = True
                else:
                    metrics = checked_metrics

            if not step_rejected:
                scheduler.step()

            metrics["warmup_loss"] = warmup_loss.item()
            metrics["total_loss"] = total.item()
            metrics["lr"] = optimizer.param_groups[0]["lr"]
            metrics["iteration"] = iteration
            metrics["phase"] = phase
            metrics["step_rejected"] = step_rejected
            self.history.append(metrics)
            phase_time[phase] += time.perf_counter() - iteration_t0

            if iteration % self.cfg.logging.log_interval == 0:
                pbar.set_postfix({
                    "E_SD": f"{metrics['E_SD']:.2f}",
                    "flip": f"{metrics['pct_flipped']:.1f}%",
                    "det": f"{metrics['min_det_J']:.4f}",
                })

            can_check_early_stop = (
                early_stop_enabled
                and phase != "warmup"
                and iteration % max(early_stop_check_every, 1) == 0
            )
            if can_check_early_stop:
                current = metrics.get(early_stop_monitor)
                valid = (
                    current is not None
                    and np.isfinite(float(current))
                    and (not early_stop_require_valid or metrics.get("num_flipped", 0) == 0)
                )
                if valid:
                    current = float(current)
                    if early_stop_best is None:
                        early_stop_best = current
                        early_stop_best_iter = iteration
                    else:
                        scale = max(abs(early_stop_best), 1.0)
                        rel_improvement = (early_stop_best - current) / scale
                        if rel_improvement > early_stop_rel_delta:
                            early_stop_best = current
                            early_stop_best_iter = iteration
                        elif (
                            iteration >= early_stop_min_iters
                            and iteration - early_stop_best_iter >= early_stop_patience
                        ):
                            stop_reason = (
                                f"early_stop:{early_stop_monitor}, "
                                f"best_iter={early_stop_best_iter}, "
                                f"best={early_stop_best:.6g}"
                            )
                            pbar.set_description("Optimizing (early stop)")
                            break
                elif current is not None and not np.isfinite(float(current)):
                    stop_reason = f"non_finite:{early_stop_monitor}"
                    break

        opt_time = time.time() - t0
        print(f"Optimization complete: {opt_time:.2f}s")
        if stop_reason != "max_iterations":
            print(f"  Stop reason: {stop_reason}")

        with torch.no_grad():
            final_uv = self._model_uv(model, features, warmup_target, residual_target).cpu().numpy()

        final_metrics = self.history[-1]
        print(f"  Final E_SD: {final_metrics['E_SD']:.4f}")
        print(f"  Final min(det(J)): {final_metrics['min_det_J']:.6f}")
        print(f"  Flipped triangles: {final_metrics['num_flipped']} "
              f"({final_metrics['pct_flipped']:.2f}%)")

        result = {
            "uv": final_uv,
            "vertices": vertices,
            "faces": faces,
            "history": self.history,
            "model": model,
            "eigenvalues": eigenvalues,
            "eigenvectors": eigenvectors,
            "warmup_target": warmup_target_np,
            "mesh_stats": stats,
            "warmup": {
                "target": warmup_target_name,
                "mode": warmup_mode,
                "residual_target": residual_target,
            },
            "loss_reduction": loss_reduction,
            "stable_energy": use_stable_energy,
            "epsilon_J": epsilon_j,
            "timing": {
                "spectral": spectral_time,
                "warmup": phase_time["warmup"],
                "energy": phase_time["energy"],
                "joint": phase_time["joint"],
                "optimization": opt_time,
                "total": spectral_time + opt_time,
            },
            "stop_reason": stop_reason,
        }

        if self.cfg.logging.output_dir:
            self._save_results(result, path)

        return result

    def _warmup_loss(
        self,
        uv: torch.Tensor,
        target: torch.Tensor,
        iteration: int,
        warmup_iters: int,
        mode: str,
        weight: float,
    ) -> torch.Tensor:
        """Compute the supervised warm-up loss for the current iteration."""
        if warmup_iters <= 0 or iteration > warmup_iters:
            return torch.tensor(0.0, device=self.device)
        if mode == "additive":
            weight *= 1.0 - (iteration - 1) / max(warmup_iters, 1)
        return weight * ((uv - target) ** 2).mean()

    def _model_uv(
        self,
        model: SIREN,
        features: torch.Tensor,
        target: torch.Tensor,
        residual_target: bool,
    ) -> torch.Tensor:
        """Evaluate either absolute UVs or a residual over the target map."""
        prediction = model(features)
        if residual_target:
            return target + prediction
        return prediction

    def _fit_output_layer(
        self,
        model: SIREN,
        features: torch.Tensor,
        target: torch.Tensor,
    ):
        """Fit the final linear layer to the warm-up target."""
        with torch.no_grad():
            hidden = features
            for layer in model.layers[:-1]:
                hidden = layer(hidden)
            design = torch.cat(
                [hidden, torch.ones((hidden.shape[0], 1), device=hidden.device)],
                dim=1,
            )
            solution = torch.linalg.lstsq(design.cpu(), target.cpu()).solution.to(target.device)
            last = model.layers[-1].linear
            last.weight.copy_(solution[:-1].T)
            last.bias.copy_(solution[-1])

    def _zero_output_layer(self, model: SIREN):
        """Initialize the residual head to zero displacement."""
        with torch.no_grad():
            last = model.layers[-1].linear
            last.weight.zero_()
            last.bias.zero_()

    def _restore_model_state(self, model: SIREN, state: dict[str, torch.Tensor]):
        """Restore parameter tensors after a rejected step."""
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.copy_(state[name])

    def _save_results(self, result: dict, mesh_path: str):
        """Save UV coordinates and metrics to output directory."""
        out_dir = Path(self.cfg.logging.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        mesh_name = Path(mesh_path).stem
        variant = self.cfg.logging.get("variant", None)
        suffix = f"_{variant}" if variant else ""

        obj_path = out_dir / f"{mesh_name}{suffix}_uv.obj"
        save_uv_to_obj(
            str(obj_path),
            result["vertices"],
            result["faces"],
            result["uv"],
        )
        print(f"  Saved: {obj_path}")

        npy_path = out_dir / f"{mesh_name}{suffix}_uv.npy"
        np.save(str(npy_path), result["uv"])

        metrics_path = out_dir / f"{mesh_name}{suffix}_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(result["history"], f, indent=2)
