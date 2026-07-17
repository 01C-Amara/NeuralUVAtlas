"""Matched per-vertex UV optimization control for the paper experiments."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from omegaconf import DictConfig
from tqdm import tqdm

from .energy import compute_alpha, precompute_triangle_data, total_loss
from .initialization import tutte_initialization, validate_disk_topology
from .mesh_utils import compute_mesh_stats, load_mesh


class DirectUVOptimizer:
    """Optimize per-vertex UVs under the reported neural solver protocol."""

    def __init__(self, cfg: DictConfig, device: torch.device | None = None):
        self.cfg = cfg
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.history: list[dict] = []

    def run(self, mesh_path: str | None = None) -> dict:
        """Run the matched direct-UV control on one supplied chart input."""
        path = mesh_path or self.cfg.mesh.path
        if path is None:
            raise ValueError("No mesh path provided.")

        total_started = time.perf_counter()
        vertices, faces = load_mesh(path, normalize=self.cfg.mesh.normalize)
        stats = compute_mesh_stats(vertices, faces)

        initialization_started = time.perf_counter()
        if bool(self.cfg.mesh.get("require_disk", True)):
            validate_disk_topology(faces)
        target_np = tutte_initialization(vertices, faces)
        tri_data = precompute_triangle_data(vertices, faces, self.device)
        target = torch.tensor(target_np, dtype=torch.float32, device=self.device)
        uv = target.detach().clone().requires_grad_(True)
        initialization_seconds = time.perf_counter() - initialization_started

        optimizer = torch.optim.Adam([uv], lr=float(self.cfg.optimization.lr))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(self.cfg.optimization.num_iterations),
            eta_min=float(self.cfg.optimization.lr_min),
        )

        N = int(self.cfg.optimization.num_iterations)
        warmup_iters = int(self.cfg.optimization.warmup_iterations)
        warmup_cfg = self.cfg.get("warmup", {})
        warmup_mode = str(warmup_cfg.get("mode", "pretrain"))
        warmup_weight = float(warmup_cfg.get("weight", 1.0))
        if str(warmup_cfg.get("target", "tutte")) != "tutte":
            raise ValueError("Matched direct-UV control requires a Tutte target.")
        if warmup_mode not in {"additive", "pretrain"}:
            raise ValueError(f"Unknown warm-up mode: {warmup_mode}")

        loss_cfg = self.cfg.get("loss", {})
        loss_reduction = str(loss_cfg.get("reduction", "sum"))
        use_stable_energy = bool(loss_cfg.get("stable", True))
        epsilon_j = float(loss_cfg.get("epsilon_j", 1e-4))
        reject_flips = bool(self.cfg.optimization.get("reject_flips", False))
        backtrack_factor = float(self.cfg.optimization.get("backtrack_factor", 0.5))
        min_lr = float(self.cfg.optimization.get("min_lr", 1e-8))
        max_grad_norm = self.cfg.optimization.get("max_grad_norm", None)

        early_cfg = self.cfg.optimization.get("early_stop", {})
        early_enabled = bool(early_cfg.get("enabled", False))
        early_monitor = str(early_cfg.get("monitor", "E_SD"))
        early_min_iters = int(early_cfg.get("min_iterations", 1000))
        early_patience = int(early_cfg.get("patience", 500))
        early_rel_delta = float(early_cfg.get("rel_delta", 1e-5))
        early_check_every = int(early_cfg.get("check_every", 50))
        early_require_valid = bool(early_cfg.get("require_valid", True))
        early_best: float | None = None
        early_best_iter = 0
        stop_reason = "max_iterations"

        self.history = []
        phase_seconds = {"warmup": 0.0, "energy": 0.0, "joint": 0.0}
        optimization_started = time.perf_counter()
        pbar = tqdm(range(1, N + 1), desc="Direct UV", ncols=100)

        for iteration in pbar:
            iteration_started = time.perf_counter()
            optimizer.zero_grad()
            alpha = compute_alpha(
                iteration,
                N,
                alpha_0=float(self.cfg.optimization.alpha_0),
                alpha_min=float(self.cfg.optimization.alpha_min),
                decay_rate=float(self.cfg.optimization.alpha_decay_rate),
            )
            loss, metrics = total_loss(
                uv,
                tri_data,
                alpha,
                epsilon=float(self.cfg.optimization.epsilon),
                stable=use_stable_energy,
                epsilon_j=epsilon_j,
                reduction=loss_reduction,
            )
            in_warmup = warmup_iters > 0 and iteration <= warmup_iters
            if in_warmup:
                warmup_loss = warmup_weight * ((uv - target) ** 2).mean()
            else:
                warmup_loss = torch.zeros((), device=self.device)
            if warmup_mode == "pretrain" and in_warmup:
                total = warmup_loss
                phase = "warmup"
            elif warmup_mode == "pretrain":
                total = loss
                phase = "energy"
            else:
                if in_warmup:
                    anneal = 1.0 - (iteration - 1) / max(warmup_iters, 1)
                    warmup_loss = anneal * warmup_loss
                else:
                    warmup_loss = torch.zeros((), device=self.device)
                total = loss + warmup_loss
                phase = "joint"

            uv_state = optimizer_state = None
            if reject_flips:
                uv_state = uv.detach().clone()
                optimizer_state = copy.deepcopy(optimizer.state_dict())

            total.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_([uv], float(max_grad_norm))
            optimizer.step()

            step_rejected = False
            if reject_flips:
                with torch.no_grad():
                    _, checked_metrics = total_loss(
                        uv,
                        tri_data,
                        alpha,
                        epsilon=float(self.cfg.optimization.epsilon),
                        stable=use_stable_energy,
                        epsilon_j=epsilon_j,
                        reduction=loss_reduction,
                    )
                if checked_metrics["num_flipped"] > 0:
                    with torch.no_grad():
                        uv.copy_(uv_state)
                    optimizer.load_state_dict(optimizer_state)
                    for group in optimizer.param_groups:
                        group["lr"] = max(group["lr"] * backtrack_factor, min_lr)
                    step_rejected = True
                else:
                    metrics = checked_metrics

            if not step_rejected:
                scheduler.step()

            metrics["warmup_loss"] = float(warmup_loss.detach().item())
            metrics["total_loss"] = float(total.detach().item())
            metrics["lr"] = float(optimizer.param_groups[0]["lr"])
            metrics["iteration"] = iteration
            metrics["phase"] = phase
            metrics["step_rejected"] = bool(step_rejected)
            self.history.append(metrics)
            phase_seconds[phase] += time.perf_counter() - iteration_started

            if iteration % int(self.cfg.logging.log_interval) == 0:
                pbar.set_postfix(
                    E_SD=f"{metrics['E_SD']:.2f}",
                    flip=f"{metrics['pct_flipped']:.1f}%",
                    det=f"{metrics['min_det_J']:.4f}",
                )

            can_check = (
                early_enabled
                and phase != "warmup"
                and iteration % max(early_check_every, 1) == 0
            )
            if can_check:
                current = metrics.get(early_monitor)
                valid = (
                    current is not None
                    and np.isfinite(float(current))
                    and (not early_require_valid or metrics.get("num_flipped", 0) == 0)
                )
                if valid:
                    current = float(current)
                    if early_best is None:
                        early_best = current
                        early_best_iter = iteration
                    else:
                        scale = max(abs(early_best), 1.0)
                        improvement = (early_best - current) / scale
                        if improvement > early_rel_delta:
                            early_best = current
                            early_best_iter = iteration
                        elif (
                            iteration >= early_min_iters
                            and iteration - early_best_iter >= early_patience
                        ):
                            stop_reason = (
                                f"early_stop:{early_monitor}, "
                                f"best_iter={early_best_iter}, best={early_best:.6g}"
                            )
                            break
                elif current is not None and not np.isfinite(float(current)):
                    stop_reason = f"non_finite:{early_monitor}"
                    break

        optimization_seconds = time.perf_counter() - optimization_started
        final_uv = uv.detach().cpu().numpy()
        accepted_steps = sum(not row["step_rejected"] for row in self.history)
        rejected_steps = sum(row["step_rejected"] for row in self.history)

        return {
            "method": "direct",
            "uv": final_uv,
            "initial_uv": target_np.copy(),
            "vertices": vertices,
            "faces": faces,
            "history": self.history,
            "warmup_target": target_np,
            "mesh_stats": stats,
            "loss_reduction": loss_reduction,
            "stable_energy": use_stable_energy,
            "epsilon_J": epsilon_j,
            "accepted_steps": int(accepted_steps),
            "rejected_steps": int(rejected_steps),
            "final_iteration": int(self.history[-1]["iteration"]),
            "stop_reason": stop_reason,
            "timing": {
                "initialization": initialization_seconds,
                "warmup": phase_seconds["warmup"],
                "energy": phase_seconds["energy"],
                "joint": phase_seconds["joint"],
                "optimization": optimization_seconds,
                "total": time.perf_counter() - total_started,
            },
        }
