from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from neural_net import (
    PiecewiseExpertNetwork,
    PiecewiseExpertNetworkHybrid,
    log_space_loss,
)


def load_dataset(h5_path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    with h5py.File(h5_path, "r") as f:
        z = np.asarray(f["inputs/manifold_input"][:], dtype=np.float64)
        T = np.asarray(f["inputs/temperatures"][:], dtype=np.float64).reshape(-1, 1)
        xi = np.asarray(f["outputs/xi"][:], dtype=np.float64)
    x = torch.from_numpy(np.hstack([z, T]))
    y = torch.from_numpy(xi)
    return x, y


def warmup_cosine_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))


def _atomic_torch_save(obj: object, path: Path) -> None:
    tmp = path.parent / f".{path.name}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _to_fp64_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        t = v.detach().cpu()
        out[k] = t.double() if t.is_floating_point() else t.clone()
    return out


def train_surrogate(
    dataset_path: str | Path,
    out_dir: str | Path,
    hidden: int = 256,
    n_layers: int = 4,
    epochs: int = 500,
    batch_size: int = 2048,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    warmup_frac: float = 0.05,
    val_split: float = 0.10,
    grad_clip: float = 1.0,
    eps: float = 1e-14,
    masked_loss: bool = True,
    dtype_str: str = "float32",
    seed: int = 42,
    device_str: str = "auto",
    log_every: int = 25,
    checkpoint_every: int | None = None,
    resume: bool = False,
    init_from: str | Path | None = None,
    compile_step: str = "auto",
) -> dict:
    if resume and init_from is not None:
        raise ValueError("Specify at most one of resume=True or init_from=...")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if checkpoint_every is None:
        checkpoint_every = max(1, log_every)

    ckpt_file = out_path / "checkpoint.pt"
    resume_ckpt: dict | None = None
    init_state: dict[str, torch.Tensor] | None = None

    if resume:
        if ckpt_file.exists():
            resume_ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
            prev_cfg = resume_ckpt.get("config", {})
            if "hidden" in prev_cfg:
                hidden = int(prev_cfg["hidden"])
            if "n_layers" in prev_cfg:
                n_layers = int(prev_cfg["n_layers"])
        elif (out_path / "best_model.pt").exists():
            init_state = torch.load(out_path / "best_model.pt", map_location="cpu", weights_only=False)
    elif init_from is not None:
        loaded = torch.load(init_from, map_location="cpu", weights_only=False)
        if isinstance(loaded, dict) and "model" in loaded and isinstance(loaded["model"], dict):
            init_state = loaded["model"]
        elif isinstance(loaded, dict):
            init_state = loaded
        else:
            raise ValueError(f"Unrecognized checkpoint format in {init_from}")

    torch.manual_seed(seed)
    np.random.seed(seed)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    train_dtype = torch.float64 if dtype_str == "float64" else torch.float32

    x_all, y_all = load_dataset(dataset_path)
    n_total = x_all.shape[0]
    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(seed))
    n_val = max(1, int(round(val_split * n_total)))
    n_train = n_total - n_val
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    x_train64, y_train64 = x_all[train_idx], y_all[train_idx]
    x_val64, y_val64 = x_all[val_idx], y_all[val_idx]

    x_aug_train = PiecewiseExpertNetwork.augment(x_train64)
    x_mean = x_aug_train.mean(dim=0)
    x_std = x_aug_train.std(dim=0).clamp(min=1e-12)

    model = PiecewiseExpertNetwork(
        hidden=hidden,
        n_layers=n_layers,
        x_mean=x_mean,
        x_std=x_std,
    )
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model"])
    elif init_state is not None:
        model.load_state_dict(init_state)

    for expert in model.experts:
        expert.net = expert.net.to(dtype=train_dtype)
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log_path = out_path / "train.log"
    log_mode = "a" if (resume and resume_ckpt is not None and log_path.exists()) else "w"
    log_fh = open(log_path, log_mode, buffering=1)

    def _log(msg: str) -> None:
        print(msg, flush=True)
        log_fh.write(msg + "\n")
        log_fh.flush()

    if resume_ckpt is not None:
        _log(
            f"Resuming PiecewiseExpertNetwork ({n_params:,} params) on {device} "
            f"[experts={dtype_str}] from epoch {resume_ckpt['epoch']}/{epochs} "
            f"(best_val={resume_ckpt['best_val']:.4e} @ epoch {resume_ckpt['best_epoch']})"
        )
    elif init_state is not None:
        src = str(init_from) if init_from is not None else str(out_path / "best_model.pt")
        _log(
            f"Warm-starting PiecewiseExpertNetwork ({n_params:,} params) on {device} "
            f"[experts={dtype_str}] from {src} | train={n_train:,}, val={n_val:,}, epochs={epochs}"
        )
    else:
        _log(
            f"Training PiecewiseExpertNetwork ({n_params:,} params) on {device} "
            f"[experts={dtype_str}] | train={n_train:,}, val={n_val:,}, epochs={epochs}"
        )

    with torch.no_grad():
        def _partition_split(
            x_cpu: torch.Tensor, y_cpu: torch.Tensor, chunk_size: int = 500_000
        ) -> list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]:
            buckets_f: list[list[torch.Tensor]] = [[] for _ in range(model.N_REGIONS)]
            buckets_l: list[list[torch.Tensor]] = [[] for _ in range(model.N_REGIONS)]
            buckets_y: list[list[torch.Tensor]] = [[] for _ in range(model.N_REGIONS)]
            for s in range(0, x_cpu.shape[0], chunk_size):
                xc = x_cpu[s : s + chunk_size].to(device=device, dtype=torch.float64)
                yc = y_cpu[s : s + chunk_size].to(device=device, dtype=torch.float64)
                fc = ((model.augment(xc) - model.x_mean) / model.x_std).to(train_dtype)
                rc, lc = model.route(xc)
                for k in range(model.N_REGIONS):
                    mk = rc == k
                    if bool(mk.any()):
                        buckets_f[k].append(fc[mk])
                        buckets_l[k].append(lc[mk, k])
                        buckets_y[k].append(yc[mk])
            out: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
            for k in range(model.N_REGIONS):
                if buckets_f[k]:
                    out.append((
                        k,
                        torch.cat(buckets_f[k], dim=0).contiguous(),
                        torch.cat(buckets_l[k], dim=0).contiguous(),
                        torch.cat(buckets_y[k], dim=0).contiguous(),
                    ))
            return out

        tr_regions = _partition_split(x_train64, y_train64)
        va_regions = _partition_split(x_val64, y_val64)

    use_fused = device.type == "cuda" and train_dtype == torch.float32
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay, fused=use_fused
    )
    steps_per_epoch = max(1, math.ceil(n_train / batch_size))

    start_epoch = 0
    prev_elapsed = 0.0
    train_hist_list: list[float] = []
    val_hist_list: list[float] = []
    lr_hist_list: list[float] = []
    best_val = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None

    if resume_ckpt is not None:
        start_epoch = int(resume_ckpt["epoch"])
        prev_elapsed = float(resume_ckpt.get("elapsed_s", 0.0))
        train_hist_list = [float(v) for v in resume_ckpt.get("train_hist", [])][:start_epoch]
        val_hist_list = [float(v) for v in resume_ckpt.get("val_hist", [])][:start_epoch]
        lr_hist_list = [float(v) for v in resume_ckpt.get("lr_hist", [])][:start_epoch]
        best_val = float(resume_ckpt.get("best_val", float("inf")))
        best_epoch = int(resume_ckpt.get("best_epoch", -1))
        if "best_state" in resume_ckpt and resume_ckpt["best_state"] is not None:
            best_state = resume_ckpt["best_state"]
        elif (out_path / "best_model.pt").exists():
            best_state = torch.load(out_path / "best_model.pt", map_location="cpu", weights_only=False)
        else:
            best_state = _to_fp64_state_dict(model.state_dict())

    prev_cfg = resume_ckpt.get("config", {}) if resume_ckpt is not None else {}
    same_schedule = (
        resume_ckpt is not None
        and int(prev_cfg.get("epochs", -1)) == int(epochs)
        and int(prev_cfg.get("batch_size", -1)) == int(batch_size)
        and abs(float(prev_cfg.get("lr", -1.0)) - float(lr)) < 1e-15
        and prev_cfg.get("train_dtype") == dtype_str
    )

    if same_schedule:
        total_steps = epochs * steps_per_epoch
        warmup_steps = int(round(warmup_frac * total_steps))
    else:
        rem_epochs = max(1, epochs - start_epoch)
        total_steps = rem_epochs * steps_per_epoch
        warmup_steps = int(round(warmup_frac * total_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: warmup_cosine_factor(s, total_steps, warmup_steps),
    )

    if resume_ckpt is not None and start_epoch < epochs:
        prev_dtype = prev_cfg.get("train_dtype")
        if prev_dtype == dtype_str and resume_ckpt.get("optimizer") is not None:
            try:
                optimizer.load_state_dict(resume_ckpt["optimizer"])
                if not same_schedule:
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr
                        pg["initial_lr"] = lr
            except Exception as exc:
                _log(f"  Note: starting fresh optimizer state ({exc})")
        elif prev_dtype != dtype_str:
            _log(f"  Note: dtype changed ({prev_dtype} -> {dtype_str}); starting fresh optimizer state")

        if same_schedule and resume_ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(resume_ckpt["scheduler"])
            _log("  Restored exact optimizer and LR scheduler state.")
        else:
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lr_lambda=lambda s: warmup_cosine_factor(s, total_steps, warmup_steps),
            )
            _log(
                f"  Using fresh warmup-cosine LR schedule over remaining "
                f"{epochs - start_epoch} epoch(s) (base lr={lr:.2e})."
            )

    tr_bs = [
        max(1, int(round(batch_size * feat_k.shape[0] / max(1, n_train))))
        for _, feat_k, _, _ in tr_regions
    ]

    def _epoch_indices(n_k: int, bs_k: int) -> torch.Tensor:
        need = steps_per_epoch * bs_k
        reps = (need + n_k - 1) // n_k
        if reps == 1:
            return torch.randperm(n_k, device=device)[:need]
        return torch.cat([torch.randperm(n_k, device=device) for _ in range(reps)])[:need]

    def _region_sq_keep(pred_k: torch.Tensor, y_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lp = torch.log10(pred_k.clamp(min=eps))
        lt = torch.log10(y_k.clamp(min=eps))
        sq = (lp - lt) ** 2
        if masked_loss:
            keep = (~((y_k <= eps) & (pred_k <= eps))).to(sq.dtype)
            return (sq * keep).sum(), keep.sum()
        return sq.sum(), torch.tensor(float(sq.numel()), device=sq.device, dtype=sq.dtype)

    active_region_ids = [k for k, _, _, _ in tr_regions]

    def _compute_step_loss(
        feats: list[torch.Tensor],
        lams: list[torch.Tensor],
        ys: list[torch.Tensor],
    ) -> torch.Tensor:
        sq_total = torch.zeros((), device=device, dtype=torch.float64)
        keep_total = torch.zeros((), device=device, dtype=torch.float64)
        for idx_r, k in enumerate(active_region_ids):
            pred_k = model.experts[k](feats[idx_r], lams[idx_r])
            sq_k, keep_k = _region_sq_keep(pred_k, ys[idx_r])
            sq_total = sq_total + sq_k
            keep_total = keep_total + keep_k
        return sq_total / keep_total.clamp(min=1.0)

    use_compile = (
        compile_step == "on"
        or (
            compile_step == "auto"
            and device.type == "cuda"
            and train_dtype == torch.float32
            and n_train >= 50_000
            and len(active_region_ids) == model.N_REGIONS
        )
    )
    step_loss_fn = _compute_step_loss
    if use_compile and hasattr(torch, "compile"):
        try:
            step_loss_fn = torch.compile(_compute_step_loss)
            _log("  Enabled torch.compile on static-shape region training step.")
        except Exception as exc:
            _log(f"  Note: torch.compile disabled ({exc})")

    def _save_checkpoint(completed_epoch: int, elapsed_total: float, save_best: bool) -> None:
        ckpt_cfg = {
            "dataset": str(dataset_path),
            "hidden": int(hidden),
            "n_layers": int(n_layers),
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "warmup_frac": float(warmup_frac),
            "val_split": float(val_split),
            "grad_clip": float(grad_clip),
            "eps": float(eps),
            "masked_loss": bool(masked_loss),
            "train_dtype": dtype_str,
            "seed": int(seed),
        }
        payload = {
            "epoch": int(completed_epoch),
            "model": _to_fp64_state_dict(model.state_dict()),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val": float(best_val),
            "best_epoch": int(best_epoch),
            "train_hist": list(train_hist_list),
            "val_hist": list(val_hist_list),
            "lr_hist": list(lr_hist_list),
            "elapsed_s": float(elapsed_total),
            "config": ckpt_cfg,
        }
        _atomic_torch_save(payload, ckpt_file)
        if save_best and best_state is not None:
            _atomic_torch_save(best_state, out_path / "best_model.pt")
        np.savez(
            out_path / "training_history.npz",
            train_loss=np.asarray(train_hist_list, dtype=np.float64),
            val_loss=np.asarray(val_hist_list, dtype=np.float64),
            lr=np.asarray(lr_hist_list, dtype=np.float64),
        )

    t0 = time.perf_counter()
    if start_epoch >= epochs:
        _log(f"  Checkpoint already reached epoch {start_epoch}/{epochs}; skipping training loop.")

    for epoch in range(start_epoch, epochs):
        model.train()
        orders = [
            _epoch_indices(feat_k.shape[0], bs_k)
            for (_, feat_k, _, _), bs_k in zip(tr_regions, tr_bs)
        ]
        epoch_loss_sum = 0.0
        for step_idx in range(steps_per_epoch):
            optimizer.zero_grad(set_to_none=True)
            batch_f = []
            batch_l = []
            batch_y = []
            for (_, feat_k, lam_k, y_k), bs_k, ord_k in zip(tr_regions, tr_bs, orders):
                sl = ord_k[step_idx * bs_k : (step_idx + 1) * bs_k]
                batch_f.append(feat_k[sl])
                batch_l.append(lam_k[sl])
                batch_y.append(y_k[sl])
            loss = step_loss_fn(batch_f, batch_l, batch_y)
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            epoch_loss_sum += float(loss.detach())
        train_loss = epoch_loss_sum / max(1, steps_per_epoch)

        model.eval()
        with torch.no_grad():
            val_sq = torch.zeros((), device=device, dtype=torch.float64)
            val_keep = torch.zeros((), device=device, dtype=torch.float64)
            val_bs = max(batch_size, 32768)
            for k, feat_k, lam_k, y_k in va_regions:
                for start in range(0, feat_k.shape[0], val_bs):
                    pred_k = model.experts[k](
                        feat_k[start : start + val_bs], lam_k[start : start + val_bs]
                    )
                    sq_k, keep_k = _region_sq_keep(pred_k, y_k[start : start + val_bs])
                    val_sq = val_sq + sq_k
                    val_keep = val_keep + keep_k
            val_loss = float((val_sq / val_keep.clamp(min=1.0)).item())

        cur_lr = float(optimizer.param_groups[0]["lr"])
        train_hist_list.append(train_loss)
        val_hist_list.append(val_loss)
        lr_hist_list.append(cur_lr)

        improved = val_loss < best_val
        if improved:
            best_val = val_loss
            best_epoch = epoch + 1
            best_state = _to_fp64_state_dict(model.state_dict())

        elapsed_run = time.perf_counter() - t0
        elapsed_total = prev_elapsed + elapsed_run
        completed = epoch + 1

        if improved or (completed % checkpoint_every == 0) or (completed == epochs):
            _save_checkpoint(completed, elapsed_total, save_best=improved)

        if (completed % log_every == 0) or (epoch == start_epoch) or (completed == epochs):
            done_this_run = completed - start_epoch
            eta = elapsed_run / max(1, done_this_run) * (epochs - completed)
            _log(
                f"  Epoch {completed:4d}/{epochs} | "
                f"train={train_loss:.4e} | val={val_loss:.4e} | "
                f"lr={cur_lr:.2e} | elapsed={elapsed_total:.1f}s | ETA={eta:.1f}s"
            )

    wall_time = prev_elapsed + (time.perf_counter() - t0)
    train_hist = np.asarray(train_hist_list, dtype=np.float64)
    val_hist = np.asarray(val_hist_list, dtype=np.float64)
    lr_hist = np.asarray(lr_hist_list, dtype=np.float64)

    if best_state is None:
        best_state = _to_fp64_state_dict(model.state_dict())
    model = model.cpu().double().eval()
    model.load_state_dict(best_state)

    ckpt_path = out_path / "best_model.pt"
    _atomic_torch_save(model.state_dict(), ckpt_path)
    np.savez(
        out_path / "training_history.npz",
        train_loss=train_hist,
        val_loss=val_hist,
        lr=lr_hist,
    )

    hybrid = PiecewiseExpertNetworkHybrid.from_full_precision(model)
    scripted = torch.jit.script(hybrid)
    x_check = x_val64[: min(512, n_val)].cpu()
    with torch.no_grad():
        y_eager = hybrid(x_check)
        y_ts = scripted(x_check)
    ts_diff = float((y_eager - y_ts).abs().max().item())
    if not math.isfinite(ts_diff) or ts_diff >= 1e-10:
        raise RuntimeError(f"TorchScript export verification failed: max|diff|={ts_diff:.3e}")
    scripted_path = out_path / "scripted_model.pt"
    scripted.save(str(scripted_path))

    config = {
        "dataset": str(dataset_path),
        "n_total": int(n_total),
        "n_train": int(n_train),
        "n_val": int(n_val),
        "hidden": int(hidden),
        "n_layers": int(n_layers),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "warmup_frac": float(warmup_frac),
        "grad_clip": float(grad_clip),
        "eps": float(eps),
        "masked_loss": bool(masked_loss),
        "train_dtype": dtype_str,
        "seed": int(seed),
        "n_params": int(n_params),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "final_train_loss": float(train_hist[-1]),
        "wall_time_s": float(wall_time),
        "torchscript_max_diff": float(ts_diff),
    }
    with open(out_path / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    _log(
        f"Done in {wall_time:.1f}s | best_val={best_val:.4e} (epoch {best_epoch}) | "
        f"TorchScript max|diff|={ts_diff:.2e} | saved to {out_path}"
    )
    log_fh.close()
    return config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the Si-C-O equilibrium chemistry surrogate.")
    p.add_argument("--dataset", type=str, required=True, help="Path to HDF5 dataset from dataset_factory.py")
    p.add_argument("--out_dir", type=str, default="runs/sic_surrogate", help="Output directory")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_frac", type=float, default=0.05)
    p.add_argument("--val_split", type=float, default=0.10)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eps", type=float, default=1e-14)
    p.add_argument("--unmasked_loss", action="store_true", help="Use unmasked Eq. (15) loss")
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--checkpoint_every", type=int, default=None, help="Save checkpoint.pt every N epochs (default: log_every)")
    p.add_argument("--resume", action="store_true", help="Resume training from <out_dir>/checkpoint.pt (or best_model.pt)")
    p.add_argument("--init_from", type=str, default=None, help="Warm-start weights from an existing best_model.pt or checkpoint.pt")
    p.add_argument("--compile", choices=["auto", "on", "off"], default="auto", help="torch.compile static-shape GPU training step")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_surrogate(
        dataset_path=args.dataset,
        out_dir=args.out_dir,
        hidden=args.hidden,
        n_layers=args.n_layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_frac=args.warmup_frac,
        val_split=args.val_split,
        grad_clip=args.grad_clip,
        eps=args.eps,
        masked_loss=not args.unmasked_loss,
        dtype_str=args.dtype,
        seed=args.seed,
        device_str=args.device,
        log_every=args.log_every,
        checkpoint_every=args.checkpoint_every,
        resume=args.resume,
        init_from=args.init_from,
        compile_step=args.compile,
    )
