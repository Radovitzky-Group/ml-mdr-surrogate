from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time
from pathlib import Path

import numpy as np
import torch

from Physics import Physics
from StoichiometricManifold import StoichiometricManifold
from neural_net import (
    PiecewiseExpertNetwork,
    PiecewiseExpertNetworkHybrid,
    log_space_loss,
)

SCALING = 1e4


def load_trained_model(run_dir: str | Path) -> tuple[PiecewiseExpertNetwork, PiecewiseExpertNetworkHybrid, dict]:
    rdir = Path(run_dir)
    with open(rdir / "config.json") as f:
        cfg = json.load(f)
    state = torch.load(rdir / "best_model.pt", map_location="cpu", weights_only=True)
    model = PiecewiseExpertNetwork(hidden=int(cfg["hidden"]), n_layers=int(cfg["n_layers"]))
    model.load_state_dict(state, strict=False)
    model = model.double().eval()
    hybrid = PiecewiseExpertNetworkHybrid.from_full_precision(model)
    return model, hybrid, cfg


def _solve_test_chunk(args_tuple):
    z_chunk, T_chunk = args_tuple
    sm = StoichiometricManifold(verbose=False)
    physics = Physics(sm.A, sm.ii, report=0, max_iter=10_000, max_steps=10_000)
    n_local = len(T_chunk)
    n_truth = np.zeros((n_local, 5), dtype=np.float64)
    ok = np.ones(n_local, dtype=bool)
    for i in range(n_local):
        try:
            n_init = sm.z2n(z_chunk[i]) * SCALING
            n_truth[i] = physics.compute_equilibrium(n_init, float(T_chunk[i])) / SCALING
        except Exception:
            ok[i] = False
    return z_chunk[ok], T_chunk[ok], n_truth[ok]


def sample_uniform_test(n_test: int, seed: int = 12345, workers: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    eps = 1e-6
    z = rng.uniform(eps, 1.0 - eps, size=(n_test, 2))
    T = rng.uniform(1200.0, 2200.0, size=(n_test,))
    if workers <= 1 or n_test < 500:
        return _solve_test_chunk((z, T))
    splits = np.array_split(np.arange(n_test), max(workers * 4, 1))
    tasks = [(z[idx], T[idx]) for idx in splits if len(idx) > 0]
    zs, Ts, ns = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for zc, Tc, nc in ex.map(_solve_test_chunk, tasks):
            zs.append(zc)
            Ts.append(Tc)
            ns.append(nc)
    return np.concatenate(zs, axis=0), np.concatenate(Ts, axis=0), np.concatenate(ns, axis=0)


def _stage_stats(name: str, n_pred: np.ndarray, n_truth: np.ndarray, b_hat: np.ndarray, A: np.ndarray) -> dict:
    abs_err = np.abs(n_pred - n_truth)
    linf = abs_err.max(axis=1)
    l2 = np.linalg.norm(n_pred - n_truth, axis=1)
    elem_res = np.linalg.norm(n_pred @ A.T - b_hat, axis=1)
    neg_frac = float((n_pred.min(axis=1) < -1e-12).mean())
    stats = {
        "stage": name,
        "linf_mean": float(linf.mean()),
        "linf_p99": float(np.percentile(linf, 99)),
        "linf_max": float(linf.max()),
        "l2_mean": float(l2.mean()),
        "l2_p99": float(np.percentile(l2, 99)),
        "l2_max": float(l2.max()),
        "elem_res_max": float(elem_res.max()),
        "min_species": float(n_pred.min()),
        "neg_below_1e-12_frac": neg_frac,
    }
    print(
        f"  [{name:11s}] Linf p99={stats['linf_p99']:.3e}, max={stats['linf_max']:.3e} | "
        f"L2 p99={stats['l2_p99']:.3e} | elem_max={stats['elem_res_max']:.2e} | "
        f"min_n={stats['min_species']:.2e} | neg_frac={100*neg_frac:.2f}%"
    )
    return stats


def evaluate_run(
    run_dir: str | Path,
    n_test: int = 5000,
    seed: int = 12345,
    benchmark: bool = False,
    workers: int = 1,
) -> dict:
    model, hybrid, cfg = load_trained_model(run_dir)
    sm = StoichiometricManifold(verbose=False)

    print(f"Generating {n_test:,} unseen uniform test equilibria via Cantera VCS (workers={workers})...", flush=True)
    t_gem0 = time.perf_counter()
    z, T, n_truth = sample_uniform_test(n_test=n_test, seed=seed, workers=workers)
    t_gem = time.perf_counter() - t_gem0
    n_valid = len(T)
    print(f"  Solved {n_valid:,}/{n_test:,} states in {t_gem:.2f}s ({t_gem/max(1,n_valid)*1e3:.3f} ms/state wall)", flush=True)
    t_ser0 = time.perf_counter()
    _ = _solve_test_chunk((z[:200], T[:200]))
    serial_per_state_s = (time.perf_counter() - t_ser0) / float(min(200, n_valid))

    eval_bs = 65536
    b_np = sm.z2b(z)
    n_raw = np.empty((n_valid, 5), dtype=np.float64)
    n_face = np.empty((n_valid, 5), dtype=np.float64)
    n_proj = np.empty((n_valid, 5), dtype=np.float64)
    xi_raw_np = np.empty((n_valid, 2), dtype=np.float64)
    xi_truth_np = sm.n2xi(n_truth)
    region_np = np.empty(n_valid, dtype=np.int64)
    per_state_log_loss = np.empty(n_valid, dtype=np.float64)
    per_state_active = np.empty(n_valid, dtype=bool)
    proj_moved_count = 0
    loss_sq_sum = 0.0
    loss_active_sum = 0

    eval_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hybrid_dev = hybrid.to(eval_device).eval()

    with torch.no_grad():
        for start in range(0, n_valid, eval_bs):
            end = min(start + eval_bs, n_valid)
            x_c = torch.from_numpy(np.hstack([z[start:end], T[start:end, None]])).to(eval_device, dtype=torch.float64)
            b_c = hybrid_dev.z_to_b(x_c[:, :2])
            xi_r, reg_c = hybrid_dev._xi_and_region(x_c)
            xi_f = hybrid_dev.face_xi(b_c, xi_r, reg_c)
            xi_p = hybrid_dev.feasible_xi(b_c, xi_f)

            n_raw[start:end] = hybrid_dev.xi_to_n(b_c, xi_r).cpu().numpy()
            n_face[start:end] = hybrid_dev.xi_to_n(b_c, xi_f).cpu().numpy()
            n_proj[start:end] = hybrid_dev.xi_to_n(b_c, xi_p).clamp(min=0.0).cpu().numpy()
            xi_raw_np[start:end] = xi_r.cpu().numpy()
            region_np[start:end] = reg_c.cpu().numpy()
            proj_moved_count += int((torch.linalg.norm(xi_p - xi_f, dim=1) > 1e-15).sum().item())

            xi_tr_c = torch.from_numpy(xi_truth_np[start:end]).to(eval_device, dtype=torch.float64)
            lp = torch.log10(xi_r.clamp(min=1e-14))
            lt = torch.log10(xi_tr_c.clamp(min=1e-14))
            active = (xi_r > 1e-14) | (xi_tr_c > 1e-14)
            sq = torch.where(active, (lp - lt) ** 2, torch.zeros_like(lp))
            loss_sq_sum += float(sq.sum().item())
            loss_active_sum += int(active.sum().item())
            per_state_log_loss[start:end] = (sq.sum(dim=1) / active.sum(dim=1).clamp(min=1)).cpu().numpy()
            per_state_active[start:end] = active.any(dim=1).cpu().numpy()

    hybrid = hybrid_dev.to("cpu").eval()
    raw_log_loss = loss_sq_sum / max(1, loss_active_sum)
    proj_moved = proj_moved_count / max(1, n_valid)
    x_t = torch.from_numpy(np.hstack([z[: min(65536, n_valid)], T[: min(65536, n_valid), None]])).double()

    print("\nThree-stage accuracy & feasibility breakdown (hybrid FP32 experts + FP64 decoding):")
    s_raw = _stage_stats("raw", n_raw, n_truth, b_np, sm.A)
    s_face = _stage_stats("face_xi", n_face, n_truth, b_np, sm.A)
    s_proj = _stage_stats("projected", n_proj, n_truth, b_np, sm.A)

    trace_mask = (n_truth > 1e-14) & (n_truth <= 1e-6)
    if trace_mask.any():
        trace_dex = np.abs(
            np.log10(np.maximum(n_proj[trace_mask], 1e-14))
            - np.log10(np.maximum(n_truth[trace_mask], 1e-14))
        )
        trace_p99 = float(np.percentile(trace_dex, 99))
    else:
        trace_p99 = float("nan")

    print(
        f"\n  Raw masked log10 loss = {raw_log_loss:.4e} | "
        f"Projection modified {100*proj_moved:.2f}% of states | "
        f"Trace p99 = {trace_p99:.3f} dex"
    )

    with torch.no_grad():
        n1 = torch.from_numpy(np.array([sm.z2n(zi) for zi in z[:256]])).double()
        n2 = torch.from_numpy(n_truth[:256]).double()
        T_sub = torch.from_numpy(T[:256]).double()
        out1 = hybrid.predict_from_species(n1, T_sub)
        out2 = hybrid.predict_from_species(n2, T_sub)
        invar_diff = float((out1 - out2).abs().max().item())

        scale = 37.5
        out_scaled = hybrid.predict_from_species(scale * n1, T_sub)
        scale_diff = float((out_scaled / scale - out1).abs().max().item())
    print(f"  Manifold invariance max|diff| = {invar_diff:.2e} | Scaling invariance max|diff| = {scale_diff:.2e}")

    summary = {
        "n_valid": int(n_valid),
        "raw_masked_log_loss": raw_log_loss,
        "projection_moved_frac": proj_moved,
        "trace_p99_dex": trace_p99,
        "invariance_max_diff": invar_diff,
        "scaling_max_diff": scale_diff,
        "stages": {"raw": s_raw, "face_xi": s_face, "projected": s_proj},
    }

    if benchmark:
        scripted_path = Path(run_dir) / "scripted_model.pt"
        ts_mod = torch.jit.load(str(scripted_path)) if scripted_path.exists() else torch.jit.script(hybrid)
        batch_sizes = [1, 4, 16, 64, 256, 1024, 4096, 8192, 16384, 65536]
        gem_per_state_s = serial_per_state_s
        has_cuda = torch.cuda.is_available()
        ts_cpu = ts_mod.to("cpu").eval()
        ts_gpu = torch.jit.load(str(scripted_path)).to("cuda").eval() if (has_cuda and scripted_path.exists()) else (
            torch.jit.script(hybrid).to("cuda").eval() if has_cuda else None
        )

        rows = []
        for bs in batch_sizes:
            reps = (bs // n_valid) + 1
            xb_cpu = x_t.repeat(reps, 1)[:bs].contiguous()
            n_iter = 10 if bs <= 8192 else 5
            with torch.no_grad():
                for _ in range(2):
                    _ = ts_cpu(xb_cpu)
                times_cpu = []
                for _ in range(n_iter):
                    t0 = time.perf_counter()
                    _ = ts_cpu(xb_cpu)
                    times_cpu.append(time.perf_counter() - t0)
                t_cpu = float(np.median(times_cpu))

                if ts_gpu is not None:
                    xb_gpu = xb_cpu.to("cuda")
                    for _ in range(3):
                        _ = ts_gpu(xb_gpu)
                    torch.cuda.synchronize()
                    times_gpu = []
                    for _ in range(n_iter):
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        _ = ts_gpu(xb_gpu)
                        torch.cuda.synchronize()
                        times_gpu.append(time.perf_counter() - t0)
                    t_gpu = float(np.median(times_gpu))
                else:
                    t_gpu = float("nan")
            t_cantera = gem_per_state_s * bs
            rows.append((bs, t_cpu, t_gpu, t_cantera))

        csv_path = Path(run_dir) / "speed_comparison.csv"
        with open(csv_path, "w") as f:
            f.write("nodes,torch_cpu,torch_cuda,cantera\n")
            for bs, t_cpu, t_gpu, t_cantera in rows:
                gpu_str = "" if np.isnan(t_gpu) else f"{t_gpu:.9e}"
                f.write(f"{bs},{t_cpu:.9e},{gpu_str},{t_cantera:.9e}\n")

        r8192 = next(r for r in rows if r[0] == 8192)
        bench = {
            "batch_size": 8192,
            "cantera_serial_cpu_ms": r8192[3] * 1e3,
            "surrogate_cpu_ms": r8192[1] * 1e3,
            "cpu_speedup": r8192[3] / r8192[1],
            "csv_path": str(csv_path),
        }
        if has_cuda:
            bench["surrogate_gpu_ms"] = r8192[2] * 1e3
            bench["gpu_speedup"] = r8192[3] / r8192[2]
            print(
                f"\nBenchmark (batch=8192): Cantera CPU={bench['cantera_serial_cpu_ms']:.1f} ms | "
                f"Surrogate CPU={bench['surrogate_cpu_ms']:.2f} ms ({bench['cpu_speedup']:.1f}x) | "
                f"Surrogate GPU={bench['surrogate_gpu_ms']:.2f} ms ({bench['gpu_speedup']:.1f}x)"
            )
        else:
            print(
                f"\nBenchmark (batch=8192): Cantera CPU={bench['cantera_serial_cpu_ms']:.1f} ms | "
                f"Surrogate CPU={bench['surrogate_cpu_ms']:.2f} ms ({bench['cpu_speedup']:.1f}x)"
            )
        print(f"  Saved batch-size sweep to {csv_path}")
        summary["benchmark"] = bench

    rdir = Path(run_dir)
    eval_npz = rdir / "eval_results.npz"
    np.savez(
        eval_npz,
        z=z,
        T=T,
        region=region_np,
        b_hat=b_np,
        n_truth=n_truth,
        n_raw=n_raw,
        n_face=n_face,
        n_proj=n_proj,
        xi_raw=xi_raw_np,
        xi_truth=xi_truth_np,
        per_state_log_loss=per_state_log_loss,
        per_state_active=per_state_active,
    )
    with open(rdir / "eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved evaluation arrays to {eval_npz}")

    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate trained Si-C-O equilibrium surrogate.")
    p.add_argument("--run_dir", type=str, required=True, help="Directory with config.json and best_model.pt")
    p.add_argument("--n_test", type=int, default=5000, help="Number of unseen uniform test states")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--workers", type=int, default=1, help="Parallel CPU workers for Cantera test-set generation")
    p.add_argument("--benchmark", action="store_true", help="Benchmark batched CPU/GPU throughput vs. Cantera")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_run(args.run_dir, n_test=args.n_test, seed=args.seed, benchmark=args.benchmark, workers=args.workers)
