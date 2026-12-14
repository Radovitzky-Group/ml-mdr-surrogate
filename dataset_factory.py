import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import qmc

from Physics import Physics
from StoichiometricManifold import StoichiometricManifold
from invariant_gas import ApexTable, Z_CO, Z_SiC, Z_O2, Z_SiO, Z_SiO2

N_SAMPLES = int(1e6)
OUTPUT_FILE = 'equilibrium_dataset.h5'
SEED = 42
DATATYPE = 'f8'
SCALING = 1e4
GATE_TOL = 1e-9

UNIFORM_FRAC  = 0.20
REGION_FRAC   = 0.30
BOUNDARY_FRAC = 0.30
TAIL_FRAC     = 0.10
EDGE_FRAC     = 0.10

BOUNDARY_WIDTH = 0.02
EDGE_WIDTH     = 0.02
T_MIN_LABEL    = 1e-6
AREA_MIN       = 1e-4

MAX_ITER = int(1e4)

T_bounds = (1200, 2200)

T_STRATA = ((0.40, 1200.0, 2200.0),
            (0.20, 1850.0, 2200.0),
            (0.10, 2040.0, 2130.0))

T_FOLD_FRAC  = 0.30
T_FOLD_U_MIN = 1.0e-3
T_FOLD_U_MAX = 0.3459

_MANIFOLD = None
_APEX = None


def _get_manifold():
    global _MANIFOLD
    if _MANIFOLD is None:
        _MANIFOLD = StoichiometricManifold()
    return _MANIFOLD


def _get_apex():
    global _APEX
    if _APEX is None:
        _APEX = ApexTable()
    return _APEX


def _get_mpi(force_mpi: bool = False):
    mpi_env_vars = (
        "OMPI_COMM_WORLD_SIZE",
        "PMI_SIZE",
        "PMIX_RANK",
        "SLURM_NTASKS",
        "MV2_COMM_WORLD_SIZE",
    )
    if not force_mpi and not any(v in os.environ for v in mpi_env_vars):
        return None, 0, 1
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        return comm, comm.Get_rank(), comm.Get_size()
    except ImportError:
        return None, 0, 1


def sample_temperatures(rng, n):
    if n <= 0:
        return np.empty(0)
    apex = _get_apex()
    w = np.array([s[0] for s in T_STRATA] + [T_FOLD_FRAC], dtype=float)
    which = rng.choice(len(w), size=n, p=w / w.sum())
    T = np.empty(n, dtype=float)
    for i, (_, lo, hi) in enumerate(T_STRATA):
        m = which == i
        if m.any():
            T[m] = lo + (hi - lo) * rng.random(int(m.sum()))
    m = which == len(T_STRATA)
    if m.any():
        u = T_FOLD_U_MIN + (T_FOLD_U_MAX - T_FOLD_U_MIN) * rng.random(int(m.sum()))
        T[m] = apex.theta_tilde * (1.0 - u * u)
    return np.clip(T, T_bounds[0], T_bounds[1])


def _candidate_triangles(g, h):
    n = len(g)
    const = lambda v: np.broadcast_to(np.asarray(v, float), (n, 2))
    tris = [
        (const(Z_CO),  const(Z_O2),  const(Z_SiO2)),
        (g,            const(Z_SiC), const(Z_SiO2)),
        (h,            const(Z_SiC), const(Z_SiO2)),
        (const(Z_CO),  g,            const(Z_SiO2)),
        (h,            const(Z_SiO), const(Z_SiO2)),
        (const(Z_CO),  const(Z_SiC), g),
        (h,            const(Z_SiC), const(Z_SiO)),
    ]
    V = np.stack([np.stack(t, axis=1) for t in tris], axis=1)
    owner = np.array([0, 1, 2, 3, 3, 4, 4])
    return V, owner


def _areas(V):
    a, b, c = V[..., 0, :], V[..., 1, :], V[..., 2, :]
    return 0.5 * np.abs((b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1])
                        - (c[..., 0] - a[..., 0]) * (b[..., 1] - a[..., 1]))


def _pick(rng, p):
    c = np.cumsum(p, axis=1)
    r = rng.random(len(p)) * c[:, -1]
    return (r[:, None] > c).sum(axis=1).clip(0, p.shape[1] - 1)


def _open_unit(rng, n):
    eps = np.finfo(float).eps
    return np.clip(rng.random(n), eps, 1.0 - eps)


def _uniform_in_triangle(rng, V):
    r1 = np.sqrt(_open_unit(rng, len(V)))[:, None]
    r2 = _open_unit(rng, len(V))[:, None]
    return ((1.0 - r1) * V[:, 0] + r1 * (1.0 - r2) * V[:, 1] + r1 * r2 * V[:, 2])


def sample_region_balanced(rng, n, area_floor=1e-4):
    T = sample_temperatures(rng, n)
    g, h, has_tri = _get_apex()(T)
    V, owner = _candidate_triangles(g, h)
    at = _areas(V)
    ak = np.zeros((n, 5))
    np.add.at(ak.T, owner, at.T)
    live = ak > area_floor
    live[:, 1] &= has_tri
    live[:, 2] &= has_tri
    wk = np.sqrt(ak) * live
    pt = wk[:, owner] * at / np.maximum(ak[:, owner], 1e-300)
    j = _pick(rng, pt)
    return _uniform_in_triangle(rng, V[np.arange(n), j]), T


def _candidate_segments(g, h, has_tri):
    n = len(g)
    const = lambda v: np.broadcast_to(np.asarray(v, float), (n, 2))
    segs = [
        (const(Z_CO),  const(Z_SiO2)),
        (const(Z_SiC), const(Z_SiO2)),
        (g, const(Z_SiC)), (g, const(Z_SiO2)),
        (h, const(Z_SiC)), (h, const(Z_SiO2)),
        (const(Z_CO), g), (h, const(Z_SiO)),
    ]
    S = np.stack([np.stack(t, axis=1) for t in segs], axis=1)
    live = np.ones((n, 8), dtype=bool)
    live[:, 1:6] = has_tri[:, None]
    return S, live


def sample_boundary(rng, n, width):
    if not 0.0 < width <= 1.0:
        raise ValueError("boundary width must lie in (0, 1]")
    T = sample_temperatures(rng, n)
    g, h, has_tri = _get_apex()(T)
    S, live = _candidate_segments(g, h, has_tri)
    d = S[:, :, 1] - S[:, :, 0]
    length = np.linalg.norm(d, axis=-1)
    j = _pick(rng, length * live)
    idx = np.arange(n)
    p0, dv = S[idx, j, 0], d[idx, j]
    L = np.maximum(np.linalg.norm(dv, axis=-1, keepdims=True), 1e-300)
    normal = np.stack([-dv[:, 1], dv[:, 0]], axis=1) / L
    base = p0 + _open_unit(rng, n)[:, None] * dv
    z = np.empty_like(base)
    pending = np.ones(n, dtype=bool)
    while np.any(pending):
        ii = np.flatnonzero(pending)
        cand = (base[ii]
                + rng.uniform(-width, width, len(ii))[:, None] * normal[ii])
        ok = np.all((cand > 0.0) & (cand < 1.0), axis=1)
        z[ii[ok]] = cand[ok]
        pending[ii[ok]] = False
    return z, T


def sample_tail(rng, n):
    T = sample_temperatures(rng, n)
    z1 = (2.0 / 3.0) * _open_unit(rng, n)
    u = _open_unit(rng, n)
    t = 10.0 ** (np.log10(T_MIN_LABEL) * (1.0 - u))
    z2 = 1.5 * z1 + t * (1.0 - 1.5 * z1)
    return np.stack([z1, z2], axis=1), T


def sample_edge(rng, n, width):
    if not 0.0 < width <= 1.0:
        raise ValueError("edge width must lie in (0, 1]")
    T = sample_temperatures(rng, n)
    which = rng.integers(0, 4, n)
    free = _open_unit(rng, n)
    off = width * _open_unit(rng, n)
    z = np.empty((n, 2))
    z[:, 0] = np.where(which < 2, np.where(which == 0, off, 1.0 - off), free)
    z[:, 1] = np.where(which < 2, free, np.where(which == 2, off, 1.0 - off))
    return z, T


def sample_uniform(rng, n, seed):
    if n <= 0:
        return np.empty((0, 2)), np.empty(0)
    u = qmc.LatinHypercube(d=3, seed=seed).random(n=n)
    lo = np.array([0.0, 0.0, T_bounds[0]])
    hi = np.array([1.0, 1.0, T_bounds[1]])
    x = qmc.scale(u, lo, hi)
    return x[:, :2], x[:, 2]


def region_of(z, T, tol=GATE_TOL):
    g, h, has_tri = _get_apex()(T)
    z1, z2 = z[:, 0], z[:, 1]
    out = np.full(len(z), 4, dtype=np.int8)
    out = np.where(z1 <= z2, 3, out)
    for k, apx in ((2, h), (1, g)):
        v0 = apx - Z_SiO2
        v1 = Z_SiC - Z_SiO2
        v2 = z - Z_SiO2
        det = v0[:, 0] * v1[1] - v1[0] * v0[:, 1]
        la = (v2[:, 0] * v1[1] - v1[0] * v2[:, 1]) / det
        lb = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / det
        inside = has_tri & (np.minimum(np.minimum(la, lb), 1.0 - la - lb) >= -tol)
        out = np.where(inside, k, out)
    return np.where(z1 < (2.0 / 3.0) * z2, 0, out).astype(np.int8)


def own_region_area(z, T):
    g, h, has_tri = _get_apex()(T)
    V, owner = _candidate_triangles(g, h)
    at = _areas(V)
    ak = np.zeros((len(T), 5))
    np.add.at(ak.T, owner, at.T)
    ak[:, 1] *= has_tri
    ak[:, 2] *= has_tri
    r = region_of(z, T)
    return ak[np.arange(len(T)), r], r


def _draw(rng, n, seed, boundary_width, edge_width):
    n_uni = int(n * UNIFORM_FRAC)
    n_reg = int(n * REGION_FRAC)
    n_bnd = int(n * BOUNDARY_FRAC)
    n_tail = int(n * TAIL_FRAC)
    n_edge = n - n_uni - n_reg - n_bnd - n_tail
    parts = [sample_uniform(rng, n_uni, seed),
             sample_region_balanced(rng, n_reg),
             sample_boundary(rng, n_bnd, boundary_width),
             sample_tail(rng, n_tail),
             sample_edge(rng, n_edge, edge_width)]
    return (np.concatenate([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]))


def sample_manifold_space(n_samples, seed=SEED, boundary_width=BOUNDARY_WIDTH,
                          edge_width=EDGE_WIDTH, area_min=AREA_MIN, rank=0, size=1):
    per_rank = n_samples // size + (1 if rank < n_samples % size else 0)
    rng = np.random.default_rng(seed + rank)

    z_keep = np.empty((0, 2))
    T_keep = np.empty(0)
    for attempt in range(12):
        want = per_rank - len(T_keep)
        if want <= 0:
            break
        z, T = _draw(rng, max(int(want * 1.15) + 64, 256), seed + rank + attempt,
                     boundary_width, edge_width)
        area, _ = own_region_area(z, T)
        in_open_square = np.all((z > 0.0) & (z < 1.0), axis=1)
        ok = (area >= area_min) & in_open_square
        z_keep = np.concatenate([z_keep, z[ok]])
        T_keep = np.concatenate([T_keep, T[ok]])
    z = z_keep[:per_rank].astype(DATATYPE)
    T = T_keep[:per_rank].astype(DATATYPE)

    order = rng.permutation(len(T))
    z, T = z[order], T[order]
    return {
        'manifold_input': z,
        'temperatures': T,
        'region': region_of(z, T),
        'xi': np.zeros((len(T), 2), dtype=DATATYPE),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Generate equilibrium dataset with optional overrides.")
    parser.add_argument('--n_samples', type=float, default=N_SAMPLES, help=f'Total number of samples (default: {N_SAMPLES})')
    parser.add_argument('--output_file', type=str, default=OUTPUT_FILE, help=f'Output HDF5 file name (default: {OUTPUT_FILE})')
    parser.add_argument('--seed', type=int, default=SEED, help=f'RNG seed (default: {SEED})')
    parser.add_argument('--boundary_width', type=float, default=BOUNDARY_WIDTH,
                        help=f'Half-width of the band about a phase boundary, in z (default: {BOUNDARY_WIDTH})')
    parser.add_argument('--edge_width', type=float, default=EDGE_WIDTH,
                        help=f'Half-width of the band about a domain edge, in z (default: {EDGE_WIDTH})')
    parser.add_argument('--max_iter', type=float, default=MAX_ITER,
                        help=f'VCS iteration cap (default: {MAX_ITER})')
    parser.add_argument('--log_file', type=str, default=None,
                        help='Optional path to write timestamped progress logs (flushed line-by-line)')
    parser.add_argument('--workers', type=int, default=1,
                        help='Number of local worker processes when running without MPI (default: 1)')
    parser.add_argument('--mpi', action='store_true',
                        help='Force MPI initialization even if no MPI launcher env vars are detected')
    return parser.parse_args()


def _solve_chunk_worker(args_tuple):
    z_chunk, T_chunk, region_chunk, max_iter = args_tuple
    manifold = StoichiometricManifold(verbose=False)
    physics = Physics(manifold.A, manifold.ii, report=0, max_iter=max_iter, max_steps=max_iter)
    n_local = len(T_chunk)
    xi = np.zeros((n_local, 2), dtype=DATATYPE)
    valid = np.ones(n_local, dtype=bool)
    for i in range(n_local):
        try:
            n_init = manifold.z2n(z_chunk[i]) * SCALING
            n_eq = physics.compute_equilibrium(n_init, float(T_chunk[i])) / SCALING
            xi[i] = manifold.n2xi(n_eq)
        except Exception:
            valid[i] = False
    return {
        'manifold_input': z_chunk[valid],
        'temperatures': T_chunk[valid],
        'region': region_chunk[valid],
        'xi': xi[valid],
    }


def compute_equilibrium_multiprocess(samples, max_iter, workers, log_fn=print):
    n_total = len(samples['temperatures'])
    n_chunks = max(workers * 4, 1)
    splits = np.array_split(np.arange(n_total), n_chunks)
    tasks = [
        (
            samples['manifold_input'][idx],
            samples['temperatures'][idx],
            samples['region'][idx],
            max_iter,
        )
        for idx in splits
        if len(idx) > 0
    ]
    results = []
    done = 0
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for chunk_res in ex.map(_solve_chunk_worker, tasks):
            results.append(chunk_res)
            done += len(chunk_res['temperatures'])
            elapsed = time.perf_counter() - t0
            rate = done / max(elapsed, 1e-9)
            eta = max(0, n_total - done) / max(rate, 1e-9)
            log_fn(
                f"Workers ({workers}): Completed {done:,}/{n_total:,} samples "
                f"({done/n_total*100:.1f}%) | {rate:,.0f} samples/s | ETA {eta:.1f}s"
            )
    return {
        key: np.concatenate([r[key] for r in results], axis=0)
        for key in ('manifold_input', 'temperatures', 'region', 'xi')
    }


def compute_equilibrium_parallel(samples, physics, rank=0, log_fn=print, report_every=5000):
    manifold = _get_manifold()
    local_n = len(samples['temperatures'])
    local_valid_samples = np.ones(local_n, dtype=bool)
    t0 = time.perf_counter()

    for i in range(local_n):
        T = float(samples['temperatures'][i])
        z = samples['manifold_input'][i]
        try:
            n_init = manifold.z2n(z) * SCALING
            n_eq = physics.compute_equilibrium(n_init, T) / SCALING
            samples['xi'][i] = manifold.n2xi(n_eq)
            if i > 0 and i % report_every == 0 and rank == 0:
                elapsed = time.perf_counter() - t0
                rate = i / max(elapsed, 1e-9)
                eta = (local_n - i) / max(rate, 1e-9)
                log_fn(
                    f"Rank {rank}: Completed {i:,}/{local_n:,} samples "
                    f"({i/local_n*100:.1f}%) | {rate:.0f} samples/s | ETA {eta:.1f}s"
                )
        except Exception as e:
            log_fn(f"Rank {rank}: Sample failed at z={z}, T={T:.2f}: {e}")
            local_valid_samples[i] = False
    return {key: value[local_valid_samples] for key, value in samples.items()}


def write_hdf5_parallel(filename, local_results, comm=None, rank=0, size=1):
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    n_valid_local = len(local_results['temperatures'])

    if size == 1 or comm is None:
        with h5py.File(filename, 'w') as f:
            inputs_grp = f.create_group('inputs')
            outputs_grp = f.create_group('outputs')
            inputs_grp.create_dataset('manifold_input', data=local_results['manifold_input'], dtype=DATATYPE)
            inputs_grp.create_dataset('temperatures', data=local_results['temperatures'], dtype=DATATYPE)
            inputs_grp.create_dataset('region', data=local_results['region'], dtype='i1')
            outputs_grp.create_dataset('xi', data=local_results['xi'], dtype=DATATYPE)
        print(f"\nDataset saved to {filename} ({n_valid_local} valid samples)")
        return

    all_n_valid = comm.gather(n_valid_local, root=0)
    if rank == 0:
        total_valid = sum(all_n_valid)
        offsets = [0]
        for nv in all_n_valid[:-1]:
            offsets.append(offsets[-1] + nv)
    else:
        offsets = None
        total_valid = None

    total_valid = comm.bcast(total_valid, root=0)
    offsets = comm.bcast(offsets, root=0)

    with h5py.File(filename, 'w', driver='mpio', comm=comm) as f:
        inputs_grp = f.create_group('inputs')
        outputs_grp = f.create_group('outputs')

        elem_dataset = inputs_grp.create_dataset('manifold_input', (total_valid, 2), dtype=DATATYPE)
        temp_dataset = inputs_grp.create_dataset('temperatures', (total_valid,), dtype=DATATYPE)
        eq_species_dataset = outputs_grp.create_dataset('xi', (total_valid, 2), dtype=DATATYPE)
        region_dataset = inputs_grp.create_dataset('region', (total_valid,), dtype='i1')

        offset = offsets[rank]
        if n_valid_local > 0:
            elem_dataset[offset:offset+n_valid_local] = local_results['manifold_input']
            temp_dataset[offset:offset+n_valid_local] = local_results['temperatures']
            eq_species_dataset[offset:offset+n_valid_local] = local_results['xi']
            region_dataset[offset:offset+n_valid_local] = local_results['region']
    if rank == 0:
        print(f"\nDataset saved to {filename} ({total_valid} valid samples)")


def estimate_dataset_size(n_samples):
    bytes_per_float = 8
    n_inputs = 3
    n_outputs = 2
    total_bytes = n_samples * (n_inputs + n_outputs) * bytes_per_float
    return total_bytes / 1e9


if __name__ == "__main__":
    args = parse_args()
    comm, rank, size = _get_mpi(force_mpi=args.mpi)
    n_samples = int(args.n_samples)
    output_file = args.output_file
    boundary_width = args.boundary_width
    edge_width = args.edge_width
    max_iter = int(args.max_iter)

    log_fh = None
    if args.log_file and rank == 0:
        Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(args.log_file, "w", buffering=1)

    def _log(msg: str) -> None:
        print(msg, flush=True)
        if log_fh is not None:
            log_fh.write(msg + "\n")
            log_fh.flush()

    try:
        manifold = _get_manifold()
        if rank == 0:
            _log("Initializing Physics class...")
        physics = Physics(manifold.A, manifold.ii, report=0,
                          max_iter=max_iter, max_steps=max_iter)

        if rank == 0:
            est_size_gb = estimate_dataset_size(n_samples)
            _log(f"Estimated dataset size for {n_samples:,} samples: {est_size_gb:.4f} GB")
            _log(f"Generating {n_samples:,} samples on {size} rank(s): "
                 f"{UNIFORM_FRAC*100:.0f}% uniform, {REGION_FRAC*100:.0f}% region-balanced, "
                 f"{BOUNDARY_FRAC*100:.0f}% boundary (w={boundary_width}), "
                 f"{TAIL_FRAC*100:.0f}% k=0 tie-line tail, "
                 f"{EDGE_FRAC*100:.0f}% edge (w={edge_width}) ...")

        t_start = time.perf_counter()
        samples = sample_manifold_space(n_samples=n_samples, seed=args.seed,
                                        boundary_width=boundary_width,
                                        edge_width=edge_width,
                                        rank=rank, size=size)
        if size == 1 and args.workers > 1:
            samples = compute_equilibrium_multiprocess(samples, max_iter=max_iter, workers=args.workers, log_fn=_log)
        else:
            samples = compute_equilibrium_parallel(samples, physics, rank=rank, log_fn=_log)

        if comm is not None:
            comm.Barrier()
        if rank == 0:
            _log(f"Writing results to HDF5 file {output_file}...")
        write_hdf5_parallel(output_file, samples, comm=comm, rank=rank, size=size)

        if rank == 0:
            _log(f"Done in {time.perf_counter() - t_start:.2f}s.")
    finally:
        if log_fh is not None:
            log_fh.close()
