from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

P_REF = 101325.0

Z_CO = np.array([0.0, 0.0])
Z_SiC = np.array([1.0, 0.0])
Z_O2 = np.array([0.0, 1.0])
Z_SiO = np.array([1.0, 1.0])
Z_SiO2 = np.array([2.0 / 3.0, 1.0])

_SLOPE = np.array([1.0, -0.5, 1.5])


def _logsumexp(a: np.ndarray) -> float:
    m = a.max()
    return m + np.log(np.exp(a - m).sum())


def _softmax(a: np.ndarray) -> np.ndarray:
    e = np.exp(a - a.max())
    return e / e.sum()


class InvariantGas:

    def __init__(self, chem_yaml: str = "thermophysics.yaml", p: float = P_REF):
        import cantera as ct

        yaml_path = Path(chem_yaml)
        if not yaml_path.exists() and not yaml_path.is_absolute():
            yaml_path = Path(__file__).resolve().parent / yaml_path
        yaml_str = str(yaml_path)

        self.ct = ct
        self.p = float(p)
        self.R = ct.gas_constant
        self._gas = ct.Solution(yaml_str, "mobile")
        self._sic = ct.Solution(yaml_str, "SiC(b)")
        self._sio2 = ct.Solution(yaml_str, "SiO2")
        self._idx = [self._gas.species_index(s) for s in ("O2", "SiO", "CO")]
        self._cache: dict[float, tuple[float, float]] = {}

    def log_K(self, T: float) -> tuple[float, float]:
        T = float(T)
        if T in self._cache:
            return self._cache[T]
        self._gas.TP = T, P_REF
        self._sic.TP = T, P_REF
        self._sio2.TP = T, P_REF
        g = self._gas.standard_gibbs_RT * self.R * T
        gO2, gSiO, gCO = (g[i] for i in self._idx)
        gSiC = self._sic.standard_gibbs_RT[0] * self.R * T
        gSiO2 = self._sio2.standard_gibbs_RT[0] * self.R * T
        RT = self.R * T
        out = (
            -(gSiO + 0.5 * gO2 - gSiO2) / RT,
            -(gSiO2 + gCO - gSiC - 1.5 * gO2) / RT,
        )
        self._cache[T] = out
        return out

    def _exponents(self, phi: float, T: float) -> np.ndarray:
        lK1, lK2 = self.log_K(T)
        return np.array([phi, lK1 - 0.5 * phi, lK2 + 1.5 * phi])

    def _H(self, phi: float, T: float) -> float:
        return _logsumexp(self._exponents(phi, T)) - np.log(self.p / P_REF)

    def _dH(self, phi: float, T: float) -> float:
        return float(_softmax(self._exponents(phi, T)) @ _SLOPE)

    def fold(self, T: float, lo: float = -4000.0, hi: float = 2000.0) -> float:
        if self._dH(lo, T) > 0.0 or self._dH(hi, T) < 0.0:
            raise RuntimeError(f"fold bracket [{lo}, {hi}] fails to span H' at T={T} K")
        return brentq(self._dH, lo, hi, args=(T,), xtol=1e-13, rtol=8.9e-16)

    def roots(self, T: float) -> tuple[np.ndarray, np.ndarray] | None:
        phi_f = self.fold(T)
        if self._H(phi_f, T) > 0.0:
            return None
        lo = brentq(self._H, -4000.0, phi_f, args=(T,), xtol=1e-13, rtol=8.9e-16)
        hi = brentq(self._H, phi_f, 2000.0, args=(T,), xtol=1e-13, rtol=8.9e-16)
        return tuple(_softmax(self._exponents(p, T)) for p in (lo, hi))

    def theta_tilde(self, lo: float = 1500.0, hi: float = 2500.0) -> float:
        return brentq(lambda T: self._H(self.fold(T), T), lo, hi, xtol=1e-10)

    def p_tilde(self, T: float) -> float:
        lK1, lK2 = self.log_K(T)
        return float(np.exp(0.25 * (np.log(256.0 / 27.0) + 3.0 * lK1 + lK2))) * P_REF

    @staticmethod
    def gas_to_z(x: np.ndarray) -> np.ndarray:
        return np.array([x[1], 1.0 - x[2]])

    def vertices(self, T: float) -> tuple[np.ndarray, np.ndarray] | None:
        r = self.roots(T)
        if r is None:
            return None
        sio_rich, co_rich = r
        return self.gas_to_z(co_rich), self.gas_to_z(sio_rich)


def join_offset(v: np.ndarray) -> np.ndarray:
    v = np.atleast_2d(v)
    return 2.0 / 3.0 - v[:, 0] + (1.0 - v[:, 1]) / 3.0


def build_table(ig: InvariantGas, T_min: float = 1200.0, n: int = 4096,
                d_min: float = 1e-5) -> dict:
    theta_tilde = ig.theta_tilde()
    u_max = float(np.sqrt(1.0 - T_min / theta_tilde))
    u = np.linspace(0.0, u_max, n)
    theta = theta_tilde * (1.0 - u ** 2)

    g = np.zeros((n, 2))
    h = np.zeros((n, 2))
    for i, T in enumerate(theta):
        v = ig.vertices(float(T))
        if v is None:
            g[i] = h[i] = np.array([0.75, 0.75])
            continue
        g[i], h[i] = v

    d_g = join_offset(g)
    t = np.where(d_g < d_min, (d_g - d_min) * 0.75, 0.0)
    g += t[:, None]
    d_h = join_offset(h)
    t = np.where(d_h > -d_min, (d_h + d_min) * 0.75, 0.0)
    h += t[:, None]

    return {
        "theta_tilde": np.array(theta_tilde),
        "u_max": np.array(u_max),
        "g": g,
        "h": h,
        "T_min": np.array(T_min),
        "d_min": np.array(d_min),
    }


class ApexTable:

    def __init__(self, path: str = "invariant_gas_table.npz"):
        p = Path(path)
        if not p.is_absolute():
            p = Path(__file__).resolve().parent / p
        tab = np.load(p)
        self.g = tab["g"]
        self.h = tab["h"]
        self.theta_tilde = float(tab["theta_tilde"])
        self.u_max = float(tab["u_max"])

    def __call__(self, theta):
        theta = np.atleast_1d(np.asarray(theta, dtype=float))
        n = self.g.shape[0]
        u = np.sqrt(np.clip(1.0 - theta / self.theta_tilde, 0.0, None))
        f = np.clip(u * ((n - 1) / self.u_max), 0.0, n - 1)
        i0 = np.clip(np.floor(f).astype(np.int64), 0, n - 2)
        w = (f - i0)[:, None]
        g = self.g[i0] * (1.0 - w) + self.g[i0 + 1] * w
        h = self.h[i0] * (1.0 - w) + self.h[i0 + 1] * w
        return g, h, theta < self.theta_tilde


def region_triangles(g: np.ndarray, h: np.ndarray, has_tri: bool) -> dict:
    tri = {0: [(Z_CO, Z_O2, Z_SiO2)]}
    if has_tri:
        tri[1] = [(g, Z_SiC, Z_SiO2)]
        tri[2] = [(h, Z_SiC, Z_SiO2)]
        tri[3] = [(Z_CO, g, Z_SiO2), (h, Z_SiO, Z_SiO2)]
        tri[4] = [(Z_CO, Z_SiC, g), (h, Z_SiC, Z_SiO)]
    else:
        tri[1] = []
        tri[2] = []
        tri[3] = [(Z_CO, Z_SiO2, Z_SiO)]
        tri[4] = [(Z_CO, Z_SiC, Z_SiO)]
    return tri


def boundary_segments(g: np.ndarray, h: np.ndarray, has_tri: bool) -> list:
    segs = [(Z_CO, Z_SiO2)]
    if not has_tri:
        segs.append((Z_CO, Z_SiO))
        return segs
    segs += [
        (Z_SiC, Z_SiO2),
        (g, Z_SiC), (g, Z_SiO2),
        (h, Z_SiC), (h, Z_SiO2),
        (Z_CO, g), (h, Z_SiO),
    ]
    return segs


def triangle_area(t) -> float:
    a, b, c = t
    return 0.5 * abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))


def sample_triangle(t, rng, n: int) -> np.ndarray:
    a, b, c = (np.asarray(v, dtype=float) for v in t)
    r1 = np.sqrt(rng.random(n))[:, None]
    r2 = rng.random(n)[:, None]
    return (1.0 - r1) * a + r1 * (1.0 - r2) * b + r1 * r2 * c


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute and tabulate Si-C-O three-phase invariant gas apexes."
    )
    parser.add_argument("--chem_yaml", default="thermophysics.yaml")
    parser.add_argument("--out", default="invariant_gas_table.npz")
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--T_min", type=float, default=1200.0)
    args = parser.parse_args()

    ig = InvariantGas(args.chem_yaml)
    tt = ig.theta_tilde()
    print(f"theta_tilde = {tt:.4f} K   (coexistence check: p_tilde = {ig.p_tilde(tt):.2f} Pa "
          f"vs p = {P_REF:.2f} Pa)")

    table = build_table(ig, T_min=args.T_min, n=args.n)
    np.savez(args.out, **table)
    g, h = table["g"], table["h"]
    print(f"grid: {args.n} points in u over [0, {float(table['u_max']):.6f}]  "
          f"(theta from {args.T_min:.0f} K to theta_tilde)")
    print(f"g: z1 in [{g[:, 0].min():.6f}, {g[:, 0].max():.6f}]  "
          f"max |z1 - z2| = {np.abs(g[:, 0] - g[:, 1]).max():.3e}")
    print(f"h: z1 in [{h[:, 0].min():.6f}, {h[:, 0].max():.6f}]  "
          f"max |z1 - z2| = {np.abs(h[:, 0] - h[:, 1]).max():.3e}")
    print(f"join offset: g in [{join_offset(g).min():.3e}, {join_offset(g).max():.3e}], "
          f"h in [{join_offset(h).min():.3e}, {join_offset(h).max():.3e}]")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
