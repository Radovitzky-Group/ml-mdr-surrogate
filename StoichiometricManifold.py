import numpy as np
from scipy.optimize import nnls

class StoichiometricManifold:
    def __init__(self, basic_species=None, etol=1e-12, verbose=False):
        self.species_names = ['O2', 'SiO', 'CO', 'SiC', 'SiO2']
        self.ii = {'O2':0, 'SiO':1, 'CO':2, 'SiC':3, 'SiO2':4, 'Si':0, 'O':1, 'C':2}

        self.A = np.array([
            [0, 1, 0, 1, 1],
            [2, 1, 1, 0, 2],
            [0, 0, 1, 1, 0]
        ], dtype=float)

        N_species = len(self.species_names)

        self.rankA = np.linalg.matrix_rank(self.A)
        self.proj = np.linalg.pinv(self.A)
        M, N = self.A.shape
        R = N - self.rankA

        default_basic = ['O2', 'SiC', 'SiO2']
        basic_names = basic_species if basic_species is not None else default_basic
        self.basic_idx    = np.array([self.ii[s] for s in basic_names])
        self.nonbasic_idx = np.array([i for i in range(N_species) if i not in self.basic_idx])
        self.A_basic    = self.A[:, self.basic_idx]
        self.A_nonbasic = self.A[:, self.nonbasic_idx]

        det = np.linalg.det(self.A_basic)
        if abs(det) < 1e-12:
            raise ValueError(
                f"A_basic (columns {basic_names}) is singular (det={det:.2e}). "
                "Choose a different basic partition.")
        self.A_basic_inv = np.linalg.inv(self.A_basic)

        self.nullspace = np.zeros((N_species, R))
        self.nullspace[self.nonbasic_idx, :] = np.eye(R)
        self.nullspace[self.basic_idx, :] = -self.A_basic_inv @ self.A_nonbasic

        self.etol = etol

        self.P0 = np.array([0.0, 0.5])
        self.u = np.array([0.5, -0.5])
        self.v = np.array([0.0, 0.5])
        self.basis_matrix = np.stack([self.u, self.v], axis=1)
        self.inv_basis = np.linalg.inv(self.basis_matrix)

        if verbose:
            basic_disp = [self.species_names[i] for i in self.basic_idx]
            nonbasic_disp = [self.species_names[i] for i in self.nonbasic_idx]
            print(f"\n{'='*70}")
            print(f"StoichiometricManifold initialized ({N_species} species)")
            print(f"   Species : {self.species_names}")
            print(f"   Basic   : {basic_disp}  (from mass balance)")
            print(f"   Nonbasic: {nonbasic_disp}  (= reaction extents ξ, exact)")
            print(f"   Reactions (nullspace columns):")
            for j in range(R):
                reactants, products = [], []
                for i in range(N_species):
                    c = self.nullspace[i, j]
                    name = self.species_names[i]
                    if c < -1e-15:
                        reactants.append(f"{abs(c):g} {name}" if abs(abs(c)-1)>1e-10 else name)
                    elif c > 1e-15:
                        products.append(f"{c:g} {name}" if abs(c-1)>1e-10 else name)
                print(f"      R{j+1}: {' + '.join(reactants)} → {' + '.join(products)}")
            print(f"{'='*70}")

    def z2b(self, z):
        z = np.asarray(z, dtype=float)
        if z.ndim == 1:
            b_2d = self.P0 + self.basis_matrix @ z
            b_c = 1.0 - np.sum(b_2d)
            return np.array([b_2d[0], b_2d[1], b_c], dtype=float)
        b_2d = self.P0 + z @ self.basis_matrix.T
        b_c = 1.0 - np.sum(b_2d, axis=-1, keepdims=True)
        return np.concatenate([b_2d, b_c], axis=-1)

    def b2n(self, b):
        N = len(self.species_names)

        Ab = np.hstack((self.A, b.reshape(-1, 1)))
        if np.linalg.matrix_rank(Ab) > self.rankA: return None

        n = np.zeros(N)
        n[self.basic_idx] = self.A_basic_inv @ b
        if np.all(n >= -self.etol): return np.clip(n, 0, None)

        n, rnorm = nnls(self.A, b)
        if np.allclose(self.A @ n, b, atol=self.etol): return n
        return None

    def b2z(self, b):
        b = np.asarray(b, dtype=float)
        if b.ndim == 1:
            b_frac = b / np.sum(b)
            z = self.inv_basis @ (b_frac[:2] - self.P0)
            return np.clip(z, 0.0, 1.0)
        b_frac = b / np.sum(b, axis=-1, keepdims=True)
        z = (b_frac[..., :2] - self.P0) @ self.inv_basis.T
        return np.clip(z, 0.0, 1.0)

    def z2n(self, z):
        b = self.z2b(z)

        n = self.proj @ b
        if np.all(n >= -self.etol) and np.allclose(self.A @ n, b, atol=self.etol):
            return np.clip(n, 0, None)

        n, rnorm = nnls(self.A, b)
        if np.allclose(self.A @ n, b, atol=self.etol):
            return n
        return None

    def n2z(self, n):
        b = self.n2b(n)
        return self.b2z(b)

    def n2b(self, n):
        n = np.asarray(n, dtype=float)
        return self.A @ n if n.ndim == 1 else n @ self.A.T

    def xi2n(self, b, extents):
        b = np.asarray(b, dtype=float)
        extents = np.asarray(extents, dtype=float)
        if b.ndim == 1:
            n = np.zeros(len(self.species_names), dtype=float)
            n[self.nonbasic_idx] = extents
            n[self.basic_idx]    = self.A_basic_inv @ (b - self.A_nonbasic @ extents)
            return n
        n = np.zeros((*b.shape[:-1], len(self.species_names)), dtype=float)
        n[..., self.nonbasic_idx] = extents
        n[..., self.basic_idx]    = (b - extents @ self.A_nonbasic.T) @ self.A_basic_inv.T
        return n

    def xiz2n(self, z, b_sum, extents):
        b_sum = np.asarray(b_sum, dtype=float)
        n_hat = self.xi2n(self.z2b(z), extents)
        return n_hat * (b_sum[..., None] if n_hat.ndim > 1 and b_sum.ndim == n_hat.ndim - 1 else b_sum)

    def n2xi(self, n):
        n = np.asarray(n, dtype=float)
        return n[..., self.nonbasic_idx].copy()

    def get_convention(self):
        return self.ii, self.A
