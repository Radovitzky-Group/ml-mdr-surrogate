from pathlib import Path
import cantera as ct
import numpy as np

class Physics:
    def __init__(self, A, ii, report=0, chem_yaml="thermophysics.yaml", P=101325.0,
                 max_iter=10_000_000, max_steps=10_000_000, rtol=1e-14):
        yaml_path = Path(chem_yaml)
        if not yaml_path.exists() and not yaml_path.is_absolute():
            yaml_path = Path(__file__).resolve().parent / yaml_path
        yaml_str = str(yaml_path)

        self.mobile    = ct.Solution(yaml_str, 'mobile')
        self.sic       = ct.Solution(yaml_str, 'SiC(b)')
        self.sio2      = ct.Solution(yaml_str, 'SiO2')
        self.reporting = int(report)

        self.A         = np.asarray(A, dtype=float)
        self.ii        = ii
        self.rankA     = int(np.linalg.matrix_rank(self.A))
        self.nsp       = len(self.mobile.species_names)
        self.max_iter  = int(max_iter)
        self.max_steps = int(max_steps)
        self.rtol      = float(rtol)

        self._mobile_alt = ct.Solution(yaml_str, 'mobile')
        self._sic_alt    = ct.Solution(yaml_str, 'SiC(b)')
        self._sio2_alt   = ct.Solution(yaml_str, 'SiO2')
        self.mixture  = ct.Mixture([(self.mobile, 0.3), (self.sic, 0.3), (self.sio2, 0.3)])
        self.mixture_ = ct.Mixture([(self._mobile_alt, 0.3), (self._sio2_alt, 0.3), (self._sic_alt, 0.3)])

        self.gas_names = list(self.mobile.species_names)
        self._gas_idx = {name: self.mobile.species_index(name) for name in ("O2", "SiO", "CO")}

        self.mixture.P  = float(P)
        self.mixture_.P = float(P)

        self.zero = 1e-14

    def compute_equilibrium_from_mixture(self, n, T, mixture=None):
        if mixture is None:
            mixture = self.mixture
        gas_phase = self.mobile if mixture is self.mixture else self._mobile_alt

        mixture.T = float(T)
        mf_str = (
            f"O2:{float(n[self.ii['O2']]):.18g},"
            f"SiO:{float(n[self.ii['SiO']]):.18g},"
            f"CO:{float(n[self.ii['CO']]):.18g}"
        )
        mixture.species_moles = mf_str
        mixture.set_phase_moles('SiC(b)', float(n[self.ii['SiC']]))
        mixture.set_phase_moles('SiO2',   float(n[self.ii['SiO2']]))

        nel = mixture.n_elements
        init_moles = np.array([mixture.element_moles(k) for k in range(nel)], dtype=float)

        mixture.equilibrate("TP", solver='vcs', rtol=self.rtol, max_steps=self.max_steps,
                            max_iter=self.max_iter, estimate_equil=0, log_level=self.reporting)

        gas_moles = float(mixture.phase_moles('mobile'))
        gas_results = np.asarray(gas_phase.X, dtype=float) * gas_moles
        sic_moles = float(mixture.phase_moles('SiC(b)'))
        sio2_moles = float(mixture.phase_moles('SiO2'))

        final_mole_diff = np.array([mixture.element_moles(k) - init_moles[k] for k in range(nel)], dtype=float)
        scale = max(1.0, float(np.sum(np.abs(init_moles))))
        if np.sum(np.abs(final_mole_diff)) > 1e-9 * scale:
            raise RuntimeError(f"Equilibrium calculation failed - elements not conserved! Diff: {final_mole_diff}")

        n_eq = np.zeros(5, dtype=float)
        n_eq[self.ii['O2']]   = gas_results[self._gas_idx['O2']]
        n_eq[self.ii['SiO']]  = gas_results[self._gas_idx['SiO']]
        n_eq[self.ii['CO']]   = gas_results[self._gas_idx['CO']]
        n_eq[self.ii['SiC']]  = sic_moles
        n_eq[self.ii['SiO2']] = sio2_moles

        return np.maximum(n_eq, 0.0)

    def compute_equilibrium(self, n, T):
        try:
            return self.compute_equilibrium_from_mixture(n, T, mixture=self.mixture)
        except Exception:
            return self.compute_equilibrium_from_mixture(n, T, mixture=self.mixture_)
