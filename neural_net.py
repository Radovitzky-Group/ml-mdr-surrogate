from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from StoichiometricManifold import StoichiometricManifold

REGION_VERTICES = torch.tensor(
    [
        [[0.0, 0.0], [0.0, 1.0], [2.0 / 3.0, 1.0]],
        [[0.0, 0.0], [1.0, 0.0], [2.0 / 3.0, 1.0]],
        [[1.0, 0.0], [1.0, 1.0], [2.0 / 3.0, 1.0]],
        [[0.0, 0.0], [2.0 / 3.0, 1.0], [1.0, 1.0]],
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
    ],
    dtype=torch.float64,
)


def tie_triangle_bary(z: torch.Tensor, apex: torch.Tensor) -> torch.Tensor:
    sio2_1, sio2_2 = 2.0 / 3.0, 1.0
    sic_1, sic_2 = 1.0, 0.0
    v0x = apex[:, 0] - sio2_1
    v0y = apex[:, 1] - sio2_2
    v1x = sic_1 - sio2_1
    v1y = sic_2 - sio2_2
    v2x = z[:, 0] - sio2_1
    v2y = z[:, 1] - sio2_2
    det = v0x * v1y - v1x * v0y
    lam_apex = (v2x * v1y - v1x * v2y) / det
    lam_sic = (v0x * v2y - v2x * v0y) / det
    return torch.stack([lam_apex, lam_sic, 1.0 - lam_apex - lam_sic], dim=1)


def route_regions(
    z: torch.Tensor,
    lam_g: torch.Tensor,
    lam_h: torch.Tensor,
    has_tri: torch.Tensor,
) -> torch.Tensor:
    tol = 1e-9
    z1, z2 = z[:, 0], z[:, 1]
    region = torch.full((z.shape[0],), 4, dtype=torch.long, device=z.device)
    region = torch.where(z1 <= z2, torch.full_like(region, 3), region)
    in_h = has_tri & (lam_h.min(dim=1).values >= -tol)
    region = torch.where(in_h, torch.full_like(region, 2), region)
    in_g = has_tri & (lam_g.min(dim=1).values >= -tol)
    region = torch.where(in_g, torch.full_like(region, 1), region)
    region = torch.where(z1 < (2.0 / 3.0) * z2, torch.zeros_like(region), region)
    return region


oracle_from_bary = route_regions


class InvariantGasTable(nn.Module):

    def __init__(
        self,
        g: Optional[torch.Tensor] = None,
        h: Optional[torch.Tensor] = None,
        theta_tilde: Optional[torch.Tensor] = None,
        u_max: Optional[torch.Tensor] = None,
        table_path: str = "invariant_gas_table.npz",
    ):
        super().__init__()
        if g is None or h is None or theta_tilde is None or u_max is None:
            path = Path(table_path)
            if not path.exists() and not path.is_absolute():
                path = Path(__file__).resolve().parent / path
            tab = np.load(path)
            g = torch.from_numpy(tab["g"]).double()
            h = torch.from_numpy(tab["h"]).double()
            theta_tilde = torch.tensor(float(tab["theta_tilde"]), dtype=torch.float64)
            u_max = torch.tensor(float(tab["u_max"]), dtype=torch.float64)
        self.register_buffer("g_tab", g.double())
        self.register_buffer("h_tab", h.double())
        self.register_buffer("theta_tilde", theta_tilde.double())
        self.register_buffer("u_max", u_max.double())

    def forward(self, theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = self.g_tab.shape[0]
        u = torch.sqrt(torch.clamp(1.0 - theta / self.theta_tilde, min=0.0))
        f = torch.clamp(u * (float(n - 1) / self.u_max), 0.0, float(n - 1))
        i0 = torch.clamp(f.floor().to(torch.long), 0, n - 2)
        w = (f - i0.to(f.dtype)).unsqueeze(1)
        i1 = i0 + 1
        g = torch.index_select(self.g_tab, 0, i0) * (1.0 - w) + torch.index_select(self.g_tab, 0, i1) * w
        h = torch.index_select(self.h_tab, 0, i0) * (1.0 - w) + torch.index_select(self.h_tab, 0, i1) * w
        return g, h, theta < self.theta_tilde


class BarycentricExpert(nn.Module):

    LOG_Q_MIN = -30.0
    LOG_Q_MAX = 6.0

    def __init__(
        self,
        out_dim: int,
        hidden: int,
        n_layers: int,
        n_vert: int = 3,
        n_feat: int = 4,
    ):
        super().__init__()
        self.out_dim = int(out_dim)
        self.n_vert = int(n_vert)
        self.n_feat = int(n_feat)
        self.log_q_min = float(self.LOG_Q_MIN)
        self.log_q_max = float(self.LOG_Q_MAX)

        layers: list[nn.Module] = [nn.Linear(n_feat, hidden), nn.SiLU()]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.SiLU()])
        layers.append(nn.Linear(hidden, n_vert * out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, feat: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        log_q = self.net(feat[:, : self.n_feat])
        log_q = log_q.clamp(self.log_q_min, self.log_q_max)
        v = torch.pow(10.0, log_q.to(lam.dtype)).view(-1, self.out_dim, self.n_vert)
        w = lam[:, : self.n_vert].unsqueeze(1)
        return (v * w).sum(dim=-1)


class PiecewiseExpertNetwork(nn.Module):

    N_REGIONS = 5
    OUT_DIM = 2
    N_VERT = (3, 3, 3, 3, 3)
    N_FEAT = (4, 2, 2, 4, 4)

    def __init__(
        self,
        hidden: int = 256,
        n_layers: int = 4,
        x_mean: Optional[torch.Tensor] = None,
        x_std: Optional[torch.Tensor] = None,
        A: Optional[torch.Tensor] = None,
        A_basic_inv: Optional[torch.Tensor] = None,
        A_nonbasic: Optional[torch.Tensor] = None,
        P0: Optional[torch.Tensor] = None,
        basis: Optional[torch.Tensor] = None,
        basic_idx_t: Optional[torch.Tensor] = None,
        nonbasic_idx_t: Optional[torch.Tensor] = None,
        gas_table: Optional[InvariantGasTable] = None,
        table_path: str = "invariant_gas_table.npz",
    ):
        super().__init__()
        self.out_dim = int(self.OUT_DIM)
        self.experts = nn.ModuleList(
            [
                BarycentricExpert(
                    self.OUT_DIM,
                    hidden,
                    n_layers,
                    n_vert=self.N_VERT[k],
                    n_feat=self.N_FEAT[k],
                )
                for k in range(self.N_REGIONS)
            ]
        )
        self.gas_table = gas_table if gas_table is not None else InvariantGasTable(table_path=table_path)

        P_inv = torch.eye(3, dtype=torch.float64).expand(self.N_REGIONS, 3, 3).clone()
        for k in (0, 3, 4):
            P = torch.ones(3, 3, dtype=torch.float64)
            P[:, :2] = REGION_VERTICES[k]
            P_inv[k] = torch.linalg.inv(P)
        self.register_buffer("P_inv_all", P_inv)
        self.register_buffer(
            "P_inv_034",
            torch.cat([P_inv[0], P_inv[3], P_inv[4]], dim=1),
            persistent=False,
        )

        self.register_buffer(
            "x_mean",
            x_mean.double().clone() if x_mean is not None else torch.zeros(4, dtype=torch.float64),
        )
        self.register_buffer(
            "x_std",
            x_std.double().clone() if x_std is not None else torch.ones(4, dtype=torch.float64),
        )

        if A is None or A_basic_inv is None or A_nonbasic is None or P0 is None or basis is None:
            sm = StoichiometricManifold(verbose=False)
            A = torch.from_numpy(sm.A).double()
            A_basic_inv = torch.from_numpy(sm.A_basic_inv).double()
            A_nonbasic = torch.from_numpy(sm.A_nonbasic).double()
            P0 = torch.from_numpy(sm.P0).double()
            basis = torch.from_numpy(sm.basis_matrix).double()
            basic_idx_t = torch.tensor(sm.basic_idx, dtype=torch.long)
            nonbasic_idx_t = torch.tensor(sm.nonbasic_idx, dtype=torch.long)
        if basic_idx_t is None:
            basic_idx_t = torch.tensor([0, 3, 4], dtype=torch.long)
        if nonbasic_idx_t is None:
            nonbasic_idx_t = torch.tensor([1, 2], dtype=torch.long)

        self.register_buffer("A", A.double())
        self.register_buffer("A_basic_inv", A_basic_inv.double())
        self.register_buffer("A_nonbasic", A_nonbasic.double())
        self.register_buffer("P0", P0.double())
        self.register_buffer("basis", basis.double())
        self.register_buffer("inv_basis", torch.linalg.inv(basis.double()))
        self.register_buffer("basic_idx_t", basic_idx_t.to(dtype=torch.long))
        self.register_buffer("nonbasic_idx_t", nonbasic_idx_t.to(dtype=torch.long))

        G = torch.cat(
            [-torch.eye(2, dtype=torch.float64), self.A_basic_inv @ self.A_nonbasic],
            dim=0,
        )
        pk = torch.tensor([k for k in range(5) for _ in range(k + 1, 5)], dtype=torch.long)
        pl = torch.tensor([l for k in range(5) for l in range(k + 1, 5)], dtype=torch.long)
        det = G[pk, 0] * G[pl, 1] - G[pl, 0] * G[pk, 1]
        ok_pair = det.abs() >= 1e-12
        inv_det = torch.where(
            ok_pair,
            1.0 / torch.where(ok_pair, det, torch.ones_like(det)),
            torch.zeros_like(det),
        )
        self.register_buffer("proj_G", G, persistent=False)
        self.register_buffer("proj_gn2", (G * G).sum(dim=1).clamp(min=1e-300), persistent=False)
        self.register_buffer("proj_pk", pk, persistent=False)
        self.register_buffer("proj_pl", pl, persistent=False)
        self.register_buffer("proj_inv_det", inv_det, persistent=False)
        self.register_buffer(
            "proj_cand_ok",
            torch.cat([torch.ones(6, dtype=torch.bool), ok_pair]),
            persistent=False,
        )

    @staticmethod
    def augment(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x[:, 2:3], 1.0 / x[:, 2:3], x[:, 0:2]], dim=1)

    def n_to_z_and_scale(self, n: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n64 = n.to(torch.float64)
        b = n64 @ self.A.T
        s_b = b.sum(dim=1, keepdim=True).clamp(min=1e-300)
        b_hat = b / s_b
        z = (b_hat[:, :2] - self.P0) @ self.inv_basis.T
        return z.clamp(0.0, 1.0), s_b

    def z_to_b(self, z: torch.Tensor) -> torch.Tensor:
        b_2d = self.P0 + z @ self.basis.T
        return torch.cat([b_2d, 1.0 - b_2d.sum(dim=1, keepdim=True)], dim=1)

    def route(self, x_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x64 = x_raw.to(torch.float64)
        z = x64[:, :2]
        g, h, has_tri = self.gas_table(x64[:, 2])
        lam_g = tie_triangle_bary(z, g)
        lam_h = tie_triangle_bary(z, h)
        region = route_regions(z, lam_g, lam_h, has_tri)

        z_aug = torch.cat([z, torch.ones_like(z[:, :1])], dim=1)
        lam_034 = (z_aug @ self.P_inv_034).view(-1, 3, 3)
        lams = torch.stack(
            [lam_034[:, 0], lam_g, lam_h, lam_034[:, 1], lam_034[:, 2]],
            dim=1,
        )
        return region, lams

    def _dispatch_experts(
        self,
        feat: torch.Tensor,
        lams: torch.Tensor,
        region: torch.Tensor,
        skip_closed_form: bool = False,
    ) -> torch.Tensor:
        n = feat.shape[0]
        if n <= 32:
            out = torch.zeros(n, self.out_dim, device=feat.device, dtype=lams.dtype)
            for k, expert in enumerate(self.experts):
                if not (skip_closed_form and k >= 3):
                    expert_out = expert(feat, lams[:, k])
                    mask = (region == k).unsqueeze(1)
                    out = torch.where(mask, expert_out, out)
            return out

        perm = torch.argsort(region)
        counts = torch.bincount(region, minlength=5).to(torch.device("cpu"))
        feat_s = feat.index_select(0, perm)
        lams_s = lams.index_select(0, perm)
        out_s = torch.zeros(n, self.out_dim, device=feat.device, dtype=lams.dtype)
        offset = 0
        for k, expert in enumerate(self.experts):
            c = int(counts[k].item())
            if c > 0:
                end = offset + c
                if not (skip_closed_form and k >= 3):
                    out_s[offset:end] = expert(feat_s[offset:end], lams_s[offset:end, k])
                offset = end
        out = torch.empty_like(out_s)
        out.index_copy_(0, perm, out_s)
        return out

    def _xi_and_region(
        self,
        x_raw: torch.Tensor,
        skip_closed_form: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x64 = x_raw.to(torch.float64)
        feat = (self.augment(x64) - self.x_mean) / self.x_std
        region, lams64 = self.route(x64)
        return self._dispatch_experts(feat.to(x_raw.dtype), lams64, region, skip_closed_form), region

    def face_xi(
        self,
        b: torch.Tensor,
        xi: torch.Tensor,
        region: torch.Tensor,
    ) -> torch.Tensor:
        b_Si, b_O, b_C = b[:, 0], b[:, 1], b[:, 2]
        xi1, xi2 = xi[:, 0], xi[:, 1]

        lo03 = torch.clamp(2.0 * b_Si + b_C - b_O, min=0.0)
        hi03 = torch.maximum(lo03, b_Si)
        xi1_03 = torch.minimum(torch.maximum(xi1, lo03), hi03)
        xi2_03 = b_C

        res4 = (xi1 - xi2) - (b_Si - b_C)
        w1 = xi1 * xi1
        w2 = xi2 * xi2
        denom4 = torch.clamp(w1 + w2, min=1e-300)
        xi2_4_raw = xi2 + (w2 / denom4) * res4
        lo4 = torch.clamp(b_C - b_Si, min=0.0)
        hi4 = torch.maximum(lo4, torch.minimum(b_C, 0.5 * (b_O - b_Si + b_C)))
        xi2_4 = torch.minimum(torch.maximum(xi2_4_raw, lo4), hi4)
        xi1_4 = xi2_4 + (b_Si - b_C)

        m03 = (region == 0) | (region == 3)
        m4 = region == 4
        xi1_out = torch.where(m03, xi1_03, torch.where(m4, xi1_4, xi1))
        xi2_out = torch.where(m03, xi2_03, torch.where(m4, xi2_4, xi2))
        return torch.stack([xi1_out, xi2_out], dim=1)

    def _project_subset(self, e: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        n = xi.shape[0]
        G = self.proj_G.to(xi.dtype)
        xi_safe = torch.clamp(xi.abs(), min=1.0e-30)
        W = xi_safe * xi_safe

        GW = G.unsqueeze(0) * W.unsqueeze(1)
        gwg = torch.clamp((GW * G.unsqueeze(0)).sum(dim=2), min=1.0e-300)
        s = (xi @ G.T - e) / gwg
        facets = xi.unsqueeze(1) - s.unsqueeze(2) * GW

        ek = e.index_select(1, self.proj_pk)
        el = e.index_select(1, self.proj_pl)
        gk = G.index_select(0, self.proj_pk)
        gl = G.index_select(0, self.proj_pl)
        inv_det = self.proj_inv_det.to(xi.dtype)
        v1 = (ek * gl[:, 1] - el * gk[:, 1]) * inv_det
        v2 = (gk[:, 0] * el - gl[:, 0] * ek) * inv_det
        verts = torch.stack([v1, v2], dim=2)

        candidates = torch.cat([xi.unsqueeze(1), facets, verts], dim=1)
        ok = ((candidates @ G.T) <= e.unsqueeze(1) + 1e-12).all(dim=2)
        ok = ok & self.proj_cand_ok.unsqueeze(0)
        rel_diff = (candidates - xi.unsqueeze(1)) / xi_safe.unsqueeze(1)
        dist2 = (rel_diff * rel_diff).sum(dim=2)
        dist2 = torch.where(ok, dist2, torch.full_like(dist2, 1.0e30))
        best_idx = dist2.argmin(dim=1)
        out = candidates[torch.arange(n, device=xi.device), best_idx]
        any_ok = ok.any(dim=1, keepdim=True)
        return torch.where(any_ok, out, xi.clamp(min=0.0))

    def feasible_xi(self, b: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        n = xi.shape[0]
        G = self.proj_G.to(xi.dtype)
        d = b @ self.A_basic_inv.to(xi.dtype).T

        if n <= 32:
            e = torch.cat([torch.zeros(n, 2, dtype=xi.dtype, device=xi.device), d], dim=1)
            return self._project_subset(e, xi)

        G_b = G[2:]
        viol_b = xi @ G_b.T - d
        max_v, idx_b = viol_b.max(dim=1)
        infeas = (max_v > 0.0) | (xi[:, 0] < 0.0) | (xi[:, 1] < 0.0)
        idx_in = torch.nonzero(infeas).squeeze(1)
        if idx_in.shape[0] == 0:
            return xi

        xi_i = xi.index_select(0, idx_in)
        d_i = d.index_select(0, idx_in)
        mv_i = max_v.index_select(0, idx_in)
        ib_i = idx_b.index_select(0, idx_in)
        Gm = G_b.index_select(0, ib_i)
        xi_safe = torch.clamp(xi_i.abs(), min=1.0e-30)
        W = xi_safe * xi_safe
        gwg = torch.clamp((Gm * Gm * W).sum(dim=1, keepdim=True), min=1.0e-300)
        x_try = torch.where(
            (mv_i > 0.0).unsqueeze(1),
            xi_i - (mv_i.unsqueeze(1) / gwg) * (Gm * W),
            xi_i,
        )

        still_bad = (
            (x_try[:, 0] < -1e-12)
            | (x_try[:, 1] < -1e-12)
            | ((x_try @ G_b.T - d_i) > 1e-12).any(dim=1)
        )
        bad_rel = torch.nonzero(still_bad).squeeze(1)
        if bad_rel.shape[0] > 0:
            db = d_i.index_select(0, bad_rel)
            eb = torch.cat(
                [torch.zeros(bad_rel.shape[0], 2, dtype=xi.dtype, device=xi.device), db],
                dim=1,
            )
            proj_bad = self._project_subset(eb, xi_i.index_select(0, bad_rel))
            x_try.index_copy_(0, bad_rel, proj_bad)

        out = xi.clone()
        out.index_copy_(0, idx_in, x_try)
        return out

    def project_and_decode(self, b: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        n = xi.shape[0]
        if n <= 32:
            return self.xi_to_n(b, self.feasible_xi(b, xi)).clamp(min=0.0)

        b_t = b.to(xi.dtype)
        A_nb_T = self.A_nonbasic.to(xi.dtype).T
        A_bi_T = self.A_basic_inv.to(xi.dtype).T
        G_b = self.proj_G.to(xi.dtype)[2:]

        n_basic = (b_t - xi @ A_nb_T) @ A_bi_T
        max_v, idx_b = (-n_basic).max(dim=1)
        infeas = (max_v > 0.0) | (xi[:, 0] < 0.0) | (xi[:, 1] < 0.0)
        idx_in = torch.nonzero(infeas).squeeze(1)
        if idx_in.shape[0] == 0:
            out_n = torch.empty(n, 5, device=xi.device, dtype=xi.dtype)
            out_n.index_copy_(1, self.nonbasic_idx_t, xi)
            out_n.index_copy_(1, self.basic_idx_t, n_basic)
            return out_n.clamp(min=0.0)

        xi_i = xi.index_select(0, idx_in)
        b_i = b_t.index_select(0, idx_in)
        mv_i = max_v.index_select(0, idx_in)
        ib_i = idx_b.index_select(0, idx_in)
        Gm = G_b.index_select(0, ib_i)
        xi_safe = torch.clamp(xi_i.abs(), min=1.0e-30)
        W = xi_safe * xi_safe
        gwg = torch.clamp((Gm * Gm * W).sum(dim=1, keepdim=True), min=1.0e-300)
        x_try = torch.where(
            (mv_i > 0.0).unsqueeze(1),
            xi_i - (mv_i.unsqueeze(1) / gwg) * (Gm * W),
            xi_i,
        )

        nb_try = (b_i - x_try @ A_nb_T) @ A_bi_T
        still_bad = (
            (x_try[:, 0] < -1e-12)
            | (x_try[:, 1] < -1e-12)
            | (nb_try < -1e-12).any(dim=1)
        )
        bad_rel = torch.nonzero(still_bad).squeeze(1)
        if bad_rel.shape[0] > 0:
            b_bad = b_i.index_select(0, bad_rel)
            db = b_bad @ A_bi_T
            eb = torch.cat(
                [torch.zeros(bad_rel.shape[0], 2, dtype=xi.dtype, device=xi.device), db],
                dim=1,
            )
            proj_bad = self._project_subset(eb, xi_i.index_select(0, bad_rel))
            x_try.index_copy_(0, bad_rel, proj_bad)
            nb_try.index_copy_(0, bad_rel, (b_bad - proj_bad @ A_nb_T) @ A_bi_T)

        xi_out = xi.clone()
        xi_out.index_copy_(0, idx_in, x_try)
        nb_out = n_basic.clone()
        nb_out.index_copy_(0, idx_in, nb_try)
        out_n = torch.empty(n, 5, device=xi.device, dtype=xi.dtype)
        out_n.index_copy_(1, self.nonbasic_idx_t, xi_out)
        out_n.index_copy_(1, self.basic_idx_t, nb_out)
        return out_n.clamp(min=0.0)

    def xi_to_n(self, b: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        b_t = b.to(xi.dtype)
        n = torch.zeros(xi.shape[0], 5, device=xi.device, dtype=xi.dtype)
        n_basic = (b_t - xi @ self.A_nonbasic.to(xi.dtype).T) @ self.A_basic_inv.to(xi.dtype).T
        n = n.index_copy(1, self.nonbasic_idx_t, xi)
        n = n.index_copy(1, self.basic_idx_t, n_basic)
        return n

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        xi, _region = self._xi_and_region(x_raw, skip_closed_form=False)
        return xi

    @torch.jit.export
    def predict_n(self, x_raw: torch.Tensor) -> torch.Tensor:
        x64 = x_raw.to(torch.float64)
        b64 = self.z_to_b(x64[:, :2])
        xi, region = self._xi_and_region(x64, skip_closed_form=False)
        xi64 = self.face_xi(b64, xi.to(torch.float64), region)
        return self.project_and_decode(b64, xi64)

    @torch.jit.export
    def predict_from_species(self, n: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
        z, s_b = self.n_to_z_and_scale(n)
        T_col = T.to(torch.float64).reshape(-1, 1)
        n_hat = self.predict_n(torch.cat([z, T_col], dim=1))
        return s_b * n_hat


class PiecewiseExpertNetworkHybrid(PiecewiseExpertNetwork):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for expert in self.experts:
            expert.net = expert.net.float()
        self.register_buffer("x_mean32", self.x_mean.float())
        self.register_buffer("x_std32", self.x_std.float())

    @staticmethod
    def augment32(x: torch.Tensor) -> torch.Tensor:
        x32 = x.to(torch.float32)
        return torch.cat([x32[:, 2:3], 1.0 / x32[:, 2:3], x32[:, 0:2]], dim=1)

    def _xi_and_region(
        self,
        x_raw: torch.Tensor,
        skip_closed_form: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feat32 = (self.augment32(x_raw) - self.x_mean32) / self.x_std32
        region, lams64 = self.route(x_raw)
        out64 = self._dispatch_experts(feat32, lams64, region, skip_closed_form)
        return out64, region

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        return self.predict_n(x_raw)

    @classmethod
    def from_full_precision(cls, model: PiecewiseExpertNetwork) -> "PiecewiseExpertNetworkHybrid":
        hidden = model.experts[0].net[0].out_features
        n_layers = sum(isinstance(m, nn.SiLU) for m in model.experts[0].net)
        hybrid = cls(
            hidden=hidden,
            n_layers=n_layers,
            x_mean=model.x_mean.detach().cpu(),
            x_std=model.x_std.detach().cpu(),
            A=model.A.detach().cpu(),
            A_basic_inv=model.A_basic_inv.detach().cpu(),
            A_nonbasic=model.A_nonbasic.detach().cpu(),
            P0=model.P0.detach().cpu(),
            basis=model.basis.detach().cpu(),
            basic_idx_t=model.basic_idx_t.detach().cpu(),
            nonbasic_idx_t=model.nonbasic_idx_t.detach().cpu(),
            gas_table=InvariantGasTable(
                g=model.gas_table.g_tab.detach().cpu(),
                h=model.gas_table.h_tab.detach().cpu(),
                theta_tilde=model.gas_table.theta_tilde.detach().cpu(),
                u_max=model.gas_table.u_max.detach().cpu(),
            ),
        )
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        hybrid.load_state_dict(state, strict=False)
        hybrid.x_mean32.copy_(hybrid.x_mean.float())
        hybrid.x_std32.copy_(hybrid.x_std.float())
        return hybrid.eval()


def log_space_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-14,
    masked: bool = True,
) -> torch.Tensor:
    if not masked:
        diff = torch.log10(pred.clamp(min=0.0) + eps) - torch.log10(target.clamp(min=0.0) + eps)
        return (diff * diff).sum(dim=-1).mean()
    lp = torch.log10(pred.clamp(min=eps))
    lt = torch.log10(target.clamp(min=eps))
    active = (pred > eps) | (target > eps)
    sq = torch.where(active, (lp - lt) ** 2, torch.zeros_like(lp))
    return sq.sum() / active.sum().clamp(min=1)
