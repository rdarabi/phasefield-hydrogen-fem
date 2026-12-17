#!/usr/bin/env python
"""Staggered finite-element phase-field solver for hydrogen-assisted fracture.

Reference solver for the single-edge-notched tension (SENT) benchmark of
"A graph neural network phase-field framework for thermo-chemo-mechanical hydrogen-assisted
fracture" (Darabi and Haghdadi). It minimises the same discrete energy as the GNN solver:

* plane strain, AT1 phase field with the volumetric--deviatoric split (Amor et al.),
* linear triangles with one-point quadrature (element-mean damage),
* irreversibility d >= d_n, smeared pre-crack d0 = 1 on the nodes of the elements crossed by the
  crack line,
* displacement problem: Newton's method (sparse direct solver),
* phase-field problem: bound-constrained QP solved with a primal--dual active-set method,
* over-relaxed alternate minimisation (factor 1.8 after 20 iterations, Farrell & Maurini 2017),
* stress-assisted hydrogen diffusion (backward Euler, C = C_env on the outer boundary and on
  crack faces with d >= d_cr) and Langmuir--McLean toughness degradation
  Gc(C) = f_H Gc(0), f_H = 1 - chi * theta, advanced explicitly after each converged load step.

Units: mm, N, MPa, s, K; concentrations in wt ppm.

Usage:
    python fe_pf_hydrogen.py --cenv 0.5 --gc 2.7 --T 300 --out results/fe_C0.5_T300
    python fe_pf_hydrogen.py --cenv 0   --gc 2.7 --T 300 --out results/fe_C0_T300
    python fe_pf_hydrogen.py --mesh "" --n 60 --steps 5 --umax 0.05 --out test   # quick test mesh

Output: <out>_history.csv (one row per load step) and <out>_stepNNN.npz (fields: P, tri, U, d, C,
fH, sigma_h). Interrupted runs resume from the last step file and from <out>_ckpt.npz, which is
written every 50 staggered iterations.
"""
import argparse, time, sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

R_GAS_J = 8.314462618
R_GAS_NMM = R_GAS_J * 1.0e3
M_H = 1.00794


# ----------------------------------------------------------------------------- mesh
def _read_gmsh41(path):
    """Minimal reader for gmsh 4.1 ASCII files: nodes and 3-node triangles."""
    with open(path) as fh:
        lines = fh.read().split("\n")
    i = lines.index("$Nodes")
    nblocks, nnodes = map(int, lines[i + 1].split()[:2])
    k = i + 2; tags = []; xyz = []
    for _ in range(nblocks):
        _, _, _, n = map(int, lines[k].split()); k += 1
        tags += [int(lines[k + j]) for j in range(n)]; k += n
        xyz += [list(map(float, lines[k + j].split()[:2])) for j in range(n)]; k += n
    i = lines.index("$Elements")
    nblocks = int(lines[i + 1].split()[0]); k = i + 2; tri = []
    for _ in range(nblocks):
        _, _, etype, n = map(int, lines[k].split()); k += 1
        if etype == 2:
            tri += [list(map(int, lines[k + j].split()[1:4])) for j in range(n)]
        k += n
    tags = np.asarray(tags); P = np.asarray(xyz)
    pos = -np.ones(tags.max() + 1, dtype=np.int64); pos[tags] = np.arange(len(tags))
    return P, pos[np.asarray(tri, dtype=np.int64)]


def load_mesh(path):
    try:
        import meshio
        m = meshio.read(path)
        P = m.points[:, :2].astype(float)
        tri = np.concatenate([c.data for c in m.cells if c.type == "triangle"]).astype(np.int64)
    except ImportError:
        P, tri = _read_gmsh41(path)
    used = np.unique(tri)
    remap = -np.ones(len(P), dtype=np.int64); remap[used] = np.arange(len(used))
    return P[used], remap[tri]


def structured_mesh(n, x0=-0.5, x1=0.5, refine=None):
    """Structured test mesh on [x0,x1]^2, optionally graded towards y = 0 (refine = min h)."""
    if refine is None:
        y = np.linspace(x0, x1, n + 1)
    else:
        # geometric grading of y towards 0
        half = np.linspace(0, 1, n // 2 + 1) ** 2 * (x1)
        half = np.maximum(half, np.arange(n // 2 + 1) * refine)
        half = np.minimum.accumulate(half[::-1])[::-1]
        half = half / half[-1] * x1
        y = np.concatenate([-half[::-1], half[1:]])
    x = np.linspace(x0, x1, n + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    P = np.c_[X.ravel(), Y.ravel()]
    ny = len(y) - 1
    idx = lambda i, j: i * (ny + 1) + j
    tri = []
    for i in range(n):
        for j in range(ny):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            tri += [[a, b, c], [a, c, d]] if (i + j) % 2 == 0 else [[a, b, d], [b, c, d]]
    return P, np.asarray(tri, dtype=np.int64)


def seg_tri_intersect(p, q, A, B, C):
    """True if segment pq intersects triangle ABC (2D, inclusive)."""
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    def on_seg(a, b, c):
        return min(a[0], b[0]) - 1e-14 <= c[0] <= max(a[0], b[0]) + 1e-14 and \
               min(a[1], b[1]) - 1e-14 <= c[1] <= max(a[1], b[1]) + 1e-14
    def seg_seg(a, b, c, d):
        o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
        if o1 * o2 < 0 and o3 * o4 < 0:
            return True
        return (abs(o1) < 1e-14 and on_seg(a, b, c)) or (abs(o2) < 1e-14 and on_seg(a, b, d)) or \
               (abs(o3) < 1e-14 and on_seg(c, d, a)) or (abs(o4) < 1e-14 and on_seg(c, d, b))
    def inside(pt):
        d1, d2, d3 = orient(A, B, pt), orient(B, C, pt), orient(C, A, pt)
        neg = d1 < 0 or d2 < 0 or d3 < 0; pos = d1 > 0 or d2 > 0 or d3 > 0
        return not (neg and pos)
    return inside(p) or inside(q) or seg_seg(p, q, A, B) or seg_seg(p, q, B, C) or seg_seg(p, q, C, A)


# ----------------------------------------------------------------------------- solver
class FEPhaseField:
    def __init__(self, P, tri, E, nu, Gc, ell, crack=((-0.5, 0.0), (0.0, 0.0))):
        self.P, self.tri = P, tri
        self.nn, self.ne = len(P), len(tri)
        self.E, self.nu, self.Gc0, self.ell = E, nu, Gc, ell
        lam = E * nu / ((1 + nu) * (1 - 2 * nu)); mu = E / (2 * (1 + nu))
        self.mu, self.K = mu, lam + 2.0 * mu / 3.0
        self.cw = 8.0 / 3.0
        x, y = P[tri, 0], P[tri, 1]
        b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1)
        c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)
        two_a = x[:, 0] * b[:, 0] + x[:, 1] * b[:, 1] + x[:, 2] * b[:, 2]
        self.area = 0.5 * np.abs(two_a)
        self.dNx, self.dNy = b / two_a[:, None], c / two_a[:, None]
        # B matrix (E, 3, 6): dofs [u0 v0 u1 v1 u2 v2]; strains [e11 e22 2e12]
        Bm = np.zeros((self.ne, 3, 6))
        Bm[:, 0, 0::2] = self.dNx; Bm[:, 1, 1::2] = self.dNy
        Bm[:, 2, 0::2] = self.dNy; Bm[:, 2, 1::2] = self.dNx
        self.B = Bm
        dofs = np.zeros((self.ne, 6), dtype=np.int64)
        dofs[:, 0::2] = 2 * tri; dofs[:, 1::2] = 2 * tri + 1
        self.dofs = dofs
        self.rows_u = np.repeat(dofs, 6, axis=1).ravel(); self.cols_u = np.tile(dofs, (1, 6)).ravel()
        # scalar operators
        self.rows_s = np.repeat(tri, 3, axis=1).ravel(); self.cols_s = np.tile(tri, (1, 3)).ravel()
        ke = (np.einsum("ei,ej->eij", self.dNx, self.dNx) + np.einsum("ei,ej->eij", self.dNy, self.dNy)) \
            * self.area[:, None, None]
        self.Kd = sp.csr_matrix((ke.ravel(), (self.rows_s, self.cols_s)), shape=(self.nn, self.nn))
        self.Pavg = sp.csr_matrix((np.full(3 * self.ne, 1.0 / 3.0), (np.repeat(np.arange(self.ne), 3), tri.ravel())),
                                  shape=(self.ne, self.nn))
        # pre-crack nodes
        p, q = crack
        cn = [t for t, (A, Bv, C) in enumerate(P[tri]) if seg_tri_intersect(p, q, A, Bv, C)]
        self.crack_nodes = np.unique(tri[cn].ravel()) if cn else np.zeros(0, np.int64)
        yb, yt = P[:, 1].min(), P[:, 1].max()
        self.bottom = np.where(np.abs(P[:, 1] - yb) < 1e-9)[0]
        self.top = np.where(np.abs(P[:, 1] - yt) < 1e-9)[0]

    # strains and split ------------------------------------------------------
    def strains(self, U):
        return np.einsum("eij,ej->ei", self.B, U[self.dofs])        # [e11, e22, g12]

    def split(self, eps, dbar):
        e11, e22, g12 = eps.T
        tr = e11 + e22
        ek = tr / 3.0
        d11, d22, d33 = e11 - ek, e22 - ek, -ek
        trp, trn = np.maximum(tr, 0.0), np.minimum(tr, 0.0)
        psi_p = 0.5 * self.K * trp ** 2 + self.mu * (d11 ** 2 + d22 ** 2 + d33 ** 2 + 0.5 * g12 ** 2)
        psi_n = 0.5 * self.K * trn ** 2
        g = (1.0 - dbar) ** 2
        return psi_p, psi_n, g, tr

    def stress_tangent(self, eps, dbar):
        e11, e22, g12 = eps.T
        tr = e11 + e22
        ek = tr / 3.0
        g = (1.0 - dbar) ** 2 + 1e-7          # small residual stiffness keeps K regular
        Hp = (tr > 0).astype(float)
        gv = g * Hp + (1 - Hp)                                  # factor on the volumetric part
        s11 = gv * self.K * tr + g * 2 * self.mu * (e11 - ek)
        s22 = gv * self.K * tr + g * 2 * self.mu * (e22 - ek)
        s12 = g * self.mu * g12
        sig = np.stack([s11, s22, s12], 1)
        # tangent in Voigt [e11 e22 g12]
        m = np.array([1.0, 1.0, 0.0])
        Pdev = np.array([[2 / 3, -1 / 3, 0], [-1 / 3, 2 / 3, 0], [0, 0, 0.5]])
        C = (gv * self.K)[:, None, None] * np.outer(m, m)[None] + (g * 2 * self.mu)[:, None, None] * Pdev[None]
        return sig, C, tr

    # displacement subproblem -------------------------------------------------
    def solve_u(self, U, Ubar, d, tol=1e-10, maxit=25):
        """Newton for the piecewise-quadratic stored energy; exact once the tension/compression
        pattern of the elements no longer changes."""
        dbar = self.Pavg @ d
        fixed = np.zeros(2 * self.nn, bool); val = np.zeros(2 * self.nn)
        fixed[2 * self.bottom] = fixed[2 * self.bottom + 1] = True
        fixed[2 * self.top] = fixed[2 * self.top + 1] = True
        val[2 * self.top + 1] = Ubar
        U = U.copy(); U[fixed] = val[fixed]
        free = ~fixed
        pattern = None
        for it in range(maxit):
            eps = self.strains(U)
            sig, C, tr = self.stress_tangent(eps, dbar)
            new_pattern = tr > 0
            if pattern is not None and np.array_equal(new_pattern, pattern):
                break
            pattern = new_pattern
            fe = np.einsum("eki,ek->ei", self.B, sig) * self.area[:, None]
            f = np.bincount(self.dofs.ravel(), weights=fe.ravel(), minlength=2 * self.nn)
            r = f[free]
            if np.linalg.norm(r) <= tol * max(1.0, np.linalg.norm(f[fixed])):
                break
            ke = np.einsum("eki,ekl,elj->eij", self.B, C, self.B) * self.area[:, None, None]
            Kt = sp.csr_matrix((ke.ravel(), (self.rows_u, self.cols_u)), shape=(2 * self.nn,) * 2)
            lu = spla.splu(Kt[free][:, free].tocsc(), permc_spec="MMD_AT_PLUS_A",
                           options=dict(SymmetricMode=True))
            U[free] += lu.solve(-r)
        return U

    def reaction(self, U, d):
        dbar = self.Pavg @ d
        sig, _, _ = self.stress_tangent(self.strains(U), dbar)
        fe = np.einsum("eki,ek->ei", self.B, sig) * self.area[:, None]
        f = np.bincount(self.dofs.ravel(), weights=fe.ravel(), minlength=2 * self.nn)
        return f[2 * self.top + 1].sum()

    # damage subproblem: bound-constrained convex QP by a primal-dual active set method
    def solve_d(self, U, d_lo, fH_elem, d0):
        dbar0 = self.Pavg @ d0
        psi_p, _, _, _ = self.split(self.strains(U), dbar0)
        Gc_e = self.Gc0 * fH_elem
        A_e = self.area
        # energy(d) = sum_e A_e [ (1-dbar)^2 psi_p + Gc_e/(cw l) (dbar + l^2 |grad d|^2) ]
        H = self.Pavg.T @ sp.diags(2.0 * A_e * psi_p) @ self.Pavg
        ke = ((np.einsum("ei,ej->eij", self.dNx, self.dNx) + np.einsum("ei,ej->eij", self.dNy, self.dNy))
              * (A_e * 2.0 * Gc_e * self.ell / self.cw)[:, None, None])
        Kg = sp.csr_matrix((ke.ravel(), (self.rows_s, self.cols_s)), shape=(self.nn, self.nn))
        Amat = (H + Kg).tocsr()
        bvec = self.Pavg.T @ (A_e * (2.0 * psi_p - Gc_e / (self.cw * self.ell)))
        lo, hi = d_lo, np.ones(self.nn)
        d = np.clip(d0, lo, hi)
        cdiag = np.maximum(Amat.diagonal(), 1e-30)
        act_lo = act_hi = None
        for it in range(100):
            lam = Amat @ d - bvec
            new_lo = (lam - cdiag * (d - lo)) > 0
            new_hi = (-lam + cdiag * (d - hi)) > 0
            new_hi &= ~new_lo
            if act_lo is not None and np.array_equal(new_lo, act_lo) and np.array_equal(new_hi, act_hi):
                break
            act_lo, act_hi = new_lo, new_hi
            d = d.copy(); d[act_lo] = lo[act_lo]; d[act_hi] = hi[act_hi]
            free = ~(act_lo | act_hi)
            if free.any():
                rhs = bvec[free] - Amat[free][:, ~free] @ d[~free]
                d[free] = spla.spsolve(Amat[free][:, free].tocsc(), rhs)
        return np.clip(d, lo, hi)

    def energy(self, U, d, fH_elem):
        dbar = self.Pavg @ d
        psi_p, psi_n, g, _ = self.split(self.strains(U), dbar)
        gx = np.einsum("ei,ei->e", self.dNx, d[self.tri]); gy = np.einsum("ei,ei->e", self.dNy, d[self.tri])
        Gc_e = self.Gc0 * fH_elem
        E_el = np.sum(self.area * (g * psi_p + psi_n))
        E_fr = np.sum(self.area * Gc_e / (self.cw * self.ell) * (dbar + self.ell ** 2 * (gx ** 2 + gy ** 2)))
        return E_el, E_fr

    def sigma_h_elem(self, U, d):
        dbar = self.Pavg @ d
        _, _, g, tr = self.split(self.strains(U), dbar)
        return g * self.K * np.maximum(tr, 0) + self.K * np.minimum(tr, 0)


# ----------------------------------------------------------------------------- hydrogen
class Transport:
    def __init__(self, fe, D, VH, T):
        self.fe, self.D, self.beta = fe, D, VH / (R_GAS_NMM * T)
        self.M = np.bincount(fe.tri.ravel(), weights=np.repeat(fe.area / 3.0, 3), minlength=fe.nn)

    def step(self, C, sig_e, dt, fixed, Cenv):
        fe = self.fe
        s_n = np.bincount(fe.tri.ravel(), weights=np.repeat(sig_e * fe.area / 3.0, 3), minlength=fe.nn) / self.M
        s3 = s_n[fe.tri]
        gx = np.einsum("ei,ei->e", fe.dNx, s3); gy = np.einsum("ei,ei->e", fe.dNy, s3)
        proj = fe.dNx * gx[:, None] + fe.dNy * gy[:, None]                       # grad N_a . grad sigma
        ke = (self.beta * proj * fe.area[:, None] / 3.0)[:, :, None] * np.ones((1, 1, 3))
        Ks = sp.csr_matrix((ke.ravel(), (fe.rows_s, fe.cols_s)), shape=(fe.nn, fe.nn))
        A = (sp.diags(self.M / dt) + self.D * (fe.Kd - Ks)).tocsr()
        C = C.copy(); C[fixed] = Cenv
        free = np.ones(fe.nn, bool); free[fixed] = False
        rhs = self.M[free] / dt * C[free] - A[free][:, fixed] @ C[fixed]
        C[free] = spla.spsolve(A[free][:, free].tocsc(), rhs)
        return np.maximum(C, 0.0)


def fH_of(C_nodal, fe, chi, dgb, T, Mhost, floor=1e-3):
    Ce = fe.Pavg @ C_nodal
    Cx = np.clip(Ce, 0, None) * 1e-6 * Mhost / M_H
    k = np.exp(-dgb / (R_GAS_J * T))
    theta = Cx / (Cx + k)
    return np.maximum(1.0 - chi * theta, floor)


# ----------------------------------------------------------------------------- driver
def run(args):
    t0 = time.time()
    if args.mesh:
        P, tri = load_mesh(args.mesh)
    else:
        P, tri = structured_mesh(args.n, refine=args.hmin)
    E, nu = 210000.0, 0.3
    s = np.sqrt(E * args.ell / args.gc)                    # 1/mm: U_hat = s * U
    fe = FEPhaseField(P, tri, E, nu, args.gc, args.ell)
    hmin = np.sqrt(2 * fe.area.min())
    print(f"nodes={fe.nn} elems={fe.ne} h_min~{hmin*1e3:.2f} um  l={args.ell} mm  s={s:.2f}/mm  "
          f"crack nodes={fe.crack_nodes.size}", flush=True)
    D = args.D * np.exp(-args.QD / R_GAS_J * (1.0 / args.T - 1.0 / 300.0))
    H = args.cenv > 0
    tr = Transport(fe, D, args.VH, args.T)
    yb, yt = P[:, 1].min(), P[:, 1].max(); xl, xr = P[:, 0].min(), P[:, 0].max()
    env = np.where((np.abs(P[:, 1] - yb) < 1e-9) | (np.abs(P[:, 1] - yt) < 1e-9) |
                   (np.abs(P[:, 0] - xl) < 1e-9) | (np.abs(P[:, 0] - xr) < 1e-9))[0]
    d = np.zeros(fe.nn); d[fe.crack_nodes] = 1.0
    U = np.zeros(2 * fe.nn)
    C = np.full(fe.nn, args.cenv)
    fH = fH_of(C, fe, args.chi, args.dgb, args.T, args.Mhost) if H else np.ones(fe.ne)
    rows = []
    k0 = 1
    import glob as _glob, os as _os
    done = sorted(_glob.glob(f"{args.out}_step*.npz"))
    if done and _os.path.exists(f"{args.out}_history.csv"):
        z = np.load(done[-1]); U, d, C, fH = z["U"], z["d"], z["C"], z["fH"]
        rows = np.atleast_2d(np.loadtxt(f"{args.out}_history.csv", delimiter=",", skiprows=1)).tolist()
        k0 = int(done[-1].split("_step")[-1][:3]) + 1
        rows = rows[:k0 - 1]
        print(f"resuming after step {k0 - 1}", flush=True)
        if len(rows) >= 2 and rows[-1][4] > 0.95 and rows[-2][4] > 0.95:
            print("already finished"); return
    hdr = "U_hat,u_um,F_Nmm,F_clapeyron,a_mm,Cmax_over_Cenv,fH_min,sigma_h_max_MPa,stagger_iters,time_s"
    err = 0.0
    for k in range(k0, args.steps + 1):
        Uhat = args.umax * k / args.steps
        Ubar = Uhat / s
        d_n = d.copy()
        it0 = 1
        ck = f"{args.out}_ckpt.npz"
        if _os.path.exists(ck):
            zc = np.load(ck)
            if int(zc["k"]) == k:
                U, d, d_n, it0 = zc["U"], zc["d"], zc["d_n"], int(zc["it"]) + 1
                print(f"  resuming step {k} at iteration {it0}", flush=True)
        for it in range(it0, args.maxit + 1):
            if it % 50 == 0:
                np.savez(ck, k=k, U=U, d=d, d_n=d_n, it=it)
                print(f"  step {k} it {it} err {err:.1e} a {(P[d >= 0.95, 0].max() + 0.5) if (d >= 0.95).any() else 0:.3f}", flush=True)
            U = fe.solve_u(U, Ubar, d)
            d_new = fe.solve_d(U, d_n, fH, d)
            err = np.max(np.abs(d_new - d))
            # over-relaxed alternate minimisation (accelerates unstable crack propagation)
            d = np.clip(d + (args.omega if it > 20 else 1.0) * (d_new - d), d_n, 1.0) if err >= args.tol else d_new
            if err < args.tol:
                break
        if _os.path.exists(ck):
            _os.remove(ck)
        F = fe.reaction(fe.solve_u(U, Ubar, d), d)
        Eel, Efr = fe.energy(U, d, fH)
        F_clap = 2 * Eel / Ubar
        cracked = d >= 0.95
        a = (P[cracked, 0].max() + 0.5) if cracked.any() else 0.0
        sig = fe.sigma_h_elem(U, d)
        if H:
            fixed = np.unique(np.concatenate([env, np.where(d >= args.dcr)[0]]))
            C = tr.step(C, sig, args.dt, fixed, args.cenv)
            fH = fH_of(C, fe, args.chi, args.dgb, args.T, args.Mhost)
        rows.append([Uhat, Ubar * 1e3, F, F_clap, a, (C.max() / args.cenv) if H else 0.0, fH.min(),
                     sig.max(), it, time.time() - t0])
        print(("step %2d  " % k) + "U_hat=%.3f  u=%.3f um  F=%.1f N/mm (Clapeyron %.1f)  a=%.3f mm  "
              "Cmax/Cenv=%.2f  fHmin=%.3f  sh_max=%.0f MPa  iters=%d  t=%.0fs" % tuple(rows[-1]), flush=True)
        np.savez_compressed(f"{args.out}_step{k:03d}.npz", P=P, tri=tri, U=U, d=d, C=C, fH=fH, sigma_h=sig)
        np.savetxt(f"{args.out}_history.csv", np.array(rows), delimiter=",", header=hdr, comments="")
        if a > 0.95 and k > 1 and rows[-2][4] > 0.95:
            break
        if args.stop_a and a > args.stop_a:
            print(f"crack running (a = {a:.3f} mm): stop", flush=True)
            break
    np.savetxt(f"{args.out}_history.csv", np.array(rows), delimiter=",",
               header="U_hat,u_um,F_Nmm,F_clapeyron,a_mm,Cmax_over_Cenv,fH_min,sigma_h_max_MPa,stagger_iters,time_s",
               comments="")
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="TensionPlate.msh")
    ap.add_argument("--n", type=int, default=100, help="structured test mesh (when --mesh '')")
    ap.add_argument("--hmin", type=float, default=None)
    ap.add_argument("--gc", type=float, default=2.7)
    ap.add_argument("--ell", type=float, default=0.01)
    ap.add_argument("--cenv", type=float, default=0.5)
    ap.add_argument("--T", type=float, default=300.0)
    ap.add_argument("--D", type=float, default=0.0127)
    ap.add_argument("--QD", type=float, default=5690.0)
    ap.add_argument("--VH", type=float, default=2000.0)
    ap.add_argument("--chi", type=float, default=0.89)
    ap.add_argument("--dgb", type=float, default=30.0e3)
    ap.add_argument("--Mhost", type=float, default=55.845)
    ap.add_argument("--dcr", type=float, default=0.95)
    ap.add_argument("--dt", type=float, default=10.0)
    ap.add_argument("--umax", type=float, default=0.2)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--maxit", type=int, default=10000)
    ap.add_argument("--omega", type=float, default=1.8, help="over-relaxation of the alternate minimisation")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--out", default="fe")
    ap.add_argument("--stop_a", type=float, default=0.0, help="stop after the first step with a > stop_a (0 = off)")
    run(ap.parse_args())
