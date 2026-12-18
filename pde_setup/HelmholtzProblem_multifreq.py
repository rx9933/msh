# HelmholtzProblem_multifreq.py

import dolfin as dl
import sys, os
import numpy as np

from hippylib.modeling import PDEProblem
from hippylib.algorithms.linSolvers import PETScLUSolver
from hippylib import STATE, PARAMETER, ADJOINT
import hippylib as hp


class PML:
    def __init__(self, mesh, box, box_pml, A):
        t = [None] * 4
        for i in range(4):
            t[i] = box_pml[i] - box[i]
            if abs(t[i]) < dl.DOLFIN_EPS:
                t[i] = 1.0

        self.sigma_x = dl.Expression(
            "(x[0]<xL)*A*(x[0]-xL)*(x[0]-xL)/(tL*tL) + (x[0]>xR)*A*(x[0]-xR)*(x[0]-xR)/(tR*tR)",
            xL=box[0], xR=box[2], A=A, tL=t[0], tR=t[2], degree=2,
        )
        self.sigma_y = dl.Expression(
            "(x[1]<yB)*A*(x[1]-yB)*(x[1]-yB)/(tB*tB) + (x[1]>yT)*A*(x[1]-yT)*(x[1]-yT)/(tT*tT)",
            yB=box[1], yT=box[3], A=A, tB=t[1], tT=t[3], degree=2,
        )

        physical_domain = dl.AutoSubDomain(
            lambda x, on_boundary: (
                x[0] >= box[0] and x[0] <= box[2] and x[1] >= box[1] and x[1] <= box[3]
            )
        )

        cell_marker = dl.MeshFunction("size_t", mesh, mesh.geometry().dim())
        cell_marker.set_all(0)
        physical_domain.mark(cell_marker, 1)
        self.dx = dl.Measure("dx", subdomain_data=cell_marker)


class SingleSourceHelmholtzProblem(PDEProblem):
    def __init__(self, Vh, sources_loc, wave_number, pml, dirichlet_bcs=None):
        self.Vh = Vh
        self.wave_number = wave_number[0] if isinstance(wave_number, (list, tuple, np.ndarray)) else wave_number
        self.freq_key = float(self.wave_number)
        self.PML = pml
        self.dirichlet_bcs = dirichlet_bcs

        sources_list = [sources_loc] if isinstance(sources_loc, dl.Point) else list(sources_loc)
        self.n_sources = len(sources_list)

        self.rhs_fwd = self.generate_state()
        for source in sources_list:
            ps0 = dl.PointSource(self.Vh[STATE].sub(0), source, 1.0)
            ps0.apply(self.rhs_fwd)

        self.A = None
        self.At = None
        self.C = None
        self.Wmu = None
        self.Wmm = None
        self.Wuu = None

        self.solver_fwd = self._createSolver()
        self.solver_adj = self._createSolver()
        self.solver_fwd_inc = self._createSolver()
        self.solver_adj_inc = self._createSolver()

        self._fwd_operator_key = None
        self._adj_operator_key = None
        self.factorization_builds = {"forward": 0, "adjoint": 0}
        self.factorization_reuses = {"forward": 0, "adjoint": 0}

        self.KKT = {}
        self._warned_blocks = set()

    def varf_handler(self, u, m, p):
        k = self.wave_number * dl.exp(m)
        ksquared = k**2

        sigma_x = self.PML.sigma_x
        sigma_y = self.PML.sigma_y

        Kr = ksquared - sigma_x * sigma_y
        Ki = -k * (sigma_x + sigma_y)

        Dr_xx = (ksquared + sigma_x * sigma_y) / (ksquared + sigma_x * sigma_x)
        Dr_yy = (ksquared + sigma_x * sigma_y) / (ksquared + sigma_y * sigma_y)
        Di_xx = k * (sigma_x - sigma_y) / (ksquared + sigma_x * sigma_x)
        Di_yy = k * (sigma_y - sigma_x) / (ksquared + sigma_y * sigma_y)

        Dr = dl.as_matrix([[Dr_xx, dl.Constant(0.0)], [dl.Constant(0.0), Dr_yy]])
        Di = dl.as_matrix([[Di_xx, dl.Constant(0.0)], [dl.Constant(0.0), Di_yy]])

        u1, u2 = dl.split(u)
        p1, p2 = dl.split(p)

        form_r = (
            dl.inner(dl.grad(u1), dl.grad(p1)) * self.PML.dx(1)
            - ksquared * u1 * p1 * self.PML.dx(1)
        )
        form_i = (
            -dl.inner(dl.grad(u2), dl.grad(p2)) * self.PML.dx(1)
            + ksquared * u2 * p2 * self.PML.dx(1)
        )
        form_pml_r = (
            dl.inner(Dr * dl.grad(u1), dl.grad(p1)) * self.PML.dx(0)
            + dl.inner(Di * dl.grad(u2), dl.grad(p1)) * self.PML.dx(0)
            - Kr * u1 * p1 * self.PML.dx(0)
            - Ki * u2 * p1 * self.PML.dx(0)
        )
        form_pml_i = (
            -dl.inner(Dr * dl.grad(u2), dl.grad(p2)) * self.PML.dx(0)
            + dl.inner(Di * dl.grad(u1), dl.grad(p2)) * self.PML.dx(0)
            + Kr * u2 * p2 * self.PML.dx(0)
            - Ki * u1 * p2 * self.PML.dx(0)
        )
        return form_r + form_i + form_pml_r + form_pml_i

    def generate_state(self):
        return dl.Function(self.Vh[STATE]).vector()

    def generate_parameter(self):
        return dl.Function(self.Vh[PARAMETER]).vector()

    def init_parameter(self, m):
        dummy = self.generate_parameter()
        m.init(dummy.mpi_comm(), dummy.local_range())

    def solveFwd(self, state, x):
        u = dl.TrialFunction(self.Vh[STATE])
        m = hp.vector2Function(x[PARAMETER], self.Vh[PARAMETER])
        p = dl.TestFunction(self.Vh[ADJOINT])
        key = tuple(x[PARAMETER].get_local())
        if key != self._fwd_operator_key:
            A = dl.assemble(self.varf_handler(u, m, p))
            if self.dirichlet_bcs:
                for bc in self.dirichlet_bcs:
                    bc.apply(A, self.rhs_fwd)
            self.solver_fwd.set_operator(A)
            self._fwd_operator_key = key
            self.factorization_builds["forward"] += 1
        else:
            self.factorization_reuses["forward"] += 1
        self.solver_fwd.solve(state, self.rhs_fwd)

    def solveAdj(self, adj, x, adj_rhs):
        u = dl.TestFunction(self.Vh[STATE])
        m = hp.vector2Function(x[PARAMETER], self.Vh[PARAMETER])
        p = dl.TrialFunction(self.Vh[ADJOINT])
        key = tuple(x[PARAMETER].get_local())
        if key != self._adj_operator_key:
            Aadj = dl.assemble(self.varf_handler(u, m, p))
            if self.dirichlet_bcs:
                for bc in self.dirichlet_bcs:
                    bc.apply(Aadj)
            self.solver_adj.set_operator(Aadj)
            self._adj_operator_key = key
            self.factorization_builds["adjoint"] += 1
        else:
            self.factorization_reuses["adjoint"] += 1
        if self.dirichlet_bcs:
            for bc in self.dirichlet_bcs:
                bc.apply(adj_rhs)
        self.solver_adj.solve(adj, adj_rhs)

    def evalGradientParameter(self, x, out):
        u = hp.vector2Function(x[STATE], self.Vh[STATE])
        m = hp.vector2Function(x[PARAMETER], self.Vh[PARAMETER])
        p = hp.vector2Function(x[ADJOINT], self.Vh[ADJOINT])
        dm = dl.TestFunction(self.Vh[PARAMETER])
        res_form = self.varf_handler(u, m, p)
        out.zero()
        dl.assemble(dl.derivative(res_form, m, dm), tensor=out)

    def setLinearizationPoint(self, x, gn_approx):
        u = hp.vector2Function(x[STATE], self.Vh[STATE])
        m = hp.vector2Function(x[PARAMETER], self.Vh[PARAMETER])
        p = hp.vector2Function(x[ADJOINT], self.Vh[ADJOINT])
        x_fun = [u, m, p]

        f_form = self.varf_handler(u, m, p)
        g_form = [dl.derivative(f_form, x_fun[i]) for i in range(3)]

        self.A = dl.assemble(dl.derivative(g_form[ADJOINT], u))
        self.At = dl.assemble(dl.derivative(g_form[STATE], p))
        self.C = dl.assemble(dl.derivative(g_form[ADJOINT], m))

        if self.dirichlet_bcs:
            for bc in self.dirichlet_bcs:
                bc.apply(self.A)
                bc.apply(self.At)

        self.solver_fwd_inc.set_operator(self.A)
        self.solver_adj_inc.set_operator(self.At)

        if gn_approx:
            self.Wmu = None
            self.Wuu = None
            self.Wmm = None
        else:
            self.Wmu = dl.assemble(dl.derivative(g_form[PARAMETER], u))
            self.Wuu = dl.assemble(dl.derivative(g_form[STATE], u))
            self.Wmm = dl.assemble(dl.derivative(g_form[PARAMETER], m))

        self.KKT = {
            (STATE, STATE): self.Wuu,
            (PARAMETER, STATE): self.Wmu,
            (PARAMETER, PARAMETER): self.Wmm,
            (ADJOINT, STATE): self.A,
            (ADJOINT, PARAMETER): self.C,
            (STATE, ADJOINT): self.At,
            (PARAMETER, ADJOINT): self.C,
        }

    def solveIncremental(self, out, rhs, is_adj):
        if self.dirichlet_bcs:
            for bc in self.dirichlet_bcs:
                bc.apply(rhs)
        if is_adj:
            self.solver_adj_inc.solve(out, rhs)
        else:
            self.solver_fwd_inc.solve(out, rhs)

    def apply_ij(self, i, j, dir, out):
        if (i, j) in self.KKT and self.KKT[(i, j)] is not None:
            if (i, j) == (PARAMETER, ADJOINT):
                self.KKT[(ADJOINT, PARAMETER)].transpmult(dir, out)
            else:
                self.KKT[(i, j)].mult(dir, out)
        elif (j, i) in self.KKT and self.KKT[(j, i)] is not None:
            self.KKT[(j, i)].transpmult(dir, out)
        else:
            out.zero()

    def _createSolver(self):
        return PETScLUSolver(self.Vh[STATE].mesh().mpi_comm())

    def _createLUSolver(self):
        return PETScLUSolver(self.Vh[STATE].mesh().mpi_comm())


class MultiSourceHelmholtzProblem(PDEProblem):
    def __init__(self, Vh, sources_loc, wave_number, pml, dirichlet_bcs=None, verbose=False):
        """
        Initialize multi-source, multi-frequency Helmholtz problem.
        Supports:
          - Single wave_number (float/int or 1-element list) with N_s sources
          - Multiple wave_numbers (list/array of N_f wave numbers) with N_s sources,
            where Vh[STATE] contains either N_s blocks (when N_f == 1) or N_f * N_s
            blocks ordered by (freq_idx * N_s + source_idx).
        Factors a single-source operator ONCE per frequency at parameter m and reuses
        that LU factorization across all sources, forward, adjoint, and incremental solves.
        """
        self.Vh = Vh
        self.verbose = verbose
        self.PML = pml
        self.dirichlet_bcs = dirichlet_bcs
        self.sources_loc = [sources_loc] if isinstance(sources_loc, dl.Point) else list(sources_loc)
        self.n_sources = len(self.sources_loc)

        # Normalize wave_number to a list of frequencies while preserving scalar attributes
        if isinstance(wave_number, (list, tuple, np.ndarray)):
            self.wave_numbers = [float(w) for w in wave_number]
        else:
            self.wave_numbers = [float(wave_number)]

        self.n_freqs = len(self.wave_numbers)
        self.wave_number = self.wave_numbers[0]
        self.freq_key = self.wave_number if self.n_freqs == 1 else tuple(self.wave_numbers)

        # Collapsed single-source function space
        self.Vh_single = self.Vh[STATE].sub(0).collapse()
        self.single_bcs = (
            [dl.DirichletBC(self.Vh_single, dl.Constant((0.0, 0.0)), "on_boundary")]
            if dirichlet_bcs
            else None
        )

        # Total mixed subspaces: either n_sources (1 freq) or n_freqs * n_sources (multi-freq)
        self.n_blocks = self.Vh[STATE].num_sub_spaces()
        if self.n_blocks not in (self.n_sources, self.n_freqs * self.n_sources):
            raise ValueError(
                f"Mixed state space has {self.n_blocks} subspaces, expected "
                f"{self.n_sources} (single-freq) or {self.n_freqs * self.n_sources} (multi-freq)."
            )

        # Official DOLFIN FunctionAssigners for exact scatter/gather
        self._scatter_assigners = [
            dl.FunctionAssigner(self.Vh[STATE].sub(idx), self.Vh_single)
            for idx in range(self.n_blocks)
        ]
        self._gather_assigners = [
            dl.FunctionAssigner(self.Vh_single, self.Vh[STATE].sub(idx))
            for idx in range(self.n_blocks)
        ]

        # Pre-build single-source RHS vectors
        self.rhs_fwd_list = []
        for source in self.sources_loc:
            rhs_i = dl.Function(self.Vh_single).vector()
            dl.PointSource(self.Vh_single.sub(0), source, 1.0).apply(rhs_i)
            self.rhs_fwd_list.append(rhs_i)

        # Reusable Function wrappers for FunctionAssigner
        self._mixed_fn = dl.Function(self.Vh[STATE])
        self._single_sol_fn = dl.Function(self.Vh_single)
        self._single_rhs_fn = dl.Function(self.Vh_single)

        # Keep combined RHS for compatibility
        self.rhs_fwd = self.generate_state()
        self._build_rhs()

        self.A = None
        self.At = None
        self.C = None
        self.Wmu = None
        self.Wmm = None
        self.Wuu = None

        # Per-frequency unified LU solvers & caches
        self.solvers = {wn: self._createSolver() for wn in self.wave_numbers}
        self._operator_m_caches = {wn: None for wn in self.wave_numbers}
        self.solver = self.solvers[self.wave_number]  # backward-compatible alias

        self.factorization_builds = {"forward": 0, "adjoint": 0}
        self.factorization_reuses = {"forward": 0, "adjoint": 0}

        self.KKT = {}
        self._warned_blocks = set()

    def _single_source_varf(self, u, m, p, wave_number=None):
        """Variational form for a single source component at a given wave_number."""
        wn = self.wave_number if wave_number is None else wave_number
        k = wn * dl.exp(m)
        ksquared = k**2

        sigma_x = self.PML.sigma_x
        sigma_y = self.PML.sigma_y

        Kr = ksquared - sigma_x * sigma_y
        Ki = -k * (sigma_x + sigma_y)

        Dr_xx = (ksquared + sigma_x * sigma_y) / (ksquared + sigma_x * sigma_x)
        Dr_yy = (ksquared + sigma_x * sigma_y) / (ksquared + sigma_y * sigma_y)
        Di_xx = k * (sigma_x - sigma_y) / (ksquared + sigma_x * sigma_x)
        Di_yy = k * (sigma_y - sigma_x) / (ksquared + sigma_y * sigma_y)

        Dr = dl.as_matrix([[Dr_xx, dl.Constant(0.0)], [dl.Constant(0.0), Dr_yy]])
        Di = dl.as_matrix([[Di_xx, dl.Constant(0.0)], [dl.Constant(0.0), Di_yy]])

        u1, u2 = dl.split(u)
        p1, p2 = dl.split(p)

        form_r = (
            dl.inner(dl.grad(u1), dl.grad(p1)) * self.PML.dx(1)
            - ksquared * u1 * p1 * self.PML.dx(1)
        )
        form_i = (
            -dl.inner(dl.grad(u2), dl.grad(p2)) * self.PML.dx(1)
            + ksquared * u2 * p2 * self.PML.dx(1)
        )
        form_pml_r = (
            dl.inner(Dr * dl.grad(u1), dl.grad(p1)) * self.PML.dx(0)
            + dl.inner(Di * dl.grad(u2), dl.grad(p1)) * self.PML.dx(0)
            - Kr * u1 * p1 * self.PML.dx(0)
            - Ki * u2 * p1 * self.PML.dx(0)
        )
        form_pml_i = (
            -dl.inner(Dr * dl.grad(u2), dl.grad(p2)) * self.PML.dx(0)
            + dl.inner(Di * dl.grad(u1), dl.grad(p2)) * self.PML.dx(0)
            + Kr * u2 * p2 * self.PML.dx(0)
            - Ki * u1 * p2 * self.PML.dx(0)
        )

        return form_r + form_i + form_pml_r + form_pml_i

    def _build_rhs(self):
        """Build combined RHS vector across all active frequencies and sources."""
        rhs_fn = dl.Function(self.Vh[STATE])
        if self.n_blocks == self.n_sources:
            for i, source in enumerate(self.sources_loc):
                ps0 = dl.PointSource(self.Vh[STATE].sub(i).sub(0), source, 1.0)
                ps0.apply(rhs_fn.vector())
        else:
            for f_idx in range(self.n_freqs):
                for s_idx, source in enumerate(self.sources_loc):
                    blk = f_idx * self.n_sources + s_idx
                    ps0 = dl.PointSource(self.Vh[STATE].sub(blk).sub(0), source, 1.0)
                    ps0.apply(rhs_fn.vector())
        self.rhs_fwd = rhs_fn.vector()

    def varf_handler(self, u, m, p):
        """Variational form summed across all frequencies and sources in Vh[STATE]."""
        u_subs = dl.split(u)
        p_subs = dl.split(p)
        total_form = 0
        if self.n_blocks == self.n_sources:
            for ui, pi in zip(u_subs, p_subs):
                total_form += self._single_source_varf(ui, m, pi, self.wave_number)
        else:
            for f_idx, wn in enumerate(self.wave_numbers):
                for s_idx in range(self.n_sources):
                    blk = f_idx * self.n_sources + s_idx
                    total_form += self._single_source_varf(u_subs[blk], m, p_subs[blk], wn)
        return total_form

    def generate_state(self):
        return dl.Function(self.Vh[STATE]).vector()

    def generate_parameter(self):
        return dl.Function(self.Vh[PARAMETER]).vector()

    def init_parameter(self, m):
        dummy = self.generate_parameter()
        m.init(dummy.mpi_comm(), dummy.local_range())

    def _ensure_factorization(self, m_vec, wave_number, kind="forward"):
        """Assemble and LU-factorize single-source LHS operator for wave_number if m changed."""
        cached_m = self._operator_m_caches[wave_number]
        m_changed = cached_m is None or (m_vec - cached_m).norm("linf") > 1e-12
        if m_changed:
            u = dl.TrialFunction(self.Vh_single)
            p = dl.TestFunction(self.Vh_single)
            m = hp.vector2Function(m_vec, self.Vh[PARAMETER])

            A_single = dl.assemble(self._single_source_varf(u, m, p, wave_number))
            if self.single_bcs:
                for bc in self.single_bcs:
                    bc.apply(A_single)

            self.solvers[wave_number].set_operator(A_single)
            self._operator_m_caches[wave_number] = m_vec.copy()
            self.factorization_builds[kind] += 1
            if self.verbose:
                print(
                    f"    PDE[k={wave_number:.4g}] ({kind}): assembled single-source matrix "
                    f"{A_single.size(0)}x{A_single.size(1)}, factorization=BUILD"
                )
        else:
            self.factorization_reuses[kind] += 1

    def _solve_all_sources_and_freqs(self, m_vec, out, rhs_list_or_vec, kind="forward"):
        """Ensure factorizations for all wave_numbers and solve across all sources."""
        is_list = isinstance(rhs_list_or_vec, list)
        if not is_list:
            self._mixed_fn.vector().zero()
            self._mixed_fn.vector().axpy(1.0, rhs_list_or_vec)

        out_fn = dl.Function(self.Vh[STATE])
        single_rhs_vec = self._single_rhs_fn.vector()
        single_sol_vec = self._single_sol_fn.vector()

        active_wns = [self.wave_number] if self.n_blocks == self.n_sources else self.wave_numbers
        for f_idx, wn in enumerate(active_wns):
            if m_vec is not None:
                self._ensure_factorization(m_vec, wn, kind=kind)
            solver_wn = self.solvers[wn]

            for s_idx in range(self.n_sources):
                blk = s_idx if self.n_blocks == self.n_sources else (f_idx * self.n_sources + s_idx)
                if is_list:
                    single_rhs_vec.zero()
                    single_rhs_vec.axpy(1.0, rhs_list_or_vec[s_idx])
                else:
                    self._gather_assigners[blk].assign(self._single_rhs_fn, self._mixed_fn.sub(blk))

                if self.single_bcs:
                    for bc in self.single_bcs:
                        bc.apply(single_rhs_vec)

                single_sol_vec.zero()
                solver_wn.solve(single_sol_vec, single_rhs_vec)
                self._scatter_assigners[blk].assign(out_fn.sub(blk), self._single_sol_fn)

        out.zero()
        out.axpy(1.0, out_fn.vector())

    def solveFwd(self, state, x):
        self._solve_all_sources_and_freqs(x[PARAMETER], state, self.rhs_fwd_list, kind="forward")

    def solveAdj(self, adj, x, adj_rhs):
        self._solve_all_sources_and_freqs(x[PARAMETER], adj, adj_rhs, kind="adjoint")

    def evalGradientParameter(self, x, out):
        u = hp.vector2Function(x[STATE], self.Vh[STATE])
        m = hp.vector2Function(x[PARAMETER], self.Vh[PARAMETER])
        p = hp.vector2Function(x[ADJOINT], self.Vh[ADJOINT])
        dm = dl.TestFunction(self.Vh[PARAMETER])
        res_form = self.varf_handler(u, m, p)
        out.zero()
        dl.assemble(dl.derivative(res_form, m, dm), tensor=out)

    def setLinearizationPoint(self, x, gn_approx):
        active_wns = [self.wave_number] if self.n_blocks == self.n_sources else self.wave_numbers
        for wn in active_wns:
            self._ensure_factorization(x[PARAMETER], wn, kind="forward")

        u = hp.vector2Function(x[STATE], self.Vh[STATE])
        m = hp.vector2Function(x[PARAMETER], self.Vh[PARAMETER])
        p = hp.vector2Function(x[ADJOINT], self.Vh[ADJOINT])
        x_fun = [u, m, p]

        f_form = self.varf_handler(u, m, p)
        g_form = [dl.derivative(f_form, x_fun[i]) for i in range(3)]

        self.A = dl.assemble(dl.derivative(g_form[ADJOINT], u))
        self.At = dl.assemble(dl.derivative(g_form[STATE], p))
        self.C = dl.assemble(dl.derivative(g_form[ADJOINT], m))

        if self.dirichlet_bcs:
            for bc in self.dirichlet_bcs:
                bc.apply(self.A)
                bc.apply(self.At)

        if gn_approx:
            self.Wmu = None
            self.Wuu = None
            self.Wmm = None
        else:
            self.Wmu = dl.assemble(dl.derivative(g_form[PARAMETER], u))
            self.Wuu = dl.assemble(dl.derivative(g_form[STATE], u))
            self.Wmm = dl.assemble(dl.derivative(g_form[PARAMETER], m))

        self.KKT = {
            (STATE, STATE): self.Wuu,
            (PARAMETER, STATE): self.Wmu,
            (PARAMETER, PARAMETER): self.Wmm,
            (ADJOINT, STATE): self.A,
            (ADJOINT, PARAMETER): self.C,
            (STATE, ADJOINT): self.At,
            (PARAMETER, ADJOINT): self.C,
        }

    def solveIncremental(self, out, rhs, is_adj):
        self._solve_all_sources_and_freqs(None, out, rhs, kind="adjoint" if is_adj else "forward")

    def apply_ij(self, i, j, dir, out):
        if (i, j) in self.KKT and self.KKT[(i, j)] is not None:
            if (i, j) == (PARAMETER, ADJOINT):
                self.KKT[(ADJOINT, PARAMETER)].transpmult(dir, out)
            else:
                self.KKT[(i, j)].mult(dir, out)
        elif (j, i) in self.KKT and self.KKT[(j, i)] is not None:
            self.KKT[(j, i)].transpmult(dir, out)
        else:
            out.zero()

    def _createSolver(self):
        return PETScLUSolver(self.Vh[STATE].mesh().mpi_comm())

    def _createLUSolver(self):
        return PETScLUSolver(self.Vh[STATE].mesh().mpi_comm())