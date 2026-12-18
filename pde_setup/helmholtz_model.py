# helmholtz_model.py
import dolfin as dl
import math
import numpy as np
import sys, os
import hippylib as hp

from HelmholtzProblem_multifreq import MultiSourceHelmholtzProblem, PML


def helmholtz_settings():
    """Define settings for Helmholtz problem with sources and sensors at top strip"""
    settings = {
        'ndim': 2,
        'nx': 64,
        'ny': 64,
        'box': [0., 0., 3., 3.],
        'box_pml': [-1., -1., 4., 4.],
        'n_sources': 4,
        'source_loc': [(0.3, 3.4), (1.1, 3.4), (1.9, 3.4), (2.7, 3.4)],
        'source_frequencies': [
            [1000, 1400],
            [2000, 2600],
            [800, 1200],
            [1500, 1800]
        ],
        'n_sensors': 32,
        'sensor_radius': 1.0,
        'frequency': 1000,
        'dirichlet': True,
        'pointwise_std': 1.0,
        'correlation_length': 0.2,
        'mean_function_value': 0.0,
        'noise_variance': 1e-3,
        'pml_amplitude': 50,
        'sound_speed': 343.4,
        'density': 1.204,
        'prior_mean': None,
        # TV REGULARIZATION FLAGS
        'use_tv_regularization': False,  # Set to True to use TV instead of Gaussian
        'tv_alpha': 500,   # TV regularization strength
        'tv_beta': 10,     # L2 smoothing for TV
        'tv_epsilon': 1e-2, # Differentiability parameter
        'verbose': False
    }
    return settings


class NoTopPML(PML):
    """PML class with NO absorption on the top boundary"""
    def __init__(self, mesh, box, box_pml, A):
        t = [None] * 4
        
        for i in range(4):
            t[i] = box_pml[i] - box[i]
            if abs(t[i]) < dl.DOLFIN_EPS:
                t[i] = 1.
        
        self.sigma_x = dl.Expression(
            "(x[0]<xL)*A*(x[0]-xL)*(x[0]-xL)/(tL*tL) + (x[0]>xR)*A*(x[0]-xR)*(x[0]-xR)/(tR*tR)",
            xL=box[0], xR=box[2], A=A, tL=t[0], tR=t[2], degree=2
        )
        
        self.sigma_y = dl.Expression(
            "(x[1]<yB)*A*(x[1]-yB)*(x[1]-yB)/(tB*tB)",
            yB=box[1], A=A, tB=t[1], degree=2
        )
        
        physical_domain = dl.AutoSubDomain(
            lambda x, on_boundary: x[0] >= box[0]
            and x[0] <= box[2]
            and x[1] >= box[1]
            and x[1] <= box[3]
        )
        
        cell_marker = dl.MeshFunction("size_t", mesh, mesh.geometry().dim())
        cell_marker.set_all(0)
        physical_domain.mark(cell_marker, 1)
        self.dx = dl.Measure("dx", subdomain_data=cell_marker)


def HelmholtzPrior(
    Vh_PARAMETER,
    pointwise_std,
    correlation_length,
    mean=None,
    anis_diff=None,
    use_tv=False,
    tv_alpha=0.1,
    tv_beta=0.001,
    tv_epsilon=1e-6,
):
    """Create prior for Helmholtz problem - Gaussian or TV based on flag."""
    if use_tv:
        print("  Using TV regularization (edge-preserving)")
        print(f"    alpha={tv_alpha}, beta={tv_beta}, epsilon={tv_epsilon}")
        
        if TV_AVAILABLE:
            try:
                from hippylib.modeling.tv import TV
                prior = TV(Vh_PARAMETER, alpha=tv_alpha, beta=tv_beta, epsilon=tv_epsilon)
                if mean is not None:
                    prior.mean = mean
                return prior
            except Exception as e:
                print(f"  Error using hippylib TV: {e}, falling back to custom TV")
        
        prior = TVPrior(Vh_PARAMETER, alpha=tv_alpha, beta=tv_beta, epsilon=tv_epsilon, mean=mean)
        return prior
    else:
        print("  Using Gaussian regularization (BiLaplacian)")
        delta = 1 * 100
        gamma = 1 / 36 * 100
        if anis_diff is None:
            theta0 = 1
            theta1 = 1
            alpha = math.pi / 4.
            anis_diff = dl.CompiledExpression(hp.ExpressionModule.AnisTensor2D(), degree=1)
            anis_diff.set(theta0, theta1, alpha)
        if mean is None:
            return hp.BiLaplacianPrior(Vh_PARAMETER, gamma, delta, anis_diff, robin_bc=True)
        else:
            return hp.BiLaplacianPrior(Vh_PARAMETER, gamma, delta, anis_diff, mean=mean, robin_bc=True)


def create_dirichlet_bcs(Vh, n_sources=1):
    """Create Dirichlet boundary conditions on all four boundaries"""
    zero = dl.Constant((0.0, 0.0))
    
    class AllBoundaries(dl.SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary
    
    all_boundaries = AllBoundaries()
    bcs = []
    for i in range(n_sources):
        bcs.append(dl.DirichletBC(Vh[hp.STATE].sub(i), zero, all_boundaries))
    return bcs


def create_mixed_state_space(Vh_single, n_sources):
    try:
        return dl.MixedFunctionSpace([Vh_single] * n_sources)
    except AttributeError:
        try:
            from dolfin.function.functionspace import MixedFunctionSpace
            return MixedFunctionSpace([Vh_single] * n_sources)
        except (ImportError, AttributeError):
            element = dl.MixedElement([Vh_single.ufl_element()] * n_sources)
            return dl.FunctionSpace(Vh_single.mesh(), element)


class MultiFreqReducedHessian:
    """
    Exact multi-frequency Reduced Hessian operator:
        H * dm = R * dm + sum_{freq} H_freq * dm
    Compatible with hIPPYlib's CGSolverSteihaug and doublePassG.
    """
    def __init__(self, multifreq_model, misfit_only=False):
        self.mf_model = multifreq_model
        self.misfit_only = misfit_only
        self.gauss_newton_approx = False
        self.ncalls = 0

        self._work = {}
        for freq, info in self.mf_model.frequency_models.items():
            pde = info['pde']
            self._work[freq] = {
                'du': pde.generate_state(),
                'dp': pde.generate_state(),
                'rhs_fwd': pde.generate_state(),
                'rhs_adj': pde.generate_state(),
                'tmp_u': pde.generate_state(),
                'out_m': self.mf_model.generate_vector(hp.PARAMETER),
            }

    def init_vector(self, x, dim):
        self.mf_model.prior.init_vector(x, hp.PARAMETER)

    def mult(self, dm, out):
        """Compute out = H * dm summed across all frequencies + prior."""
        self.ncalls += 1
        out.zero()

        for freq, info in self.mf_model.frequency_models.items():
            pde = info['pde']
            misfit = info['misfit']
            w = self._work[freq]
            x_lin = self.mf_model._lin_points[freq]

            # 1. Incremental forward: A_f * du_f = -C_f * dm
            w['rhs_fwd'].zero()
            pde.apply_ij(hp.ADJOINT, hp.PARAMETER, dm, w['rhs_fwd'])
            w['rhs_fwd'] *= -1.0
            w['du'].zero()
            pde.solveIncremental(w['du'], w['rhs_fwd'], is_adj=False)

# 2. Incremental adjoint RHS: -(Wuu_misfit * du_f + Wuu_pde * du_f + Wum * dm)
            w['rhs_adj'].zero()
            misfit.apply_ij(hp.STATE, hp.STATE, w['du'], w['rhs_adj'])
            if not self.gauss_newton_approx:
                w['tmp_u'].zero()
                pde.apply_ij(hp.STATE, hp.STATE, w['du'], w['tmp_u'])
                w['rhs_adj'].axpy(1.0, w['tmp_u'])

                w['tmp_u'].zero()
                pde.apply_ij(hp.STATE, hp.PARAMETER, dm, w['tmp_u'])
                w['rhs_adj'].axpy(1.0, w['tmp_u'])

            w['rhs_adj'] *= -1.0
            w['dp'].zero()
            pde.solveIncremental(w['dp'], w['rhs_adj'], is_adj=True)

            # 3. Accumulate parameter contribution: C_f^T * dp_f + Wmu * du_f + Wmm * dm
            w['out_m'].zero()
            pde.apply_ij(hp.PARAMETER, hp.ADJOINT, w['dp'], w['out_m'])
            out.axpy(1.0, w['out_m'])

            if not self.gauss_newton_approx:
                w['out_m'].zero()
                pde.apply_ij(hp.PARAMETER, hp.STATE, w['du'], w['out_m'])
                out.axpy(1.0, w['out_m'])

                w['out_m'].zero()
                pde.apply_ij(hp.PARAMETER, hp.PARAMETER, dm, w['out_m'])
                out.axpy(1.0, w['out_m'])

        # 4. Add prior regularization Hessian R * dm once
        if not self.misfit_only:
            reg_out = self.mf_model.generate_vector(hp.PARAMETER)
            self.mf_model.prior.R.mult(dm, reg_out)
            out.axpy(1.0, reg_out)


import hippylib.algorithms.NewtonCG as _ncg_mod
import hippylib.algorithms.randomizedEigensolver as _eig_mod

# Hook hp.ReducedHessian so ReducedSpaceNewtonCG and doublePassG use MultiFreqReducedHessian
_OrigReducedHessian = hp.ReducedHessian


def _multifreq_reduced_hessian_factory(model, misfit_only=False):
    if hasattr(model, "_multifreq_parent"):
        print(f"[DEBUG] Using MultiFreqReducedHessian (misfit_only={misfit_only})")
        return MultiFreqReducedHessian(model._multifreq_parent, misfit_only=misfit_only)
    return _OrigReducedHessian(model, misfit_only=misfit_only)


hp.ReducedHessian = _multifreq_reduced_hessian_factory
_ncg_mod.ReducedHessian = _multifreq_reduced_hessian_factory
if hasattr(_eig_mod, "ReducedHessian"):
    _eig_mod.ReducedHessian = _multifreq_reduced_hessian_factory

class            MultiFrequencyHelmholtzModel:
    """
    A multi-frequency Helmholtz model that runs separate single-frequency models
    and combines their misfits, gradients, and Hessians.
    """
    def __init__(self, settings):
        """Initialize with multiple frequencies per source."""
        self.settings = settings
        self.n_sources = settings['n_sources']
        self.verbose = settings['verbose']

        # TV flag
        self.use_tv = settings.get('use_tv_regularization', False)
        
        # Get frequencies per source
        self.source_frequencies = settings.get(
            'source_frequencies',
            [[settings['frequency']]] * settings['n_sources']
        )
        if len(self.source_frequencies) != self.n_sources:
            raise ValueError(
                f"Expected frequencies for {self.n_sources} sources, "
                f"received {len(self.source_frequencies)}."
            )
        
        # Flatten all (source, frequency) pairs
        self.flat_frequencies = []
        self.freq_to_source = []
        self.freq_to_freq_idx = []
        self.frequency_sources = {}
        for s_idx, freqs in enumerate(self.source_frequencies):
            for f_idx, freq in enumerate(freqs):
                self.flat_frequencies.append(freq)
                self.freq_to_source.append(s_idx)
                self.freq_to_freq_idx.append(f_idx)
                self.frequency_sources.setdefault(freq, []).append(s_idx)
        if not self.flat_frequencies:
            raise ValueError("At least one source-frequency pair is required.")
        
        self.n_frequencies = len(self.flat_frequencies)
        print(f"Multi-frequency model with {self.n_frequencies} (source, frequency) pairs")
        for i, (freq, src) in enumerate(zip(self.flat_frequencies, self.freq_to_source)):
            print(f"  Pair {i+1}: Source {src+1}, Freq {freq}Hz")
        
        # Create base model for a single frequency
        self._setup_base_model()
        
        # Create individual models for each frequency
        self._setup_frequency_models()
        
        # Create combined model
        self._setup_combined_model()
    
    def _setup_base_model(self):
        """Set up the base mesh and function spaces."""
        nx = self.settings['nx']
        ny = self.settings['ny']
        box = self.settings['box']
        box_pml = self.settings['box_pml']
        
        self.mesh = dl.RectangleMesh(
            dl.Point(box_pml[0], box_pml[1]),
            dl.Point(box_pml[2], box_pml[3]),
            nx, ny, "crossed"
        )
        
        # Function spaces (single frequency version)
        Vh2 = dl.VectorFunctionSpace(self.mesh, 'Lagrange', 2)
        Vh1 = dl.FunctionSpace(self.mesh, 'Lagrange', 1)
        
        n_sources = self.settings['n_sources']
        Vh2_multi = create_mixed_state_space(Vh2, n_sources)
        
        self.Vh = [Vh2_multi, Vh1, Vh2_multi]
        self.Vh_parameter = Vh1
        
        # Setup sensors
        self._setup_sensors()
        
        print(f"Base mesh: {nx}x{ny}, cells={self.mesh.num_cells()}, vertices={self.mesh.num_vertices()}")
        print(
            f"Function spaces: state={Vh2_multi.dim()} ({n_sources} sources x 2 components), "
            f"parameter={Vh1.dim()}, adjoint={Vh2_multi.dim()}"
        )

    def _setup_sensors(self):
        """Set up sensors."""
        box = self.settings['box']
        n_sensors = self.settings['n_sensors']
        
        spacing = (box[2] - box[0]) / (n_sensors - 1) if n_sensors > 1 else 1.0
        targets = []
        for i in range(n_sensors):
            x = box[0] + i * spacing
            y = box[3] + .7
            targets.append((x, y))
        
        self.targets = np.array(targets)
        print(f"Number of observation points: {len(self.targets)}")
        return self.targets
    
    def _setup_frequency_models(self):
        """Create a separate model for each frequency."""
        box = self.settings['box']
        box_pml = self.settings['box_pml']
        sound_speed = self.settings['sound_speed']
        density = self.settings['density']
        pml_amplitude = self.settings['pml_amplitude']
        
        source_loc = self.settings['source_loc']
        if len(source_loc) != self.n_sources:
            raise ValueError(
                f"Expected locations for {self.n_sources} sources, "
                f"received {len(source_loc)}."
            )
        sources_loc = [dl.Point(*loc) for loc in source_loc]
        
        pml = NoTopPML(self.mesh, box, box_pml, pml_amplitude)
        
        # Get TV settings
        use_tv = self.settings.get('use_tv_regularization', False)
        tv_alpha = self.settings.get('tv_alpha', 0.1)
        tv_beta = self.settings.get('tv_beta', 0.001)
        tv_epsilon = self.settings.get('tv_epsilon', 1e-6)
        
        # Create one model per frequency, containing only sources that use it.
        self.frequency_models = {}
        self.frequency_models_list = []
        
        for freq, source_indices in self.frequency_sources.items():
            omega = 2. * np.pi * freq
            wave_number = dl.Constant(omega / (sound_speed * density))
            active_sources = [sources_loc[i] for i in source_indices]
            state_space = create_mixed_state_space(
                self.Vh[hp.STATE].sub(0).collapse(), len(source_indices)
            )
            frequency_Vh = [state_space, self.Vh_parameter, state_space]
            
            if self.settings['dirichlet']:
                dirichlet_bcs = create_dirichlet_bcs(
                    frequency_Vh, n_sources=len(source_indices)
                )
            else:
                dirichlet_bcs = None
         
            pde = MultiSourceHelmholtzProblem(
                frequency_Vh, active_sources, wave_number, pml,
                dirichlet_bcs=dirichlet_bcs, verbose=self.verbose
            )
            
            # Setup prior for this frequency model
            prior_mean = self.settings.get('prior_mean', None)
            if prior_mean is not None:
                if not isinstance(prior_mean, dl.Function):
                    mean_func = dl.Function(self.Vh_parameter)
                    if hasattr(prior_mean, 'vector'):
                        mean_func.vector().axpy(1.0, prior_mean.vector())
                    else:
                        mean_func.vector().axpy(1.0, prior_mean)
                    mean_function = mean_func
                else:
                    mean_function = prior_mean
            else:
                mean_function_value = self.settings.get('mean_function_value', 0.0)
                mean_function = dl.project(dl.Constant(mean_function_value), self.Vh_parameter)
            
            # Create prior with TV flag
            prior = HelmholtzPrior(
                self.Vh_parameter,
                self.settings['pointwise_std'],
                self.settings['correlation_length'],
                mean=mean_function.vector(),
                use_tv=use_tv,
                tv_alpha=tv_alpha,
                tv_beta=tv_beta,
                tv_epsilon=tv_epsilon
            )
            
            # Setup observations
            B = hp.assemblePointwiseObservation(frequency_Vh[hp.STATE], self.targets)
            misfit = hp.DiscreteStateObservation(
                B,
                noise_variance=self.settings['noise_variance']
            )
            
            model = hp.Model(pde, prior, misfit)
            
            self.frequency_models[freq] = {
                'model': model,
                'pde': pde,
                'prior': prior,
                'misfit': misfit,
                'wave_number': wave_number,
                'source_indices': source_indices
            }
            self.frequency_models_list.append((freq, model, pde, prior, misfit))
            print(
                f"  Frequency {freq}Hz: wave number={float(omega / (sound_speed * density)):.6e}, "
                f"state={frequency_Vh[hp.STATE].dim()}, parameter={self.Vh[hp.PARAMETER].dim()}, "
                f"observations={B.size(0)}"
            )
        
        print(
            f"Created {len(self.frequency_models)} frequency models "
            f"from {self.n_frequencies} (source, frequency) pairs"
        )

    def _combined_cost(self, x):
        """Compute combined cost: Σ_frequencies Σ_sources Σ_receivers misfit + reg"""
        total_misfit = 0.0
        m = x[hp.PARAMETER]

        for freq, info in self.frequency_models.items():
            pde = info['pde']
            misfit = info['misfit']
            
            state = pde.generate_state()
            x_local = [state, m, None]
            pde.solveFwd(state, x_local)
            
            x_temp = [state, m, None]
            misfit_cost = misfit.cost(x_temp)
            total_misfit += misfit_cost
            if self.verbose:
                print(f"  Freq {freq}Hz: misfit_cost = {misfit_cost:.6e}")
        
        reg_cost = self.prior.cost(m)
        total_cost = total_misfit + reg_cost
        
        return [total_cost, reg_cost, total_misfit]

    def _combined_gradient(self, x, mg, misfit_only=False):
        """Compute combined gradient: Σ_frequencies ∇misfit + ∇reg"""
        mg.zero()
        m = x[hp.PARAMETER]
        
        combined_grad = dl.Vector()
        self.prior.init_vector(combined_grad, hp.PARAMETER)
        combined_grad.zero()

        if self.verbose:
            print(
                f"[gradient] parameter dimension={m.size()}, frequencies={len(self.frequency_models)}, "
                f"include_prior={not misfit_only}"
            )

        for i, (freq, info) in enumerate(self.frequency_models.items()):
            if self.verbose:
                print(f"  [gradient] freq={freq}Hz ({i + 1}/{len(self.frequency_models)})")
            pde = info['pde']
            misfit = info['misfit']
            
            state = pde.generate_state()
            x_local = [state, m, None]
            pde.solveFwd(state, x_local)
            
            adj_rhs = dl.Vector()
            misfit.B.init_vector(adj_rhs, 1)
            residual = dl.Vector()
            misfit.B.init_vector(residual, 0)
            misfit.B.mult(state, residual)
            residual.axpy(-1.0, misfit.d)
            misfit.B.transpmult(residual, adj_rhs)
            adj_rhs *= -(1.0 / misfit.noise_variance)
            if self.verbose:
                print(f"    state={state.size()}, residual={residual.size()}, adjoint_rhs={adj_rhs.size()}")
            
            adj = pde.generate_state()
            x_adj = [state, m, adj]
            pde.solveAdj(adj, x_adj, adj_rhs)
            
            temp_grad = dl.Vector()
            self.prior.init_vector(temp_grad, hp.PARAMETER)
            x_temp = [state, m, adj]
            pde.evalGradientParameter(x_temp, temp_grad)
            if self.verbose:
                print(f"    adjoint={adj.size()}, frequency_gradient={temp_grad.size()}")
            
            combined_grad.axpy(1.0, temp_grad)
        
        if not misfit_only:
            prior_grad = dl.Vector()
            self.prior.init_vector(prior_grad, hp.PARAMETER)
            self.prior.grad(m, prior_grad)
            combined_grad.axpy(1.0, prior_grad)
            if self.verbose:
                print(f"  [gradient] prior_gradient={prior_grad.size()}, combined={combined_grad.size()}")
        
        mg.zero()
        mg.axpy(1.0, combined_grad)
        
        tmp = dl.Vector()
        self.prior.init_vector(tmp, hp.PARAMETER)
        self.prior.Msolver.solve(tmp, mg)
        grad_norm = np.sqrt(mg.inner(tmp))
        
        return grad_norm

    def _combined_solve_fwd(self, out, x):
        """Solve forward for ALL frequency models."""
        m = x[hp.PARAMETER]
        out.zero()
        
        if self.verbose:
            print(
                f"[forward] parameter={m.size()}, output state={out.size()}, "
                f"solving {len(self.frequency_models)} frequencies"
            )
        
        for freq, info in self.frequency_models.items():
            pde = info['pde']
            state = pde.generate_state()
            x_local = [state, m, None]
            pde.solveFwd(state, x_local)
            if self.verbose:
                print(f"  [forward] freq={freq}Hz local state={state.size()}")
            
            if freq == self.flat_frequencies[0]:
                out.axpy(1.0, state)

    def _combined_solve_adj(self, adj, x):
        """Solve adjoint for ALL frequency models."""
        m = x[hp.PARAMETER]
        state = x[hp.STATE]
        adj.zero()

        if self.verbose:
            print(
                f"[adjoint] parameter={m.size()}, state={state.size()}, output adjoint={adj.size()}, "
                f"solving {len(self.frequency_models)} frequencies"
            )
        
        for freq, info in self.frequency_models.items():
            pde = info['pde']
            misfit = info['misfit']
            
            state_f = pde.generate_state()
            pde.solveFwd(state_f, [state_f, m, None])

            adj_rhs = dl.Vector()
            misfit.B.init_vector(adj_rhs, 1)
            residual = dl.Vector()
            misfit.B.init_vector(residual, 0)
            misfit.B.mult(state_f, residual)
            residual.axpy(-1.0, misfit.d)
            misfit.B.transpmult(residual, adj_rhs)
            adj_rhs *= -(1.0 / misfit.noise_variance)
            if self.verbose:
                print(f"  [adjoint] freq={freq}Hz residual={residual.size()}, rhs={adj_rhs.size()}")
            
            adj_local = pde.generate_state()
            x_adj = [state_f, m, adj_local]
            pde.solveAdj(adj_local, x_adj, adj_rhs)
            
            if freq == self.flat_frequencies[0]:
                adj.axpy(1.0, adj_local)
    
    def _setup_combined_model(self):
        """Create a combined model interface."""
        first_freq = self.flat_frequencies[0]
        base = self.frequency_models[first_freq]
        
        self.model = base['model']
        self.prior = base['prior']
        self.pde = base['pde']
        self.misfit = base['misfit']
        self._lin_points = {}

        # Tag base model so hp.ReducedHessian routes to MultiFreqReducedHessian
        self.model._multifreq_parent = self
        
        # Store all misfits for combined cost
        self.all_misfits = [info['misfit'] for info in self.frequency_models.values()]
        
        # Override model methods to combine all frequencies
        self.model.cost = self._combined_cost
        self.model.evalGradientParameter = self._combined_gradient
        self.model.solveFwd = self._combined_solve_fwd
        self.model.solveAdj = self._combined_solve_adj
        self.model.setPointForHessianEvaluations = self.setPointForHessianEvaluations
    
    def generate_vector(self, component="ALL"):
        """Generate a vector for the combined model."""
        if component == "ALL" or component is None:
            return [
                self.generate_vector(hp.STATE),
                self.generate_vector(hp.PARAMETER),
                self.generate_vector(hp.ADJOINT)
            ]
        elif component == hp.STATE:
            first_freq = self.flat_frequencies[0]
            return self.frequency_models[first_freq]['model'].generate_vector(hp.STATE)
        elif component == hp.PARAMETER:
            vec = dl.Vector()
            self.prior.init_vector(vec, hp.PARAMETER)
            return vec
        elif component == hp.ADJOINT:
            first_freq = self.flat_frequencies[0]
            return self.frequency_models[first_freq]['model'].generate_vector(hp.ADJOINT)
        return None
    
    def solveFwd(self, out, x):
        """Solve forward for all frequency models."""
        self._combined_solve_fwd(out, x)
    
    def solveAdj(self, out, x):
        """Solve adjoint for all frequency models."""
        self._combined_solve_adj(out, x)
    
    def setPointForHessianEvaluations(self, x, gauss_newton_approx=False):
        """Compute exact (u_f, m, p_f) linearization point for EVERY frequency model."""
        m = x[hp.PARAMETER]
        for freq, info in self.frequency_models.items():
            pde = info['pde']
            misfit = info['misfit']

            if freq not in self._lin_points:
                self._lin_points[freq] = [
                    pde.generate_state(),
                    m.copy(),
                    pde.generate_state(),
                ]

            x_f = self._lin_points[freq]
            x_f[hp.PARAMETER].zero()
            x_f[hp.PARAMETER].axpy(1.0, m)

            # Forward solve at frequency f (reuses cached LU factorization at m)
            pde.solveFwd(x_f[hp.STATE], x_f)

            # Adjoint solve at frequency f (reuses cached LU factorization at m)
            adj_rhs = dl.Vector()
            misfit.B.init_vector(adj_rhs, 1)
            residual = dl.Vector()
            misfit.B.init_vector(residual, 0)
            misfit.B.mult(x_f[hp.STATE], residual)
            residual.axpy(-1.0, misfit.d)
            misfit.B.transpmult(residual, adj_rhs)
            adj_rhs *= -(1.0 / misfit.noise_variance)
            pde.solveAdj(x_f[hp.ADJOINT], x_f, adj_rhs)

            pde.setLinearizationPoint(x_f, gauss_newton_approx)

    def factorization_summary(self):
        """Return forward/adjoint factorization build and reuse counts."""
        summary = {}
        for freq, info in self.frequency_models.items():
            pde = info['pde']
            summary[freq] = {
                "builds": dict(pde.factorization_builds),
                "reuses": dict(pde.factorization_reuses),
            }
        return summary


def helmholtz_model_multifreq(settings=None):
    """Create and return multi-frequency Helmholtz model."""
    if settings is None:
        settings = helmholtz_settings()
    return MultiFrequencyHelmholtzModel(settings)