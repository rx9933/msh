import dolfin, os
from helmholtz_model import *
dir = 'smooth_prior/'
import hippylib as hp
import hippyflow as hf
import numpy as np
from matplotlib import pyplot as plt
os.makedirs(dir, exist_ok = True)
def create_smooth_prior_mean(m_true_func, Vh_PARAMETER, num_steps=10, dt=0.01, kappa=0.1):
    """
    Create a smoothed version of the true parameter field using heat equation smoothing.
    
    Args:
        m_true_func: The true parameter field (dolfin Function)
        Vh_PARAMETER: The parameter function space
        num_steps: Number of time steps for heat equation smoothing
        dt: Time step size
        kappa: Thermal diffusivity (controls smoothing strength)
    
    Returns:
        dolfin Function: Smoothed parameter field to use as prior mean
    """
    # Create a copy of the true parameter as the initial condition
    m_smooth = dl.Function(Vh_PARAMETER)
    m_smooth.vector()[:] = m_true_func.vector()[:]
    
    # Define test and trial functions
    v = dl.TestFunction(Vh_PARAMETER)
    u = dl.TrialFunction(Vh_PARAMETER)
    
    # Create mesh and measure
    mesh = Vh_PARAMETER.mesh()
    dx = dl.Measure('dx', mesh)
    
    # Define the heat equation: (u - u_old)/dt = kappa * div(grad(u))
    # Weak form: (u - u_old)/dt * v * dx + kappa * dot(grad(u), grad(v)) * dx = 0
    a = (1.0/dt) * u * v * dx + kappa * dl.dot(dl.grad(u), dl.grad(v)) * dx
    L = (1.0/dt) * m_smooth * v * dx
    
    # Apply boundary conditions (Neumann by default, or Dirichlet)
    # Option 1: Neumann (natural) - no boundary condition needed
    # Option 2: Dirichlet on all boundaries to keep values near original
    class AllBoundaries(dl.SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary
    
    bcs = []#dl.DirichletBC(Vh_PARAMETER, dl.Constant(0.0), AllBoundaries())]
    
    # Solve the heat equation for specified number of steps
    for step in range(num_steps):
        # Solve the variational problem
        m_new = dl.Function(Vh_PARAMETER)
        dl.solve(a == L, m_new, bcs)
        
        # Update the solution for next step
        m_smooth.vector()[:] = m_new.vector()[:]
        
        # Update the right-hand side for next iteration
        L = (1.0/dt) * m_smooth * v * dx
    
    return m_smooth

# Alternative: More aggressive smoothing with Gaussian filter approximation
def create_smooth_prior_mean_gaussian(m_true_func, Vh_PARAMETER, sigma=0.5):
    """
    Create a smoothed version using a Gaussian convolution approximation.
    
    Args:
        m_true_func: The true parameter field (dolfin Function)
        Vh_PARAMETER: The parameter function space
        sigma: Standard deviation of Gaussian filter (larger = more smoothing)
    
    Returns:
        dolfin Function: Smoothed parameter field to use as prior mean
    """
    # This uses the heat equation with a specific number of steps
    # The relationship between heat equation and Gaussian is: 
    # sigma^2 = 2 * kappa * t
    # So we choose kappa and dt such that total time t = sigma^2 / (2*kappa)
    
    kappa = 0.1
    dt = 0.01
    total_time = sigma**2 / (2 * kappa)
    num_steps = int(total_time / dt)
    
    return create_smooth_prior_mean(m_true_func, Vh_PARAMETER, 
                                   num_steps=num_steps, dt=dt, kappa=kappa)

# Usage in your script:
if __name__ == "__main__":
    # After creating model and m_true_func
    settings = helmholtz_settings()
    model = HelmholtzModel(settings)
    Vh = model.Vh
    device = 'cpu'
    









    m_true_func = dl.Function(Vh[hp.PARAMETER])


    vel = np.load('model1.npy')
    print(f"Loaded data with shape: {vel.shape}")
        
    j = 100


    vel_2d = vel[j, :, :, :][0]  # Shape: (70, 70)


    # Ensure it's 2D
    if len(vel_2d.shape) > 2:
        vel_2d = np.squeeze(vel_2d)

    print(f"Original velocity data shape: {vel_2d.shape}")
    print(f"Velocity range: [{vel_2d.min():.2f}, {vel_2d.max():.2f}]")
    print(f"Velocity mean: {vel_2d.mean():.2f}")

    # Save original velocity plot
    plt.figure(figsize=(6, 5))
    plt.imshow(vel_2d, origin='lower', aspect='auto')
    plt.colorbar(label='Velocity')
    plt.title('Original Velocity Field')
    plt.savefig(dir + 'orig_vel.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Setup model with interpolation across full mesh
    settings = helmholtz_settings()
    from interpolate_pml import *
    # Run the full mesh interpolation (stretching)
    print("\n=== Stretching Image to Full Mesh ===")
    model, m_true_func = setup_helmholtz_with_velocity_data_full_mesh(
        vel_2d,
        settings=settings,
        normalization='none',  # Keep original values
        visualize=True
    )

    vals = m_true_func.vector().get_local()
    vals = vals / 10000.0  # or vals * 0.001
    m_true_func.vector()[:] = vals


    # Create smoothed prior mean
    print("\n=== Creating Smoothed Prior Mean ===")
    m_smooth = create_smooth_prior_mean(m_true_func, Vh[hp.PARAMETER], 
                                       num_steps=20, dt=0.01, kappa=0.05)
    
    # Set prior mean in settings
    settings['prior_mean'] = m_smooth
    
    # Recreate model with new prior mean
    model = helmholtz_model(settings)
    
    # Plot comparison
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # True
    plt.sca(axes[0])
    cbar1 = dl.plot(m_true_func)
    plt.colorbar(cbar1, ax=axes[0])
    axes[0].set_title("True Parameter")
    
    # Smoothed (prior mean)
    plt.sca(axes[1])
    cbar2 = dl.plot(m_smooth)
    plt.colorbar(cbar2, ax=axes[1])
    axes[1].set_title("Smoothed Prior Mean")
    
    # Difference
    diff = dl.Function(Vh[hp.PARAMETER])
    diff.vector()[:] = m_smooth.vector()[:] - m_true_func.vector()[:]
    plt.sca(axes[2])
    cbar3 = dl.plot(diff)
    plt.colorbar(cbar3, ax=axes[2])
    axes[2].set_title("Difference (Smooth - True)")
    
    plt.tight_layout()
    plt.savefig(dir + 'prior_mean_smoothing.png', dpi=150, bbox_inches='tight')
    plt.show()