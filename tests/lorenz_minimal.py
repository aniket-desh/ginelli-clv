import numpy as np
import matplotlib.pyplot as plt
from src.ginelli import ginelli_forward, ginelli_backward, compute_hyperbolicity_angles, plot_hyperbolicity
from utils.colors import result as color_result, info as color_info
from utils.data_io import save_all_data_npz

# lorenz system test for ginelli CLV algorithm
# testing hyperbolicity analysis on the classic lorenz attractor

def lorenz_dynamics(x, sigma=10.0, rho=28.0, beta=8.0/3.0):
    """
    lorenz system dynamics
    dx/dt = f(x)

    parameters:
        x: state vector [x, y, z]
        sigma: prandtl number
        rho: rayleigh number
        beta: geometric factor

    returns:
        dx/dt: time derivative
    """
    x_dot = sigma * (x[1] - x[0])
    y_dot = x[0] * (rho - x[2]) - x[1]
    z_dot = x[0] * x[1] - beta * x[2]

    return np.array([x_dot, y_dot, z_dot])

def lorenz_jacobian(x, sigma=10.0, rho=28.0, beta=8.0/3.0):
    """
    jacobian matrix of lorenz system
    J_ij = df_i/dx_j

    parameters:
        x: state vector [x, y, z]
        sigma: prandtl number
        rho: rayleigh number
        beta: geometric factor

    returns:
        J: 3x3 jacobian matrix
    """
    J = np.array([
        [-sigma,  sigma,  0.0],
        [rho - x[2], -1.0, -x[0]],
        [x[1], x[0], -beta]
    ])

    return J

def main():
    # lorenz system parameters
    sigma = 10.0
    rho = 28.0
    beta = 8.0 / 3.0

    # initial condition (on attractor)
    x0 = np.array([1.0, 1.0, 1.0])

    # algorithm parameters
    k = 3  # compute all 3 CLVs for lorenz
    dt = 1e-4  # integration timestep
    tau = 0.1  # reorthonormalization interval
    T_forward = 200.0  # forward sampling time
    T_tr = 50.0  # transient time for GSV convergence
    t0_backward = 100  # backward transient (number of tau intervals)
    t_sample = 100  # backward sampling (number of tau intervals)

    # create dynamics functions with lorenz parameters
    def f(x):
        return lorenz_dynamics(x, sigma=sigma, rho=rho, beta=beta)

    def J(x):
        return lorenz_jacobian(x, sigma=sigma, rho=rho, beta=beta)

    # step 1: forward pass (benettin algorithm with storage)
    spectrum, Q_hist, R_hist, x_final, V_final = ginelli_forward(
        x0=x0,
        f=f,
        J=J,
        k=k,
        dt=dt,
        tau=tau,
        T_forward=T_forward,
        T_tr=T_tr,
        seed=42
    )

    print(f'{color_result("[result]")} lyapunov spectrum: {spectrum}')

    # step 2: backward pass (ginelli CLV)
    C_samples, V_samples = ginelli_backward(
        Q_hist=Q_hist,
        R_hist=R_hist,
        k=k,
        t0_backward=t0_backward,
        t_sample=t_sample,
        seed=42
    )

    # step 3: compute hyperbolicity angles
    results = compute_hyperbolicity_angles(
        C_samples=C_samples,
        spectrum=spectrum,
        threshold=1e-2,
        return_tseries=True
    )

    # step 4: plot results
    fig = plot_hyperbolicity(results, system_name='Lorenz System')

    # save figure
    output_path = 'plots/lorenz_hyperbolicity.png'
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'{color_result("[result]")} saved figure to {output_path}')

    # step 5: save data in efficient .npz format
    params = {
        'sigma': sigma,
        'rho': rho,
        'beta': beta,
        'k': k,
        'dt': dt,
        'tau': tau,
        'T_forward': T_forward,
        'T_tr': T_tr,
        't0_backward': t0_backward,
        't_sample': t_sample
    }

    saved_files = save_all_data_npz(
        spectrum=spectrum,
        Q_hist=Q_hist,
        R_hist=R_hist,
        C_samples=C_samples,
        V_samples=V_samples,
        params=params,
        results=results,
        prefix='lorenz_',
        save_csv_backup=False
    )

    print(f'\n{color_info("[info]")} to verify the data, run:')
    print(f'{color_info("[info]")}   python tests/verifications.py {saved_files["ginelli_data"]}')

    # show plot
    plt.show()

if __name__ == '__main__':
    main()
