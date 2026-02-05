import numpy as np
import matplotlib.pyplot as plt
from src.ginelli import ginelli_forward, ginelli_backward, compute_hyperbolicity_angles, plot_hyperbolicity
from utils.colors import result as color_result, info as color_info
from utils.data_io import save_all_data_npz

# SCS rate network test for Ginelli CLV algorithm
# testing hyperbolicity analysis on chaotic rate networks


def scs_dynamics(h, J, tau=1.0):
    # tau dhdt = -h + J tanh(h)
    
    return (-h + J @ np.tanh(h)) / tau

def scs_jacobian(h, J, tau=1.0):

    N = len(h)

    # derivative of tanh
    phi_prime = 1.0 - np.tanh(h) ** 2

    # jacobian
    D = (-np.eye(N) + J * phi_prime[np.newaxis, :]) / tau

    return D

def main():

    N = 500
    g = 2.0
    tau = 1.0

    np.random.seed(42)
    
    # coupling matrix N(0, g^2 / N), Jii = 0
    J = np.random.randn(N, N) * (g / np.sqrt(N))
    np.fill_diagonal(J, 0)

    # initial condition
    h0 = np.random.randn(N) * 0.1

    k = N               # compute all CLVS
    dt = 0.001          # integration time step
    tau_reorth = 1.0    # reorthonormalization interval
    T_forward = 5000.0  # forward sampling time
    T_tr = 500.0        # transient time for GSV convergence
    t0_backward = 500   # backward transient
    t_sample = 1000     # backward sampling

    def f(h):
        return scs_dynamics(h, J, tau=tau)

    def Jac(h):
        return scs_jacobian(h, J, tau=tau)

    # forward pass
    spectrum, Q_hist, R_hist, h_final, V_final = ginelli_forward(
        x0=h0,
        f=f,
        J=Jac,
        k=k,
        dt=dt,
        tau=tau_reorth,
        T_forward=T_forward,
        T_tr=T_tr,
        seed=42
    )

    print(f'{color_result("[result]")} lyapunov spectrum (first 10): {spectrum[:10]}')
    print(f'{color_result("[result]")} lyapunov spectrum (last 10): {spectrum[-10:]}')
    print(f'{color_result("[result]")} spectrum sum: {np.sum(spectrum):.2f} (expect ≈ {-N/tau:.2f})')

    # backward pass (ginelli CLV)
    C_samples, V_samples = ginelli_backward(
        Q_hist=Q_hist,
        R_hist=R_hist,
        k=k,
        t0_backward=t0_backward,
        t_sample=t_sample,
        seed=42
    )

    # compute hyperbolicity angles
    results = compute_hyperbolicity_angles(
        C_samples=C_samples,
        spectrum=spectrum,
        threshold=1e-3,
        return_tseries=True
    )

    fig = plot_hyperbolicity(results, system_name=f'Rate Network (N={N}, g={g})')
    output_path = f'plots/scs_N{N}_g{g:.1f}_hyperbolicity.png'
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'{color_result("[result]")} saved figure to {output_path}')

    # save data in efficient .npz format
    params = {
        'N': N,
        'g': g,
        'tau': tau,
        'k': k,
        'dt': dt,
        'tau_reorth': tau_reorth,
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
        prefix=f'scs_N{N}_g{g:.1f}_',
        save_csv_backup=False  # set to true to also save csv files
    )

    print(f'\n{color_info("[info]")} to verify the data, run:')
    print(f'{color_info("[info]")}   python tests/verifications.py {saved_files["ginelli_data"]}')

    plt.show()

if __name__ == '__main__':
    main()

