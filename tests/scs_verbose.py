import numpy as np
import matplotlib.pyplot as plt
from src.ode import rk4_step, euler_step
from src.ginelli import ginelli_backward, compute_hyperbolicity_angles, plot_hyperbolicity
from utils.colors import result as color_result, summary as color_summary
from utils.data_io import save_all_data

# SCS rate network test with logging
# monitoring forward pass convergence with detailed diagnostics

def ginelli_forward_verbose(
    x0, f, J,
    k=None,
    dt=1e-3,
    tau=0.1,
    T_forward=100.0,
    T_tr=10.0,
    seed=0,
    log_interval=100  # log diagnostics every N segments
):
    # forward pass with detailed convergence monitoring
    # logs spectrum estimates at regular intervals to track convergence

    x = np.array(x0, dtype=float)
    d = x.size
    if k is None:
        k = d
    rng = np.random.default_rng(seed)

    # init orthonormal V
    V = rng.standard_normal((d, k))
    Q, _ = np.linalg.qr(V)
    V = Q[:, :k]

    # forward transient: converge GS vectors
    n_tr_segs = int(np.round(T_tr / tau))
    n_steps_per_seg = int(np.round(tau / dt))

    print(f'[info] forward transient: {n_tr_segs} segments of {n_steps_per_seg} steps')
    print(f'[info] total transient steps: {n_tr_segs * n_steps_per_seg}')
    print(f'[info] total transient time: {T_tr:.2f}')

    # track transient diagnostics
    for seg in range(n_tr_segs):
        # integrate for tau
        for _ in range(n_steps_per_seg):
            x, V = euler_step(x, V, dt, f, J)

        # QR reorthonormalization
        Q, R = np.linalg.qr(V, mode='reduced')

        # enforcing pos diag
        diag = np.diag(R)
        signs = np.sign(diag)
        signs[signs == 0] = 1.0
        Q = Q * signs
        R = (signs[:, None]) * R

        V = Q

        # log transient progress
        if (seg + 1) % max(1, n_tr_segs // 10) == 0 or seg == n_tr_segs - 1:
            # compute instantaneous growth rates
            instant_rates = np.log(np.abs(np.diag(R))) / tau
            print(f'[info] transient seg {seg + 1}/{n_tr_segs} | instant rates (first 5): {instant_rates[:5]}')
            print(f'[info] transient seg {seg + 1}/{n_tr_segs} | instant rates (last 5): {instant_rates[-5:]}')

    print(f'[info] ✓ transient complete, GSVs converged')

    # forward dynamics + storage with verbose logging
    n_seg_forward = int(np.round(T_forward / tau))
    s = np.zeros(k)

    # storage for backward evol later
    Q_hist = []
    R_hist = []

    # convergence tracking
    spectrum_history = []
    spectrum_change_history = []
    prev_spectrum = None

    print(f'[info] forward storage: {n_seg_forward} segments')
    print(f'[info] total forward steps: {n_seg_forward * n_steps_per_seg}')
    print(f'[info] total forward time: {T_forward:.2f}')
    print(f'[info] logging every {log_interval} segments')
    print()

    for seg in range(n_seg_forward):

        # integrate for tau
        for _ in range(n_steps_per_seg):
            x, V = euler_step(x, V, dt, f, J)

        # QR reorthonormalization
        Q, R = np.linalg.qr(V, mode='reduced')

        # enforcing pos diag
        diag = np.diag(R)
        signs = np.sign(diag)
        signs[signs == 0] = 1.0
        Q = Q * signs
        R = (signs[:, None]) * R

        # sum Lyapunov spectrum
        s += np.log(np.abs(np.diag(R)))

        # store Q and R for backward evol
        Q_hist.append(Q.copy())
        R_hist.append(R.copy())

        V = Q

        # compute current spectrum estimate
        current_spectrum = s / ((seg + 1) * tau)
        spectrum_history.append(current_spectrum.copy())

        # compute change from previous estimate
        if prev_spectrum is not None:
            spectrum_change = np.abs(current_spectrum - prev_spectrum)
            spectrum_change_history.append(spectrum_change)
            max_change = np.max(spectrum_change)
            mean_change = np.mean(spectrum_change)
        else:
            max_change = np.nan
            mean_change = np.nan

        # detailed logging at intervals
        if (seg + 1) % log_interval == 0 or seg == n_seg_forward - 1:
            elapsed_time = (seg + 1) * tau
            print(f'{color_summary("[diag]")} seg {seg + 1}/{n_seg_forward} | t = {elapsed_time:.1f}')
            print(f'[info] spectrum estimate (first 10): {current_spectrum[:10]}')
            print(f'[info] spectrum estimate (last 10): {current_spectrum[-10:]}')
            print(f'[info] spectrum sum: {np.sum(current_spectrum):.4f}')

            if not np.isnan(max_change):
                print(f'[info] max change from prev: {max_change:.6e}')
                print(f'[info] mean change from prev: {mean_change:.6e}')

            # compute instant growth rates
            instant_rates = np.log(np.abs(np.diag(R))) / tau
            print(f'[info] instant rates (first 5): {instant_rates[:5]}')
            print(f'[info] instant rates (last 5): {instant_rates[-5:]}')

            # condition number of R
            cond_R = np.linalg.cond(R)
            print(f'[info] condition number of R: {cond_R:.2e}')
            print()

        prev_spectrum = current_spectrum.copy()

    spectrum = s / (n_seg_forward * tau)

    print(f'[info] ✓ forward pass complete')
    print(f'{color_result("[result]")} final spectrum: {spectrum}')

    # convergence summary
    if len(spectrum_change_history) > 0:
        spectrum_changes = np.array(spectrum_change_history)
        final_changes = spectrum_changes[-10:]  # last 10 changes

        print()
        print(f'{color_summary("[convergence]")} final 10 spectrum changes:')
        print(f'{color_result("[result]")} max changes: {np.max(final_changes, axis=1)}')
        print(f'{color_result("[result]")} mean changes: {np.mean(final_changes, axis=1)}')
        print(f'{color_result("[result]")} final max change: {np.max(final_changes[-1]):.6e}')
        print(f'{color_result("[result]")} final mean change: {np.mean(final_changes[-1]):.6e}')

    return spectrum, Q_hist, R_hist, x, V, spectrum_history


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
    log_interval = 50   # log every 50 segments

    print(f'{color_summary("[config]")} system parameters:')
    print(f'[info] N = {N}, g = {g}, tau = {tau}')
    print(f'[info] k = {k}, dt = {dt}, tau_reorth = {tau_reorth}')
    print(f'[info] T_forward = {T_forward}, T_tr = {T_tr}')
    print(f'[info] t0_backward = {t0_backward}, t_sample = {t_sample}')
    print()

    def f(h):
        return scs_dynamics(h, J, tau=tau)

    def Jac(h):
        return scs_jacobian(h, J, tau=tau)

    # forward pass with logging
    spectrum, Q_hist, R_hist, h_final, V_final, spectrum_history = ginelli_forward_verbose(
        x0=h0,
        f=f,
        J=Jac,
        k=k,
        dt=dt,
        tau=tau_reorth,
        T_forward=T_forward,
        T_tr=T_tr,
        seed=42,
        log_interval=log_interval
    )

    print()
    print(f'{color_result("[result]")} lyapunov spectrum (first 10): {spectrum[:10]}')
    print(f'{color_result("[result]")} lyapunov spectrum (last 10): {spectrum[-10:]}')
    print(f'{color_result("[result]")} spectrum sum: {np.sum(spectrum):.2f} (expect ≈ {-N/tau:.2f})')

    # plot spectrum convergence
    spectrum_history = np.array(spectrum_history)
    fig_conv, ax_conv = plt.subplots(1, 1, figsize=(10, 6))

    n_segs = len(spectrum_history)
    times = np.arange(1, n_segs + 1) * tau_reorth

    # plot first 10 and last 10 exponents
    for i in range(min(10, k)):
        ax_conv.plot(times, spectrum_history[:, i], label=f'λ_{i+1}', alpha=0.7)

    if k > 10:
        for i in range(k - 10, k):
            ax_conv.plot(times, spectrum_history[:, i], label=f'λ_{i+1}', alpha=0.7, linestyle='--')

    ax_conv.set_xlabel('Time')
    ax_conv.set_ylabel('Lyapunov exponent estimate')
    ax_conv.set_title(f'Spectrum Convergence (N={N}, g={g})')
    ax_conv.grid(True, alpha=0.3)
    ax_conv.legend(ncol=2, fontsize=8)

    conv_path = f'plots/scs_N{N}_g{g:.1f}_convergence.png'
    fig_conv.savefig(conv_path, dpi=300, bbox_inches='tight')
    print(f'{color_result("[result]")} saved convergence plot to {conv_path}')

    # backward pass (ginelli CLV)
    print()
    C_samples, V_samples = ginelli_backward(
        Q_hist=Q_hist,
        R_hist=R_hist,
        k=k,
        t0_backward=t0_backward,
        t_sample=t_sample,
        seed=42
    )

    # compute hyperbolicity angles
    print()
    results = compute_hyperbolicity_angles(
        C_samples=C_samples,
        spectrum=spectrum,
        threshold=1e-3,
        return_tseries=True
    )

    fig = plot_hyperbolicity(results, system_name=f'Rate Network (N={N}, g={g})')
    output_path = f'plots/scs_N{N}_g{g:.1f}_hyperbolicity_verbose.png'
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'{color_result("[result]")} saved figure to {output_path}')

    # save data to CSV
    print('\n[info] saving data to CSV files')
    saved_files = save_all_data(
        spectrum=spectrum,
        V_samples=V_samples,
        results=results,
        prefix=f'scs_N{N}_g{g:.1f}_verbose_',
        save_full_angles=False
    )

    plt.show()

if __name__ == '__main__':
    main()
