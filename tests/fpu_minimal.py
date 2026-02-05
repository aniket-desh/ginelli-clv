import numpy as np
import matplotlib.pyplot as plt
from src.ginelli import (ginelli_forward, ginelli_backward,
                     compute_hyperbolicity_angles, plot_hyperbolicity)
from utils.colors import result as color_result
from utils.data_io import save_all_data

# FPU chain test for Ginelli CLV algorithm
# testing hyperbolicity analysis on a hamiltonian system

def fpu_dynamics(state, alpha=1.0):
    L = len(state) // 2
    q = state[:L]
    p = state[L:]

    # forcing function
    def F(x):
        return x + alpha * x ** 3

    # compute forces w/ periodic BC
    q_diff_right = np.roll(q, -1) - q
    q_diff_left = q - np.roll(q, 1)

    # eqn of motion
    q_ddot = F(q_diff_right) - F(q_diff_left)
    
    # hamiltonian dynamics [dot q, dot p] = [p, ddot q]
    dqdt = p
    dpdt = q_ddot

    return np.concatenate([dqdt, dpdt])

def fpu_jacobian(state, alpha=1.0):
    # jacobian of FPU dynamics
    
    # state = [q1, ..., qL, p1, ..., pL]
    L = len(state) // 2
    q = state[:L]

    def dF(x):
        return 1.0 + 3.0 * alpha * x ** 2

    q_diff_right = np.roll(q, -1) - q
    q_diff_left = q - np.roll(q, 1)

    hessian = np.zeros((L, L))
    for i in range(L):
        # diagonal term
        hessian[i, i] = -(dF(q_diff_right[i]) + dF(q_diff_left[i]))

        # off diagal (nearest neighbors w/ periodic BC)
        i_next = (i + 1) % L
        i_prev = (i - 1) % L

        hessian[i, i_next] = dF(q_diff_right[i])
        hessian[i, i_prev] = dF(q_diff_left[i])

    N = 2 * L
    J = np.zeros((N, N))
    J[:L, L:] = np.eye(L) # dqdot/dp = I
    J[L:, :L] = hessian   # dpdot/dq = Hessian

    return J

def fpu_energy(state, alpha=1.0):
    # compute total energy
    L = len(state) // 2
    q = state[:L]
    p = state[L:]

    T = 0.5 * np.sum(p ** 2)

    q_diff = np.roll(q, -1) - q # periodic
    U = 0.5 * np.sum(q_diff ** 2) + 0.25 * alpha * np.sum(q_diff ** 4)

    return T + U

def fpu_ic(L, energy_density, seed=42):
    # generate ICs given energy density

    np.random.seed(seed)

    p = np.random.randn(L)
    q = 0.1 * np.random.randn(L)

    p -= np.mean(p)

    state = np.concatenate([q, p])

    E_target = energy_density * L
    E_current = fpu_energy(state)

    scale = np.sqrt(E_target / E_current)

    state *= scale

    return state

def main():
    from utils.colors import info as color_info

    print(f'{color_info("[info]")} testing ginelli algorithm on fpu chain')

    # fpu chain parameters
    alpha = 1.0
    energy_density = 10.0  # e = H/L (reduced for numerical stability with euler)

    # system sizes to test
    # L_values = [16, 32, 64, 128]

    # for demonstration, we'll run the full analysis on L=16
    # (running all sizes would take considerable time)
    L = 16

    print(f'{color_info("[info]")} FPU chain with L={L} oscillators')
    print(f'{color_info("[info]")} energy density E/L = {energy_density}')
    print(f'{color_info("[info]")} nonlinearity alpha = {alpha}')

    # initial condition
    x0 = fpu_ic(L, energy_density, seed=42)

    print(f'{color_info("[info]")} initial energy = {fpu_energy(x0, alpha):.6f}')

    # algorithm parameters
    k = 2 * L  # compute all CLVs for the full phase space
    dt = 1e-4  # integration timestep (smaller for stability)
    tau = 0.1  # reorthonormalization interval
    T_forward = 100.0  # forward sampling time (reduced for demo)
    T_tr = 20.0  # transient time for GSV convergence
    t0_backward = 50  # backward transient (number of tau intervals)
    t_sample = 50  # backward sampling (number of tau intervals)

    # create dynamics functions with fpu parameters
    def f(x):
        return fpu_dynamics(x, alpha=alpha)

    def J(x):
        return fpu_jacobian(x, alpha=alpha)

    # step 1: forward pass (benettin algorithm with storage)
    print(f'{color_info("[info]")} starting forward pass...')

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

    print(f'{color_result("[result]")} lyapunov spectrum computed')
    print(f'{color_result("[result]")} sum of spectrum = {np.sum(spectrum):.6e} (should be ~0 for hamiltonian)')

    # verify energy conservation
    E_final = fpu_energy(x_final, alpha)
    E_initial = fpu_energy(x0, alpha)
    print(f'{color_info("[info]")} energy conservation check:')
    print(f'{color_info("[info]")}   initial energy = {E_initial:.6f}')
    print(f'{color_info("[info]")}   final energy   = {E_final:.6f}')
    print(f'{color_info("[info]")}   relative error = {abs(E_final - E_initial) / E_initial:.6e}')

    # step 2: backward pass (ginelli CLV)
    print(f'{color_info("[info]")} starting backward pass...')

    C_samples, V_samples = ginelli_backward(
        Q_hist=Q_hist,
        R_hist=R_hist,
        k=k,
        t0_backward=t0_backward,
        t_sample=t_sample,
        seed=42
    )

    print(f'{color_result("[result]")} CLVs computed')

    # step 3: compute hyperbolicity angles
    print(f'{color_info("[info]")} computing hyperbolicity angles...')

    results = compute_hyperbolicity_angles(
        C_samples=C_samples,
        spectrum=spectrum,
        threshold=1e-2,  # tighter threshold for hamiltonian system
        return_tseries=True
    )

    # step 4: plot results
    fig = plot_hyperbolicity(results, system_name=f'FPU Chain (L={L})')

    # create plots directory if it doesn't exist
    import os
    os.makedirs('plots', exist_ok=True)

    # save figure
    output_path = f'plots/fpu_hyperbolicity_L{L}.png'
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'{color_result("[result]")} figure saved to {output_path}')

    # save data to CSV
    print(f'{color_info("[info]")} saving data to CSV files')
    saved_files = save_all_data(
        spectrum=spectrum,
        V_samples=V_samples,
        results=results,
        prefix=f'fpu_L{L}_',
        save_full_angles=False  # Set to True to save all pairwise angles
    )

    # show plot
    plt.show()

if __name__ == '__main__':
    main()

