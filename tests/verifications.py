import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
from src.ginelli import ginelli_forward, ginelli_backward
from src.ginelli import compute_hyperbolicity_angles, plot_hyperbolicity
from utils.colors import result as color_result, info as color_info, error as color_error, success as color_success, summary as color_summary
from utils.data_io import save_all_data, load_ginelli_data

def check_clv_norms(V_samples, tolerance=1e-6):
    # checking if all CLVs have unit norm

    all_pass = True
    max_deviation = 0.0

    for t_idx, V in enumerate(V_samples):
        norms = np.linalg.norm(V, axis=0) #norms of each col
        deviations = np.abs(norms - 1.0)
        max_dev_t = np.max(deviations)
        max_deviation = max(max_deviation, max_dev_t)

        if max_dev_t > tolerance:
            print(f'{color_error("[FAIL]")} t={t_idx}, max deviation={max_dev_t:.2e}')
            all_pass = False

    if all_pass:
        print(f'{color_success("[PASS]")} all CLVs have unit norm (max deviation: {max_deviation:.2e})')
    else:
        print(f'{color_error("[FAIL]")} some CLVs deviate from unit norm (max deviation: {max_deviation:.2e})')

    return all_pass

def check_clv_covariance(V_samples,
                         C_samples,
                         Q_hist,
                         R_hist,
                         spectrum,
                         tau,
                         t0_backward,
                         tolerance=1e-6):

    # checks covariance property, D(t) @ v_i(t) \propto v_i(t + \tau)
    # verifies directions are preserved

    n_samples = len(V_samples)
    k = V_samples[0].shape[1]
    n_stored = len(Q_hist)

    # map V_samples indices to Q_hist indices
    # V_samples[i] corresponds to Q_hist[n_stored - 1 - t0_back - i]

    def get_hist_idx(sample_idx):
        return n_stored - 1 - t0_backward - sample_idx

    n_steps_counted = 0

    max_direction_error = 0.0
    all_pass = True

    print(f'{color_info("[info]")} checking all consecutive pairs for CLV covariance')

    # check all consecutive pairs for direction
    for sample_idx in range(n_samples - 1):
        # get indices in forward history

        hist_idx_t = get_hist_idx(sample_idx + 1)
        hist_idx_tp1 = get_hist_idx(sample_idx)

        # skip if out of bounds
        if hist_idx_t < 0 or hist_idx_tp1 >= n_stored or hist_idx_t >= n_stored - 1:
            continue

        # get coeff matrices
        C_t = C_samples[sample_idx + 1]
        C_tp1 = C_samples[sample_idx]

        # get R matrix at t
        R_t = R_hist[hist_idx_t]

        # check each CLV
        for i in range(k):
            c_i_t = C_t[:, i]
            c_i_tp1 = C_tp1[:, i]

            # propagate coeff forward: R(t) @ c_i(t)
            propagated = R_t[:k, :k] @ c_i_t
            propagated_norm = np.linalg.norm(propagated)

            # check direction (should be exact)
            propagated_dir = propagated / propagated_norm
            dot_prod = np.abs(np.dot(propagated_dir, c_i_tp1))
            direction_error = 1.0 - dot_prod
            max_direction_error = max(max_direction_error, direction_error)

            if direction_error > 1e-6:
                print(f'{color_error("[FAIL]")} t={sample_idx}, CLV {i}: direction error={direction_error:.2e}')
                print(f'{color_info("[info]")}   |<propagated, c(t + tau)>| = {dot_prod:.6f}')
                all_pass = False

        n_steps_counted += 1

    print(f'\n{color_summary("[summary]")} CLV covariance verification:')
    print(f'{color_info("[info]")}   checked {n_steps_counted} time steps')
    print(f'{color_info("[info]")}   max direction error: {max_direction_error:.2e}')

    if all_pass:
        print(f'{color_success("[PASS]")} CLV covariance property verified')
        print(f'{color_info("[info]")}   all CLVs transform covariantly (directions preserved)')
        print(f'{color_info("[info]")}   growth rates from forward pass: {spectrum}')
    else:
        print(f'{color_error("[FAIL]")} CLV covariance property violated')
        print(f'{color_info("[info]")}   check: backward transient (t0_backward), integration accuracy (dt)')

    return all_pass


def run_verifications_from_file(data_file, norm_tolerance=1e-6, covariance_tolerance=1e-3):
    # load ginelli data from file and run verification tests

    print(f'{color_info("[info]")} loading data from {data_file}...')

    data = load_ginelli_data(filename=Path(data_file).name, prefix='')

    spectrum = data['spectrum']
    Q_hist = data['Q_hist']
    R_hist = data['R_hist']
    C_samples = data['C_samples']
    V_samples = data['V_samples']
    params = data['params']

    print(f'{color_info("[info]")} loaded data:')
    print(f'{color_info("[info]")}   spectrum shape: {spectrum.shape}')
    print(f'{color_info("[info]")}   Q_hist length: {len(Q_hist)}')
    print(f'{color_info("[info]")}   R_hist length: {len(R_hist)}')
    print(f'{color_info("[info]")}   C_samples length: {len(C_samples)}')
    print(f'{color_info("[info]")}   V_samples length: {len(V_samples)}')
    print(f'{color_info("[info]")}   parameters: {params}')

    tau = params.get('tau', 1.0)
    t0_backward = params.get('t0_backward', 500)

    print(f'\n{color_summary("[summary]")} running verification tests...\n')

    print(f'{color_info("[info]")} test 1: checking CLV norms...')
    norm_pass = check_clv_norms(V_samples, tolerance=norm_tolerance)

    print(f'\n{color_info("[info]")} test 2: checking CLV covariance...')
    covariance_pass = check_clv_covariance(
        V_samples=V_samples,
        C_samples=C_samples,
        Q_hist=Q_hist,
        R_hist=R_hist,
        spectrum=spectrum,
        tau=tau,
        t0_backward=t0_backward,
        tolerance=covariance_tolerance
    )

    print(f'\n{color_summary("[summary]")} verification complete:')
    if norm_pass and covariance_pass:
        print(f'{color_success("[PASS]")} all verification tests passed')
    else:
        print(f'{color_error("[FAIL]")} some verification tests failed')
        if not norm_pass:
            print(f'{color_error("[FAIL]")}   - CLV norm test failed')
        if not covariance_pass:
            print(f'{color_error("[FAIL]")}   - CLV covariance test failed')

    return {
        'norm_pass': norm_pass,
        'covariance_pass': covariance_pass,
        'all_pass': norm_pass and covariance_pass
    }


def main():
    # run verifications from command line

    parser = argparse.ArgumentParser(
        description='run verification tests on saved ginelli CLV data'
    )
    parser.add_argument(
        'data_file',
        type=str,
        help='path to .npz file containing ginelli data'
    )
    parser.add_argument(
        '--norm-tol',
        type=float,
        default=1e-6,
        help='tolerance for CLV norm check (default: 1e-6)'
    )
    parser.add_argument(
        '--cov-tol',
        type=float,
        default=1e-3,
        help='tolerance for covariance check (default: 1e-3)'
    )

    args = parser.parse_args()

    results = run_verifications_from_file(
        data_file=args.data_file,
        norm_tolerance=args.norm_tol,
        covariance_tolerance=args.cov_tol
    )

    exit(0 if results['all_pass'] else 1)


if __name__ == '__main__':
    main()



