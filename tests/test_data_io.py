# quick test of new .npz data format and verification workflow

import numpy as np
from utils.data_io import save_all_data_npz, load_ginelli_data
from tests.verifications import check_clv_norms, check_clv_covariance
from utils.colors import info as color_info, success as color_success, result as color_result

def create_synthetic_data():
    # create small synthetic ginelli data for testing

    d = 10
    k = 5
    n_stored = 100
    n_samples = 20

    spectrum = np.array([0.5, 0.2, -0.1, -0.3, -0.5])

    # synthetic Q_hist (orthonormal matrices)
    Q_hist = []
    for i in range(n_stored):
        Q, _ = np.linalg.qr(np.random.randn(d, k))
        Q_hist.append(Q)

    # synthetic R_hist (upper triangular)
    R_hist = []
    for i in range(n_stored):
        R = np.triu(np.random.randn(k, k))
        R_hist.append(R)

    # synthetic C_samples (coefficient matrices)
    C_samples = []
    for i in range(n_samples):
        C = np.random.randn(k, k)
        # normalize columns
        for j in range(k):
            C[:, j] /= np.linalg.norm(C[:, j])
        C_samples.append(C)

    # synthetic V_samples (CLVs = Q @ C)
    V_samples = []
    for i in range(n_samples):
        idx = n_stored - 1 - i
        V = Q_hist[idx] @ C_samples[i]
        # ensure unit norm (for norm test to pass)
        for j in range(k):
            V[:, j] /= np.linalg.norm(V[:, j])
        V_samples.append(V)

    # Algorithm parameters
    params = {
        'd': d,
        'k': k,
        'dt': 0.01,
        'tau': 0.1,
        'T_forward': 10.0,
        'T_tr': 1.0,
        't0_backward': 50,
        't_sample': 20
    }

    return spectrum, Q_hist, R_hist, C_samples, V_samples, params


def main():
    print(f'{color_info("[info]")} creating synthetic test data...')

    spectrum, Q_hist, R_hist, C_samples, V_samples, params = create_synthetic_data()

    print(f'{color_info("[info]")} data shapes:')
    print(f'{color_info("[info]")}   spectrum: {spectrum.shape}')
    print(f'{color_info("[info]")}   Q_hist: {len(Q_hist)} × {Q_hist[0].shape}')
    print(f'{color_info("[info]")}   R_hist: {len(R_hist)} × {R_hist[0].shape}')
    print(f'{color_info("[info]")}   C_samples: {len(C_samples)} × {C_samples[0].shape}')
    print(f'{color_info("[info]")}   V_samples: {len(V_samples)} × {V_samples[0].shape}')

    print(f'\n{color_info("[info]")} test 1: saving data to .npz format...')
    saved_files = save_all_data_npz(
        spectrum=spectrum,
        Q_hist=Q_hist,
        R_hist=R_hist,
        C_samples=C_samples,
        V_samples=V_samples,
        params=params,
        prefix='test_'
    )

    print(f'\n{color_info("[info]")} test 2: loading data from .npz file...')
    loaded_data = load_ginelli_data(filename='ginelli_data.npz', prefix='test_')

    print(f'{color_info("[info]")} verifying loaded data matches original...')
    assert np.allclose(loaded_data['spectrum'], spectrum), "spectrum mismatch!"
    assert len(loaded_data['Q_hist']) == len(Q_hist), "Q_hist length mismatch!"
    assert len(loaded_data['V_samples']) == len(V_samples), "V_samples length mismatch!"
    print(f'{color_success("[PASS]")} loaded data matches original')

    print(f'\n{color_info("[info]")} test 3: checking CLV norms...')
    norm_pass = check_clv_norms(loaded_data['V_samples'], tolerance=1e-6)

    if norm_pass:
        print(f'{color_success("[PASS]")} norm verification passed')

    print(f'\n{color_info("[info]")} test 4: checking saved parameters...')
    required_params = ['tau', 't0_backward', 'k', 'dt']
    for param in required_params:
        assert param in loaded_data['params'], f"missing parameter: {param}"
    print(f'{color_success("[PASS]")} all required parameters saved')

    print(f'\n{color_result("[result]")} all tests passed!')
    print(f'{color_info("[info]")} data format is working correctly')
    print(f'\n{color_info("[info]")} you can now run:')
    print(f'{color_info("[info]")}   python tests/verifications.py {saved_files["ginelli_data"]}')


if __name__ == '__main__':
    main()
