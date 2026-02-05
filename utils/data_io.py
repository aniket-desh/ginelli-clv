import numpy as np
import os
from pathlib import Path

def ensure_data_dir():
    """Create data/ directory if it doesn't exist."""
    data_dir = Path('data')
    data_dir.mkdir(exist_ok=True)
    return data_dir

def save_spectrum(spectrum, filename='spectrum.csv', prefix=''):
    """
    Save Lyapunov spectrum to CSV.

    Parameters:
        spectrum: 1D numpy array of Lyapunov exponents
        filename: output filename (default: 'spectrum.csv')
        prefix: optional prefix for filename (e.g., 'lorenz_')

    Returns:
        Path to saved file
    """
    data_dir = ensure_data_dir()

    if prefix:
        filename = f'{prefix}{filename}'

    filepath = data_dir / filename

    # Create header and save
    header = 'index,lyapunov_exponent'
    data = np.column_stack([np.arange(len(spectrum)), spectrum])

    np.savetxt(filepath, data, delimiter=',', header=header, comments='', fmt='%d,%.10e')

    return filepath

def save_clv_samples(V_samples, filename='clv_vectors.csv', prefix=''):
    """
    Save covariant Lyapunov vectors (CLVs) to CSV.

    Parameters:
        V_samples: list of CLV arrays, each of shape (d, k)
                   d = phase space dimension
                   k = number of CLVs
        filename: output filename (default: 'clv_vectors.csv')
        prefix: optional prefix for filename (e.g., 'lorenz_')

    Returns:
        Path to saved file
    """
    data_dir = ensure_data_dir()

    if prefix:
        filename = f'{prefix}{filename}'

    filepath = data_dir / filename

    # Determine dimensions
    n_samples = len(V_samples)
    if n_samples == 0:
        raise ValueError("V_samples is empty - no CLV data to save!")

    d, k = V_samples[0].shape

    if k == 0:
        raise ValueError(f"V_samples contains arrays with k=0 CLVs - no vectors to save! Shape: ({d}, {k})")

    # Build header
    # Format: time_index,clv_index,dim_0,dim_1,dim_2,...,dim_{d-1}
    header = 'time_index,clv_index,' + ','.join([f'dim_{i}' for i in range(d)])

    # Flatten all samples into rows
    rows = []
    for t_idx, V in enumerate(V_samples):
        for clv_idx in range(k):
            # Each row: [time_index, clv_index, vector components...]
            row = [t_idx, clv_idx] + V[:, clv_idx].tolist()
            rows.append(row)

    if len(rows) == 0:
        raise ValueError(f"No rows generated from V_samples! n_samples={n_samples}, d={d}, k={k}")

    # Save to CSV
    np.savetxt(filepath, rows, delimiter=',', header=header, comments='',
               fmt=['%d', '%d'] + ['%.10e'] * d)

    return filepath

def save_angle_timeseries(min_angles, filename='angles_timeseries.csv', prefix=''):
    """
    Save minimum angle time series to CSV.

    Parameters:
        min_angles: 1D numpy array of minimum angles over time (in radians)
        filename: output filename (default: 'angles_timeseries.csv')
        prefix: optional prefix for filename (e.g., 'lorenz_')

    Returns:
        Path to saved file
    """
    data_dir = ensure_data_dir()

    if prefix:
        filename = f'{prefix}{filename}'

    filepath = data_dir / filename

    # Create header and save
    # Include both radians and degrees
    header = 'time_index,angle_radians,angle_degrees'
    data = np.column_stack([
        np.arange(len(min_angles)),
        min_angles,
        np.rad2deg(min_angles)
    ])

    np.savetxt(filepath, data, delimiter=',', header=header, comments='',
               fmt='%d,%.10e,%.10e')

    return filepath

def save_angle_statistics(results, filename='angle_statistics.csv', prefix=''):
    """
    Save angle statistics to CSV.

    Parameters:
        results: dictionary from compute_hyperbolicity_angles()
        filename: output filename (default: 'angle_statistics.csv')
        prefix: optional prefix for filename (e.g., 'lorenz_')

    Returns:
        Path to saved file
    """
    data_dir = ensure_data_dir()

    if prefix:
        filename = f'{prefix}{filename}'

    filepath = data_dir / filename

    # Extract statistics
    stats = {
        'mean_angle_rad': results['mean_angle'],
        'mean_angle_deg': np.rad2deg(results['mean_angle']),
        'std_angle_rad': results['std_angle'],
        'std_angle_deg': np.rad2deg(results['std_angle']),
        'median_angle_rad': results['median_angle'],
        'median_angle_deg': np.rad2deg(results['median_angle']),
        'min_observed_rad': results['min_observed'],
        'min_observed_deg': np.rad2deg(results['min_observed']),
        'max_observed_rad': results['max_observed'],
        'max_observed_deg': np.rad2deg(results['max_observed']),
        'n_unstable': results['n_unstable'],
        'n_stable': results['n_stable'],
        'n_neutral': results['n_neutral'],
        'threshold': results['threshold'],
    }

    # Write as key-value pairs
    with open(filepath, 'w') as f:
        f.write('statistic,value\n')
        for key, value in stats.items():
            f.write(f'{key},{value}\n')

    return filepath

def save_angle_histogram(results, filename='angle_histogram.csv', prefix=''):
    """
    Save angle histogram to CSV.

    Parameters:
        results: dictionary from compute_hyperbolicity_angles()
        filename: output filename (default: 'angle_histogram.csv')
        prefix: optional prefix for filename (e.g., 'lorenz_')

    Returns:
        Path to saved file
    """
    data_dir = ensure_data_dir()

    if prefix:
        filename = f'{prefix}{filename}'

    filepath = data_dir / filename

    # Extract histogram data
    bin_centers, counts = results['histogram']

    # Create header and save
    header = 'bin_center_rad,bin_center_deg,probability_density'
    data = np.column_stack([
        bin_centers,
        np.rad2deg(bin_centers),
        counts
    ])

    np.savetxt(filepath, data, delimiter=',', header=header, comments='',
               fmt='%.10e,%.10e,%.10e')

    return filepath

def save_all_angles(all_angles, idx_unstable, idx_stable,
                   filename='all_angles.csv', prefix=''):
    """
    Save all pairwise angles between unstable and stable CLVs.

    Parameters:
        all_angles: 3D numpy array of shape (n_samples, n_unstable, n_stable)
        idx_unstable: indices of unstable CLVs
        idx_stable: indices of stable CLVs
        filename: output filename (default: 'all_angles.csv')
        prefix: optional prefix for filename (e.g., 'lorenz_')

    Returns:
        Path to saved file
    """
    data_dir = ensure_data_dir()

    if prefix:
        filename = f'{prefix}{filename}'

    filepath = data_dir / filename

    n_samples, n_unstable, n_stable = all_angles.shape

    # Build header
    header = 'time_index,unstable_clv_idx,stable_clv_idx,angle_radians,angle_degrees'

    # Flatten into rows
    rows = []
    for t_idx in range(n_samples):
        for i_idx in range(n_unstable):
            for j_idx in range(n_stable):
                angle_rad = all_angles[t_idx, i_idx, j_idx]
                angle_deg = np.rad2deg(angle_rad)
                row = [t_idx, idx_unstable[i_idx], idx_stable[j_idx], angle_rad, angle_deg]
                rows.append(row)

    # Save to CSV
    np.savetxt(filepath, rows, delimiter=',', header=header, comments='',
               fmt='%d,%d,%d,%.10e,%.10e')

    return filepath

def save_all_data(spectrum, V_samples, results, prefix='', save_full_angles=False):
    """
    Convenience function to save all data at once.

    Parameters:
        spectrum: 1D numpy array of Lyapunov exponents
        V_samples: list of CLV arrays
        results: dictionary from compute_hyperbolicity_angles()
        prefix: optional prefix for all filenames (e.g., 'lorenz_')
        save_full_angles: if True, save all pairwise angles (can be large!)

    Returns:
        Dictionary of saved file paths
    """
    saved_files = {}

    print('[info] saving data to CSV files...')

    # Save spectrum
    saved_files['spectrum'] = save_spectrum(spectrum, prefix=prefix)
    print(f'[info] saved spectrum to {saved_files["spectrum"]}')

    # Save CLV vectors
    saved_files['clv_vectors'] = save_clv_samples(V_samples, prefix=prefix)
    print(f'[info] saved CLV vectors to {saved_files["clv_vectors"]}')

    # Save angle time series
    saved_files['angle_timeseries'] = save_angle_timeseries(
        results['min_angles'], prefix=prefix
    )
    print(f'[info] saved angle time series to {saved_files["angle_timeseries"]}')

    # Save angle statistics
    saved_files['angle_statistics'] = save_angle_statistics(results, prefix=prefix)
    print(f'[info] saved angle statistics to {saved_files["angle_statistics"]}')

    # Save histogram
    saved_files['angle_histogram'] = save_angle_histogram(results, prefix=prefix)
    print(f'[info] saved angle histogram to {saved_files["angle_histogram"]}')

    # Optionally save all pairwise angles
    if save_full_angles and 'all_angles' in results:
        # Need to get unstable/stable indices
        spectrum = results['spectrum']
        threshold = results['threshold']
        idx_unstable = np.where(spectrum > threshold)[0]
        idx_stable = np.where(spectrum < -threshold)[0]

        saved_files['all_angles'] = save_all_angles(
            results['all_angles'],
            idx_unstable,
            idx_stable,
            prefix=prefix
        )
        print(f'[info] saved all pairwise angles to {saved_files["all_angles"]}')

    print('[info] all data saved successfully')

    return saved_files


def save_ginelli_data(
    spectrum,
    Q_hist,
    R_hist,
    C_samples,
    V_samples,
    params,
    filename='ginelli_data.npz',
    prefix=''
):
    # save complete ginelli algorithm output to compressed .npz format

    data_dir = ensure_data_dir()

    if prefix:
        filename = f'{prefix}{filename}'

    filepath = data_dir / filename

    # convert lists to 3D arrays for efficient storage
    Q_hist_array = np.array(Q_hist) if Q_hist else np.array([])
    R_hist_array = np.array(R_hist) if R_hist else np.array([])
    C_samples_array = np.array(C_samples) if C_samples else np.array([])
    V_samples_array = np.array(V_samples) if V_samples else np.array([])

    np.savez_compressed(
        filepath,
        spectrum=spectrum,
        Q_hist=Q_hist_array,
        R_hist=R_hist_array,
        C_samples=C_samples_array,
        V_samples=V_samples_array,
        **params
    )

    return filepath


def load_ginelli_data(filename='ginelli_data.npz', prefix=''):
    # load ginelli algorithm output from compressed .npz format

    data_dir = Path('data')

    if prefix:
        filename = f'{prefix}{filename}'

    filepath = data_dir / filename

    if not filepath.exists():
        raise FileNotFoundError(f'data file not found: {filepath}')

    data = np.load(filepath, allow_pickle=False)

    spectrum = data['spectrum']
    Q_hist_array = data['Q_hist']
    R_hist_array = data['R_hist']
    C_samples_array = data['C_samples']
    V_samples_array = data['V_samples']

    # convert 3D arrays back to lists
    Q_hist = [Q_hist_array[i] for i in range(len(Q_hist_array))] if Q_hist_array.size > 0 else []
    R_hist = [R_hist_array[i] for i in range(len(R_hist_array))] if R_hist_array.size > 0 else []
    C_samples = [C_samples_array[i] for i in range(len(C_samples_array))] if C_samples_array.size > 0 else []
    V_samples = [V_samples_array[i] for i in range(len(V_samples_array))] if V_samples_array.size > 0 else []

    # extract parameters (all remaining keys)
    params_keys = set(data.keys()) - {'spectrum', 'Q_hist', 'R_hist', 'C_samples', 'V_samples'}
    params = {key: data[key].item() if data[key].ndim == 0 else data[key] for key in params_keys}

    data.close()

    return {
        'spectrum': spectrum,
        'Q_hist': Q_hist,
        'R_hist': R_hist,
        'C_samples': C_samples,
        'V_samples': V_samples,
        'params': params
    }


def save_all_data_npz(
    spectrum,
    Q_hist,
    R_hist,
    C_samples,
    V_samples,
    params,
    results=None,
    prefix='',
    save_csv_backup=False
):
    # save all ginelli data in efficient .npz format

    from utils.colors import info as color_info

    saved_files = {}

    print(f'{color_info("[info]")} saving data in efficient .npz format...')

    saved_files['ginelli_data'] = save_ginelli_data(
        spectrum=spectrum,
        Q_hist=Q_hist,
        R_hist=R_hist,
        C_samples=C_samples,
        V_samples=V_samples,
        params=params,
        prefix=prefix
    )
    print(f'{color_info("[info]")} saved ginelli data to {saved_files["ginelli_data"]}')

    file_size = saved_files['ginelli_data'].stat().st_size / (1024 * 1024)
    print(f'{color_info("[info]")} file size: {file_size:.2f} MB')

    if results is not None:
        hyperbolicity_filename = f'{prefix}hyperbolicity.npz' if prefix else 'hyperbolicity.npz'
        hyperbolicity_path = ensure_data_dir() / hyperbolicity_filename

        np.savez_compressed(
            hyperbolicity_path,
            min_angles=results.get('min_angles', []),
            mean_angle=results.get('mean_angle', 0),
            std_angle=results.get('std_angle', 0),
            median_angle=results.get('median_angle', 0),
            min_observed=results.get('min_observed', 0),
            max_observed=results.get('max_observed', 0),
            n_unstable=results.get('n_unstable', 0),
            n_stable=results.get('n_stable', 0),
            n_neutral=results.get('n_neutral', 0),
            threshold=results.get('threshold', 0),
            histogram_bins=results['histogram'][0] if 'histogram' in results else [],
            histogram_counts=results['histogram'][1] if 'histogram' in results else [],
            all_angles=results.get('all_angles', []) if 'all_angles' in results else []
        )
        saved_files['hyperbolicity'] = hyperbolicity_path
        print(f'{color_info("[info]")} saved hyperbolicity data to {saved_files["hyperbolicity"]}')

    if save_csv_backup:
        print(f'{color_info("[info]")} saving csv backup files...')
        saved_files['spectrum_csv'] = save_spectrum(spectrum, prefix=prefix)
        saved_files['clv_vectors_csv'] = save_clv_samples(V_samples, prefix=prefix)
        if results is not None:
            saved_files['angle_timeseries_csv'] = save_angle_timeseries(
                results['min_angles'], prefix=prefix
            )

    print(f'{color_info("[info]")} all data saved successfully')

    return saved_files
