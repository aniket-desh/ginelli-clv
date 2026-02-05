import numpy as np
import matplotlib.pyplot as plt
from src.ode import euler_step, rk4_step
from utils.colors import result as color_result, error as color_error, summary as color_summary

def ginelli_forward(
    x0, f, J,
    k=None,          # number of CLVs (or exps) to compute
    dt=1e-3,         # integrator step
    tau=0.1,         # reorthonormalization interval (`k`)
    T_forward=100.0, # forward sampling time (t + t0)
    T_tr=10.0,       # transient time for GSV convergence
    seed=0
):
    # forward pass for Ginelli CLV algorithm
    # this is the Benettin QR algorithm modified to store Q, R
    x = np.array(x0, dtype=float)
    d = x.size
    if k is None:
        k = d # if k not specified, default to whole spectra
    rng = np.random.default_rng(seed)

    # init orthonormal V
    V = rng.standard_normal((d, k))
    Q, _ = np.linalg.qr(V)
    V = Q[:, :k]

    # forward transient: converge GS vectors
    n_tr_segs = int(np.round(T_tr / tau))
    n_steps_per_seg = int(np.round(tau / dt))

    print(f'[info] forward transient: {n_tr_segs} segments of {n_steps_per_seg} steps')

    for seg in range(n_tr_segs):
        # integrate for tau
        for _ in range(n_steps_per_seg):
            x, V = rk4_step(x, V, dt, f, J)

        # QR reorthonormalization
        Q, R = np.linalg.qr(V, mode='reduced')

        # enforcing pos diag
        diag = np.diag(R)
        signs = np.sign(diag)
        signs[signs == 0] = 1.0 # treating zero as pos
        Q = Q * signs
        R = (signs[:, None]) * R

        V = Q

    print(f'[info] ✓ transient complete, GSVs converged')

    # forward dynamics + storage
    n_seg_forward = int(np.round(T_forward / tau))
    s = np.zeros(k)

    # storage for backward evol later
    Q_hist = []
    R_hist = []

    print(f'[info] forward storage: {n_seg_forward} segments')

    for seg in range(n_seg_forward):

        # integrate for tau
        for _ in range(n_steps_per_seg):
            x, V = rk4_step(x, V, dt, f, J)

        # QR reorthonormalization
        Q, R = np.linalg.qr(V, mode='reduced')

        # enforcing pos diag
        diag = np.diag(R)
        signs = np.sign(diag)
        signs[signs == 0] = 1.0 # treating zero as pos
        Q = Q * signs
        R = (signs[:, None]) * R

        # sum Lyapunov spectrum
        s += np.log(np.abs(np.diag(R)))

        # store Q and R for backward evol
        Q_hist.append(Q.copy())    # store copies not refs
        R_hist.append(R.copy())    # store copies not refs

        V = Q

    spectrum = s / (n_seg_forward * tau)

    print(f'[info] ✓ forward pass complete')
    print(f'[info] spectrum: {spectrum}')

    return spectrum, Q_hist, R_hist, x, V

def ginelli_backward(
    Q_hist,                 # Q matrices from Benettin
    R_hist,                 # R matrices from Benettin
    k=None,                 # number of CLVs (default to all)
    t0_backward=50,         # backward transient time 
    t_sample=50,            # backward sampling time
    seed=0,
):
    # backward pass of Ginelli CLV algorithm
    # evolves coeff mat C backwards
    # find linear combinations of CLVs in GSV basis
    
    n_stored = len(Q_hist)
    d, k_full = Q_hist[0].shape # d=phase space dim, k=# of GSVs

    if k is None:
        k = k_full
    else:
        k = min(k, k_full)

    total_needed = t0_backward + t_sample
    if total_needed > n_stored:
        raise ValueError(
        f'not enough stored data: need {total_needed} time points, '
        f'but only have {n_stored}. increase T_forward or decrease t0_backward/t_sample.'
        )

    rng = np.random.default_rng(seed)

    idx_start = n_stored - 1 # starting at end
    C = np.zeros((k, k)) 
    for i in range(k):
        for j in range(i, k): #populate as upper-triangular
            C[i, j] = rng.standard_normal()

    # normalize each col to unit length
    # ensuring CLV norm = 1
    for j in range(k):
        norm = np.linalg.norm(C[:, j])
        C[:, j] /= norm

    print(f'[info] initialized C matrix with shape {C.shape}')

    # backward transient evol
    curr_idx = idx_start

    for step in range(t0_backward):

        if curr_idx < 0:
            raise ValueError(f'ran out of stored data during backwards evol')

        R = R_hist[curr_idx]
        R_k = R[:k, :k] # only computing first k CLVs

        # evolve C
        C_new = np.linalg.solve(R_k, C)
        C = C_new

        # normalize to remove growth factors, only need directional info
        for j in range(k):
            norm = np.linalg.norm(C[:j+1, j])
            C[:j+1, j] /= norm

        curr_idx -= 1 # backwards one tau interval

    # now backwards sampling
    C_samples = []
    V_samples = []
    for step in range(t_sample):
        C_samples.append(C.copy())

        if True:  # this used to be optional, but we'll always need this
            Q = Q_hist[curr_idx]
            Q_k = Q[:, :k] # first k cols

            V = Q_k @ C # (d, k)

            norms = np.linalg.norm(V, axis=0)
            if not np.allclose(norms, 1.0):
                print(f'[warning] CLV norms deviate from 1.0 at step {step}')
                print(f'[warning] norm range: [{norms.min():.6e}, {norms.max():.6e}]')
                print(f'[warning] max deviation: {np.max(np.abs(norms - 1.0)):.6e}')

                # Normalize V to ensure unit norm instead of crashing
                V = V / norms[np.newaxis, :]
            V_samples.append(V.copy())

        # move backward one step
        if step < t_sample - 1:

            if curr_idx < 0:
                raise ValueError('ran out of stored data during sampling')

            R = R_hist[curr_idx - 1]
            R_k = R[:k, :k]

            C = np.linalg.solve(R_k, C)

            # normalize again
            for j in range(k):
                norm = np.linalg.norm(C[:j+1, j])
                C[:j+1, j] /= norm
            curr_idx -= 1

    return C_samples, V_samples

def compute_hyperbolicity_angles(
    C_samples,        # list of C coeff matrices from backward pass
    spectrum,         # Lyapunov spectrum, descending
    threshold=1e-2,   # zero LE threshold
    return_tseries=True
):
    # compute angles between stable/unstable manifolds to quantify
    # hyperbolicity
    
    # theta_n = min_{i, j} angle(v_i, v_j)
    # v_i in unstable manifold, v_j in stable manifold

    # returns dictionary
    
    k = len(spectrum)

    is_unstable = spectrum > threshold
    is_stable = spectrum < -threshold
    is_neutral = np.abs(spectrum) <= threshold

    # count dims of each subspace
    n_unstable = np.sum(is_unstable)
    n_stable = np.sum(is_stable)
    n_neutral = np.sum(is_neutral)

    print(f'[info] Lyapunov spectrum: {spectrum}')
    print(f'[info] unstable directions: {n_unstable}')
    print(f'[info] stable directions: {n_stable}')
    print(f'[info] neutral directions: {n_neutral}')

    # need at least one stable/unstable direction
    if n_unstable == 0:
        print(f'{color_error("[error]")} no unstable directions, cannot compute angle')

    if n_stable == 0:
        print(f'{color_error("[error]")} no stable directions, cannot compute angle')

    idx_unstable = np.where(is_unstable)[0]    # indices of unstable CLVs
    idx_stable = np.where(is_stable)[0]        # indices of unstable CLVs
    idx_neutral = np.where(is_neutral)[0]      # indices of unstable CLVs

    print(f'[info] unstable CLV indices: {idx_unstable}')
    print(f'[info] stable CLV indices: {idx_stable}')
    if n_neutral > 0:
        print(f'[info] neutral CLV indices: {idx_neutral}')

    # at each time n, we have coeff matrix C_n
    # i-th col is the i-th CLV in the GSV basis
    # G_n is orthonormal, angles are preserved
        # ang(vi, vj) = ang(ci, cj)
    # theta = arccos(|u dot v|)

    n_samples = len(C_samples)
    min_angles = np.zeros(n_samples)

    if return_tseries:
        all_angles = np.zeros((n_samples, n_unstable, n_stable))


    for t_idx, C in enumerate(C_samples):
        # initialize min angle for this time step to max possible
        min_angle_at_t = np.pi / 2

        for i_idx, i in enumerate(idx_unstable):
            # extract i-th CLV coefs 
            c_unstable = C[:, i]

            for j_idx, j in enumerate(idx_stable):
                
                c_stable = C[:, j]
                dot_prod = np.dot(c_unstable, c_stable)
                cos_angle = np.abs(dot_prod)
                cos_angle = np.clip(cos_angle, 0.0, 1.0) # numerical issues
                angle = np.arccos(cos_angle)


                # we want the minimum angle
                if angle < min_angle_at_t:
                    min_angle_at_t = angle

                if return_tseries:
                    all_angles[t_idx, i_idx, j_idx] = angle

        min_angles[t_idx] = min_angle_at_t

    # compute stats
    # mean, std dev
    # histogram p(\theta), the prob. distribution

    print(f'{color_summary("[summary]")} angle statistics:')
    mean_angle = np.mean(min_angles)
    std_angle = np.std(min_angles)
    median_angle = np.median(min_angles)
    min_observed = np.min(min_angles)
    max_observed = np.max(min_angles)

    print(f'{color_result("[result]")} mean = {np.rad2deg(mean_angle):.2f} deg ({mean_angle:.3e} rad)')
    print(f'{color_result("[result]")} std = {np.rad2deg(std_angle):.2f} deg ({std_angle:.3e} rad)')
    print(f'{color_result("[result]")} median = {np.rad2deg(median_angle):.2f} deg ({median_angle:.3e} rad)')
    print(f'{color_result("[result]")} min = {np.rad2deg(min_observed):.2f} deg ({min_observed:.3e} rad)')
    print(f'{color_result("[result]")} max = {np.rad2deg(max_observed):.2f} deg ({max_observed:.3e} rad)')

    n_bins = 50
    counts, bin_edges = np.histogram(min_angles, bins=n_bins, density=True)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # hyperbolicity assessment
    # theta_min > 5 deg -> likely (near) hyperbolic
    # theta_min < 1 deg -> definitely not (existing tangencies)

    print(f'{color_summary("[summary]")} hyperbolicity assessment:')

    if min_observed > np.deg2rad(5.0):
        print(f'{color_result("[result]")} min angle = {np.rad2deg(min_observed):.2f} deg > 5 deg | system appears near hyperbolic')
    elif min_observed > np.deg2rad(1.0):
        print(f'{color_result("[result]")} min angle = {np.rad2deg(min_observed):.2f} deg in range 1-5 deg | system appears weakly nonhyperbolic')
        print('[info] some near tangencies present')
    else:
        print(f'{color_result("[result]")} min angle = {np.rad2deg(min_observed):.2f} deg < 1 deg | system strongly non-hyperbolic')
        print('[info] stable and unstable manifolds are nearly parallel')

    results = {
        'min_angles': min_angles,
        'mean_angle': mean_angle,
        'std_angle': std_angle,
        'median_angle': median_angle,
        'min_observed': min_observed,
        'max_observed': max_observed,
        'histogram': (bin_centers, counts),
        'n_unstable': n_unstable,
        'n_stable': n_stable,
        'n_neutral': n_neutral,
        'spectrum': spectrum,
        'threshold': threshold,
    }
    if return_tseries:
        results['all_angles'] = all_angles
    return results

def plot_hyperbolicity(results, system_name=''):

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # plot one: time series of min angle (top left)
    ax = axes[0, 0]
    min_angles = results['min_angles']
    t = np.arange(len(min_angles))

    ax.plot(t, np.rad2deg(min_angles), linewidth=0.5, alpha=0.7)
    ax.axhline(np.rad2deg(results['mean_angle']),
               color='r', linestyle='--',
               label=f'Mean: {np.rad2deg(results["mean_angle"]):.3f} deg')
    ax.set_xlabel('Time index')
    ax.set_ylabel('Minimum angle (degrees)')
    ax.set_title(f'{system_name} | Minimum Angle Time Series')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # plot two: manifold structure (top right)
    ax = axes[0, 1]
    spectrum = results['spectrum']
    threshold = results['threshold']

    colors = []
    for i, lam in enumerate(spectrum):
        if lam > threshold:
            colors.append('red')      # unstable
        elif lam < -threshold:
            colors.append('blue')     # stable
        else:
            colors.append('gray')     # neutral

    ax.bar(range(len(spectrum)), spectrum, color=colors, alpha=0.7, edgecolor='black')
    ax.axhline(0, color='k', linestyle='-', linewidth=0.8)
    ax.set_xlabel('CLV index')
    ax.set_ylabel('i-th Lyapunov exponent')
    ax.set_title(f'{system_name} | Lyapunov Spectrum')
    ax.grid(True, alpha=0.3)

    # legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='red', alpha=0.7, label=f'Unstable ({results["n_unstable"]})'),
        Patch(facecolor='gray', alpha=0.7, label=f'Neutral ({results["n_neutral"]})'),
        Patch(facecolor='blue', alpha=0.7, label=f'Stable ({results["n_stable"]})')
    ]
    ax.legend(handles=legend_elements)

    # plot three: histogram (bottom left)
    ax = axes[1, 0]
    bin_centers, counts = results['histogram']

    ax.bar(np.rad2deg(bin_centers), counts,
           width=np.rad2deg(bin_centers[1] - bin_centers[0]),
           alpha=0.7, edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Minimum angle (degrees)')
    ax.set_ylabel('Probability Density')
    ax.set_title(f'{system_name} | Angle Distribution')
    ax.grid(True, alpha=0.3)

    # add vert line at minimum observed
    ax.axvline(np.rad2deg(results['min_observed']),
               color='r', linestyle='--',
               label=f'Min: {np.rad2deg(results["min_observed"]):.3f} deg')
    ax.legend()

    # plot four: log-scale histogram (bottom right)
    ax = axes[1, 1]
    ax.bar(np.rad2deg(bin_centers), counts,
           width=np.rad2deg(bin_centers[1] - bin_centers[0]),
           alpha=0.7, edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Minimum angle (degrees)')
    ax.set_ylabel('Probability Density')
    ax.set_yscale('log')
    ax.set_title(f'{system_name} | Angle Distribution (Log Scale)')
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    return fig







