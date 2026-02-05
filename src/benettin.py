import numpy as np
from src.ode import rk4_step, euler_step

def benettin(
    x0, f, J,
    k=None,   # number of exponents
    dt=1e-3,  # integrator step
    tau=0.1,  # reorthonormalization interval
    T=100.0,  # measurement time
    Ttr=10.0, # transient time
    seed=0
):
    x = np.array(x0, dtype=float)
    d = x.size
    if k is None:
        k = d
    rng = np.random.default_rng(seed)

    # transient (only x)
    ntr = int(np.round(Ttr / dt))
    for _ in range(ntr):
        x, _ = euler_step(x, 
                          np.zeros((d, k)), 
                          dt, 
                          f, 
                          lambda z: np.zeros((d, d)))

    # init orthonormal deviation bundle V (d x k)
    V = rng.standard_normal((d, k))
    Q, _ = np.linalg.qr(V)
    V = Q[:, :k] # top k (if k=d, then V = Q)

    # main loop
    nseg = int(np.round(T / tau))
    nsteps_per_seg = int(np.round(tau / dt))
    s = np.zeros(k)

    for _ in range(nseg):
        for _ in range(nsteps_per_seg):
            x, V = rk4_step(x, V, dt, f, J)

        # qr reorthonormalization
        Q, R = np.linalg.qr(V, mode='reduced')

        # enforce positive diagonal
        diag = np.diag(R)
        signs = np.sign(diag)
        signs[signs == 0] = 1.0
        Q = Q * signs
        R = (signs[:, None]) * R

        s += np.log(np.abs(np.diag(R)))
        V = Q # reset

    spectrum = s / (nseg * tau)
    return spectrum
