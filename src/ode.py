import numpy as np

def rk4_step(x, V, dt, f, J):
    # one rk4 step for xdot = f(x), Vdot = J(x)V
    
    k1x = f(x)
    k1V = J(x) @ V

    x2 = x + 0.5 * dt * k1x
    V2 = V + 0.5 * dt * k1V
    k2x = f(x2)
    k2V = J(x2) @ V2

    x3 = x + 0.5 * dt * k2x
    V3 = V + 0.5 * dt * k2V
    k3x = f(x3)
    k3V = J(x3) @ V3

    x4 = x + dt * k3x
    V4 = V + dt * k3V
    k4x = f(x4)
    k4V = J(x4) @ V4

    x_next = x + (dt / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
    V_next = V + (dt / 6.0) * (k1V + 2 * k2V + 2 * k3V + k4V)
    
    return x_next, V_next

def euler_step(x, V, dt, f, J):
    # one forward Euler step for xdot = f(x), Vdot = J(x)V
    x_next = x + dt * f(x)
    V_next = V + dt * (J(x) @ V)
    return x_next, V_next

def discrete_map_step(x, V, f, J):
    # one step for discrete map: x_{n+1} = f(x_n), V_{n+1} = J(x_n) @ V_n
    x_next = f(x)
    V_next = J(x) @ V
    return x_next, V_next
