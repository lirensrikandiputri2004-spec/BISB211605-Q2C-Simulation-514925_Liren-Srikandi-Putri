import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ---- Parameters (from exam table) ----
V1max = 5.0   # Max rate of v1
Km1   = 2.0   # Michaelis constant for v1
Ki    = 3.0   # Inhibition constant
X     = 10.0  # External substrate (held constant)
k2    = 1.0   # A -> B
k3    = 0.8   # B -> P
k4    = 0.3   # A -> Byproduct

# ---- Rate laws ----
def v1_rate(P):
    return (V1max * X) / ((Km1 + X) * (1.0 + P / Ki))

def odes(t, y):
    A, B, P = y
    v1 = v1_rate(P)
    v2 = k2 * A
    v3 = k3 * B
    v4 = k4 * A
    dA = v1 - v2 - v4
    dB = v2 - v3
    dP = v3
    return [dA, dB, dP]

# ---- Initial conditions: empty pools at t=0 ----
y0 = [0.0, 0.0, 0.0]
t_span = (0, 48)              # 48-hour fermentation cycle
t_eval = np.linspace(*t_span, 500)

sol = solve_ivp(odes, t_span, y0, t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-10)

A, B, P = sol.y

# ---- Report some key values ----
print(f"Steady-state-ish values at t=48h: A={A[-1]:.4f}, B={B[-1]:.4f}, P={P[-1]:.4f}")
print(f"v1 at t=0  (P=0):   {v1_rate(0):.4f}")
print(f"v1 at t=48 (P={P[-1]:.2f}): {v1_rate(P[-1]):.4f}")

# ---- Plot ----
plt.figure(figsize=(8, 5.5))
plt.plot(sol.t, A, label='[A]', linewidth=2)
plt.plot(sol.t, B, label='[B]', linewidth=2)
plt.plot(sol.t, P, label='[P]', linewidth=2)
plt.xlabel('Time (hours)')
plt.ylabel('Concentration (a.u.)')
plt.title('Kinetic Simulation with Allosteric (Non-Competitive) Feedback Inhibition of v1 by P')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('/home/claude/simulation_figure.png', dpi=150)
print("Saved figure.")
