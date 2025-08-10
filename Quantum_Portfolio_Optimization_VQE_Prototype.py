"""
Quantum for Portfolio Optimization — VQE Prototype
Author: Mahaboob Hussain (GitHub: SMHUSSAIN)

This script contains the full prototype pipeline as runnable Python code.
Recommended: run it in a virtualenv with the required packages installed:
  pip install yfinance numpy pandas scipy matplotlib pennylane pennylane-qiskit qiskit

Sections:
  1) Data download (yfinance) or use synthetic data
  2) Classical Baseline (Markowitz continuous + greedy binary)
  3) Problem formulation (binary mean-variance -> Hamiltonian)
  4) PennyLane VQE implementation (simulator)
  5) Evaluation
"""

# ---- Imports ----
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# The quantum parts use PennyLane; if you don't have it installed, skip quantum cells.
try:
    import pennylane as qml
    from pennylane import numpy as pnp
    from pennylane import Hamiltonian, PauliZ
    pennylane_available = True
except Exception as e:
    print('PennyLane not available in this environment:', e)
    pennylane_available = False

# ---- 1) Data (synthetic example) ----
np.random.seed(42)
n_assets = 8
mu = np.random.uniform(0.05, 0.18, size=n_assets)  # annual expected returns (synthetic)
A = np.random.normal(0, 0.15, size=(n_assets, n_assets))
cov = np.dot(A, A.T)  # positive-definite covariance

print('Synthetic expected returns (mu):', np.round(mu,3))
print('Covariance matrix shape:', cov.shape)

# ---- 2) Classical baseline: Markowitz continuous ----
def markowitz_continuous(mu, cov, risk_aversion=1.0):
    n = len(mu)
    P = cov
    H = risk_aversion * P
    def obj(x):
        return 0.5 * x.dot(H).dot(x) - mu.dot(x)
    cons = ({'type':'eq', 'fun': lambda x: np.sum(x)-1})
    bounds = [(0,1) for _ in range(n)]
    x0 = np.ones(n)/n
    res = minimize(obj, x0, bounds=bounds, constraints=cons)
    return res.x, res.fun

x_cont, val_cont = markowitz_continuous(mu, cov, risk_aversion=1.0)
print('\\nContinuous Markowitz solution (weights):', np.round(x_cont,3))
print('Objective value:', val_cont)

# ---- 3) Greedy binary heuristic (k=3) ----
def greedy_binary_selection(mu, cov, k=3):
    scores = mu / np.sqrt(np.diag(cov))
    idx = np.argsort(scores)[-k:][::-1]
    x = np.zeros_like(mu)
    x[idx] = 1.0 / k
    return x, idx

k = 3
x_bin, sel_idx = greedy_binary_selection(mu, cov, k=k)
print('\\nGreedy binary selection indices:', sel_idx)
print('Greedy binary weights:', x_bin)

# ---- 4) Build Q and c for binary mean-variance objective ----
lambda_risk = 1.0
Q = lambda_risk * cov * (1/(k**2))
c = mu * (1/k)
print('\\nQ matrix and c vector prepared for binary objective.')

# ---- 5) Convert to Hamiltonian (PennyLane) and run VQE (if available) ----
if pennylane_available:
    n = n_assets
    # Build Hamiltonian via PauliZ operators
    coeffs = []
    ops = []
    const = 0.0

    # Linear terms from -c^T z -> map to Z: z=(1 - Z)/2 => -c*z => -c/2 + c/2 Z
    for i in range(n):
        ci = c[i]
        const += -ci/2
        coeffs.append(ci/2)
        ops.append(PauliZ(i))

    # Quadratic terms Q_ij z_i z_j => expand and add Pauli terms (i<j)
    for i in range(n):
        for j in range(i+1, n):
            qij = 0.5 * Q[i,j]
            const += qij * 0.25
            # -qij/4 * Z_i
            coeffs.append(-qij * 0.25)
            ops.append(PauliZ(i))
            # -qij/4 * Z_j
            coeffs.append(-qij * 0.25)
            ops.append(PauliZ(j))
            # +qij/4 * Z_i Z_j
            coeffs.append(qij * 0.25)
            ops.append(PauliZ(i) @ PauliZ(j))

    # Simple penalty (illustrative) for cardinality enforcement
    penalty = 5.0
    for i in range(n):
        coeffs.append(penalty * (-0.5))
        ops.append(PauliZ(i))

    H = Hamiltonian(coeffs, ops)
    print('\\nHamiltonian constructed with', len(coeffs), 'terms (plus constant term).')

    # VQE setup
    dev = qml.device('default.qubit', wires=n)
    def ansatz(params, wires):
        qml.templates.StronglyEntanglingLayers(params, wires=wires)

    layers = 2
    params = pnp.random.random(size=(layers, n, 3), requires_grad=True)

    @qml.qnode(dev, interface='autograd')
    def cost_qnode(params):
        ansatz(params, wires=range(n))
        return qml.expval(H)

    opt = qml.AdamOptimizer(stepsize=0.1)
    max_iters = 60
    params_opt = params
    print('\\nStarting VQE optimization (this may take some time)...')
    for it in range(max_iters):
        params_opt, val = opt.step_and_cost(lambda v: cost_qnode(v), params_opt)
        if it % 10 == 0:
            print(f'Iter {it:3d} | Cost = {val:.6f}')
    print('Final VQE cost:', val)

    # Sample from the optimized circuit to get bitstrings (optional)
    @qml.qnode(dev, interface='autograd')
    def sample_qnode(params):
        ansatz(params, wires=range(n))
        return qml.sample(qml.PauliZ(wires=range(n)))

    try:
        samples = sample_qnode(params_opt)
        print('Sample shape:', np.array(samples).shape)
    except Exception as e:
        print('Sampling failed:', e)

else:
    print('\\nPennyLane not available; skipping quantum steps. Install PennyLane and re-run for VQE.')


# ---- 6) Evaluation guidance ----
print('\\nEvaluation guidance: Compare the binary portfolios sampled from VQE to greedy and continuous baselines.')
print('Compute objective values (mean-variance) and cardinality satisfaction. Tune penalty and layers for improved performance.')

# End of script
