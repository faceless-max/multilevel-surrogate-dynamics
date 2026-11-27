# Multilevel Surrogate Dynamics

**Multilevel sampling, statistical physics, and neural surrogates for uncertainty quantification in non-linear dynamical systems.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1xo07qcAxYt9RXQd3iKa2R4xJC8l-On9q)

---

## Overview

High-dimensional, non-linear dynamical systems present severe computational bottlenecks for Uncertainty Quantification (UQ) due to chaotic divergence, sensitive dependence on initial conditions, and expensive fine-scale numerical integration.

This repository provides a computational framework combining **Multilevel Monte Carlo (MLMC)** variance reduction, **statistical physics** formulations (e.g., invariant measures, Fokker–Planck / Langevin dynamics, or coarse-grained observables), and **neural surrogates** to accelerate ensemble forecasting and statistical moment estimation across spatial and temporal resolution hierarchies.

### Key Features
* **Multilevel Hierarchy Coupling:** Telescoping estimator combining low-cost neural surrogates at coarse levels with high-fidelity numerical solvers at fine levels to achieve unbiased statistical estimates at reduced computational cost.
* **Physics-Informed Neural Surrogates:** Neural operators / surrogate architectures designed to respect conservation laws, symmetries, or invariant distributions of the underlying non-linear dynamics.
* **Statistical Physics Diagnostics:** Built-in estimators for probability density functions (PDFs), auto-correlation functions, entropy production, and higher-order statistical moments.
* **Reproducible Experiments:** End-to-end Google Colab notebook and modular scripts for benchmarking variance decay and cost-accuracy trade-offs.

---

## Mathematical Formulation

Consider a non-linear dynamical system governed by:

$$\frac{du}{dt} = \mathcal{F}(u, \theta), \quad u(0) = u_0(\omega)$$

where $\theta$ denotes system parameters and $\omega \in \Omega$ represents stochasticity in initial conditions or forcing. For a quantity of interest $Q = \mathcal{G}(u)$, the multilevel estimator across levels $\ell = 0, 1, \dots, L$ approximates $\mathbb{E}[Q_L]$ via:

$$\mathbb{E}[Q_L] = \mathbb{E}[Q_0] + \sum_{\ell=1}^{L} \mathbb{E}[Q_\ell - Q_{\ell-1}]$$

By pairing trained neural surrogates at levels $\ell < L$ with high-fidelity solvers at level $L$, variance across consecutive levels decays rapidly, shifting the bulk of sample evaluations to fast surrogate models while preserving asymptotic accuracy.

---

## Repository Structure

```text
multilevel-surrogate-dynamics/
├── notebooks/
│   └── multilevel_surrogate_uq.ipynb   # Main Colab notebook & experiments
├── src/
│   ├── dynamics/                       # Non-linear ODE/PDE numerical solvers
│   ├── surrogates/                     # Neural network & operator architectures
│   ├── sampling/                       # MLMC & multifidelity estimators
│   └── diagnostics/                    # Statistical physics metrics & UQ bounds
├── configs/                            # Experiment hyperparameters
├── requirements.txt                    # Python dependencies
└── README.md
