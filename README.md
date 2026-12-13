# BGW Bakry-Emery Curvature, CP-Breaking Dichotomy, and Spectral-Gap Phase Diagram

Companion MIT verification repository for the manuscript:

> **Bakry-Emery Curvature, CP-Breaking Dichotomy, and Spectral-Gap Phase Diagram of the Brezin-Gross-Witten Link Measure**
> Lluis Eriksson (2026)

## Main Results

1. **Theorem 1.1 (Ricci Constants, Off-Diagonal Elimination, and Horn-Dashen Duality):**
   Exact Frobenius-metric Ricci constants ($\rho_{\mathrm{SU}(N)} = N/2$, $\rho_{\mathrm{SO}(N)} = (N-2)/4$, $\rho_{\mathrm{Sp}(n)} = (n+1)/2$), pointwise off-diagonal elimination across $\mathrm{U}(N), \mathrm{SU}(N), \mathrm{SO}(N), \mathrm{Sp}(n)$, and unconditional non-Abelian global reduction on $\mathrm{SU}(N)$ via Horn weak majorization and the reverse $\sigma_{\min}$ inequality.
2. **Theorem 1.2 (Universal $N \le 3$ vs. $N \ge 4$ Curvature CP-Breaking Dichotomy):**
   In the parity-frustrated sector $N\pi - \theta \equiv \pi \pmod{2\pi}$, $\mathrm{SU}(2)$ ($\theta = \pi$) and $\mathrm{SU}(3)$ ($\theta = 0$, 4D QCD) attain their global Hessian floor at a CP-invariant matrix ($\Lambda_{\min} = \Lambda_{\min}^{\mathrm{CP}}$) for every singular spectrum $a_1 \ge a_2 \ge a_3 \ge 0$ (proved via an explicit 1-term trace SOS and 6-term integer SOS identity with 70 positive even-degree remainder monomials). For every $N \ge 4$ on $A_r = e^{i\theta_{\mathrm{frust}}/N}\mathrm{diag}(r, 1, \dots, 1)$, the exact global CP-invariant floor over all $\tilde{U} \in \mathrm{O}^-(N)$ is $-v_{\mathrm{flip}}(r)$, and for every $r > r_c^{\mathrm{sym}}(N)$ (obeying $r_c^{\mathrm{sym}}(N) = 1 + \frac{\pi^2}{2(N-1)} + \frac{\pi^4}{8(N-1)^2} + O(N^{-3})$) the global curvature minimizer unconditionally breaks CP ($r_c(N) \le r_c^{\mathrm{sym}}(N)$).
3. **Theorem 1.3 (Non-Abelian Abelianization, Spectral-Winding Barrier, Universal $\phi^4$ Dashen Transition, Heron Barrier, and $\mathrm{SO}(N)$ Minimal Manifold):**
   Complete critical-point Abelianization, exact all-$N$ Dashen $\theta = \pi$ classification via $\Delta_H(A) = \sum_{j<N} a_j^{-1} - a_N^{-1}$, topological separation of $\Omega = \{V_A < E_{\mathrm{inv}}\}$ via the locally constant principal spectral winding $W(U) \in 2\mathbb{Z}+1$, universal second-order ($\phi^4$) criticality for every $N \ge 3$ via all-$N$ cubic superadditivity, exact rational Heron barrier $\Delta E_{\mathrm{CP}}(\mathrm{SU}(3)) = \frac{1}{2} a_1 a_2 a_3 (a_1^{-1} + a_2^{-1} - a_3^{-1})^2$, and the $\mathrm{SO}(N)$ parity-flip minimal manifold $\mathbb{RP}^{m-1}$.
4. **Theorem 1.4 (Four-Regime Dynamical Spectral-Gap Structure and Strong-Coupling Log-Sobolev Bounds):**
   Strong-coupling Bakry-Emery fast mixing, subcritical $\Theta(\beta)$ relaxation (via a self-contained Witten-commutator and IMS proof valid even at degenerate saddles), one-sided critical Dashen $\phi^4$ upper bound $O(\beta^{1/2})$, one-sided supercritical exponential CP-freezing upper bound $\beta^{2 + d_G/2} e^{-\beta \Delta E_{\mathrm{CP}}(A)}$ with zero $\varepsilon$-loss, and the exact $\mathrm{SO}(N)$ Goldstone spectral-gap limit $\lim_{\beta \to \infty} \lambda_1(\mathrm{SO}(N), \beta A) = m/4$ for every lowest-singular-value multiplicity $m \ge 2$.
5. **Theorem 1.5 (Anisotropic Negative-Dimension Jack Cumulants, Recalled Baik-Rains Factorizations, and Schur-Hook Topological Decay):**
   Specialization of classical $\mathrm{O}(N) \leftrightarrow \mathrm{Sp}(-2n)$ Jack-hypergeometric duality and Baik-Rains Toeplitz-Hankel factorizations to anisotropic central-moment variance ($K_2^G \le 0$) and skewness ($K_3^G$) laws, plus an unconditional non-asymptotic Schur hook-length exponential decay bound on $\chi_{\mathrm{top},N}(\lambda)$ for $0 < \lambda < 2/e$.

## Four-Layer Verification Scope

Analytic theorems (Horn-Dashen minimax reduction, Morse theory, Witten-Laplacian and Morse-Bott spectral gaps, and analytic Jack/Toeplitz identities) are proved by hand in `paper/main.tex`. The four machine-verified layers cover the exact algebraic identities, high-precision intervals, adversarial matrix checks, and Lean 4 formalization of the finite-dimensional polynomial/integer-SOS components:

| Layer | Artifact | Verified Scope |
| :--- | :--- | :--- |
| 1 (Exact $\mathbb{Z}/\mathbb{Q}$) | `src/verify_zero_float.py` | Strict `AST=(0,0,0)` (0 floats, 0 `/`, 0 `float()`): 11 Ricci constants from explicit Lie bases, $\mathrm{SU}(3)$ 1-term trace SOS + 6-term secular SOS (70 positive monomials), $N=4..7$ CP-breaking rational witnesses, Heron barrier, cubic superadditivity, rational Goldstone entry-bound identity, algebraic Jack cumulant duality ($d=1..3$), 32 Barnes hook identities. |
| 2 (High-prec. / IV) | `src/hp_certify.py` | Outward-rounded 30-digit-certified `mpmath.iv` enclosures (at 55-digit working precision) of $r_c^{\mathrm{sym}}(N)$ ($N=4..11, 21, 51, 101$); non-interval 60-digit `mpmath.mp` evaluations of 24 Toeplitz-Hankel checks (max rel. err. $1.68\times 10^{-58}$), 72 Schur-hook bound checks, and $\chi_{\mathrm{top},N}(\lambda)$ table. |
| 3 (Adversarial Tests) | `tests/test_bgw_adversarial.py` | 9/9 tests under `pytest -W error`: AST/cert replay, off-diagonal elimination, Horn-Dashen duality, 2,000 random $\mathrm{SU}(3)$ checks + $N=4..6$ CP-breaking, $\mathrm{O}^-(N)$ optimality, and unconstrained multi-start checks, asymmetric nonnegative-cosine negative control, Heron/quartic checks, twisted CP map and degenerate-saddle check, direct Weyl-quadrature Baik-Rains checks, plus 1D reduced-slice dynamical scaling illustration and exact $\mathrm{SO}(2)$ gap. |
| 4 (Lean 4.36.0) | `lean/BgwRigidity.lean`, `lean/AuditAxioms.lean` | 33/33 pure-`Init` polynomial/integer-SOS theorems (15 core algebraic proof certificates, 15 helper lemmas and polynomial/rational checks, 3 arithmetic smoke tests; quantified over `Int`, extending to $\mathbb{R}$), compiled with `-DwarningAsError=true`, zero `sorry`, zero `Classical.choice`, zero `native_decide`, all axioms strictly within `{propext, Quot.sound}` (9 axiom-free), using constructive ring normalizer `ZRing`. |

## Reproducing All Checks

CI runs on Python 3.12 with pinned dependencies (`pytest==8.3.4`, `mpmath==1.3.0`, `numpy==2.2.3`, `scipy==1.15.2`, `sympy==1.14.0`) and Lean 4.36.0 (locally verified on Python 3.12.3 / `pytest 9.2.0` as well):

```bash
python3 src/verify_zero_float.py --out /tmp/zf.json && diff -u certificates/zero_float_certificates.json /tmp/zf.json
python3 src/hp_certify.py --out /tmp/hp.json && diff -u certificates/hp_interval_certificates.json /tmp/hp.json
pytest -W error -v tests/test_bgw_adversarial.py
cd lean && lake build BgwRigidity && lake env lean -DwarningAsError=true AuditAxioms.lean
```

## License

MIT License. Copyright (c) 2026 Lluis Eriksson.
