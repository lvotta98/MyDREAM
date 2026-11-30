# Closed-cylinder BK relaxation

Electron self-collisions conserve number, energy and parallel momentum in a homogeneous cylinder. A drifting Maxwell–Jüttner distribution should therefore remain stationary. Two unequal counterstreaming populations should lose their beam structure while retaining their net momentum. A pair of equal beams would have zero net momentum by symmetry and could hide a momentum error.

These tests evolve one electron population using DREAM's nonlinear BK operator with fitted fluxes. The same distribution supplies the potentials and experiences the flux. The laboratory density is $2\times10^{19}\,\mathrm{m}^{-3}$, the Coulomb logarithm is 15, and the electric field, particle source and ion scattering are zero. The test uses a closed momentum domain, one radial cell and a pitch-resolved distribution. The prescribed temperature passed to the fitted quadrature sets a numerical scale.

## Initial conditions and diagnostics

Write $p=|\mathbf{p}|/(m_e c)$, $\xi=p_\parallel/p$ in normalized units, $\gamma=\sqrt{1+p^2}$, and $\theta=T/(m_e c^2)$. For a bulk proper momentum $u$, the sampled equilibrium has the shape

$$
M_u(p,\xi)\propto
\exp\!\left[-\frac{\sqrt{1+u^2}\,\gamma-u p\xi}{\theta}\right].
$$

- **Drifting equilibrium.** Initialize $M_u$ at $\theta=0.08$ and $u=0.28$. This gives a comoving temperature of 40.8799 keV and bulk speed $\beta c=0.269630c$. Any change in the distribution measures numerical error.
- **Unequal beams.** Initialize $M_{+u}+0.6M_{-u}$ at 10 keV with $u=3\sqrt{2\theta}$. The positive net momentum requires a moving final equilibrium. On each mesh the test determines its temperature and speed from the initial number, kinetic energy and signed parallel momentum, using the native cell volumes.

The final temperature and speed come from a separate particle-weighted fit of $\log f$ against $\gamma-1$ and $p\xi$. The shape error is the total variation distance $\tfrac12\sum_i|V_i f_i/n - V_i M_i/n_M|$ from the target predicted by the initial moments. Number, energy, negative population and signed momentum are checked at every saved step. The corresponding C++ test also evaluates the face fluxes on the analytic drifting equilibrium before time integration. [Native residual test](../../cxx/tests/DREAM/BraamsKarney.cpp)

## Measurements on the fitted operator

The runs used 60 equal timesteps to 0.14 s, 12 angular harmonics, $p_{\max}=4$, momentum faces proportional to $i^{1.25}$ and pitch faces $-\cos(j\pi/N_\xi)$. Columns 2 and 3 give the largest absolute change in signed parallel momentum relative to its initial value. Columns 4 and 5 give final total variation distance.

| Momentum × pitch cells | Drifting gas, momentum | Unequal beams, momentum | Drifting gas, shape | Unequal beams, shape |
|---|---:|---:|---:|---:|
| 24 × 16 | 2.623% | 3.260% | 0.01515 | 0.00621 |
| 48 × 16 | 1.179% | 2.951% | 0.00652 | 0.00612 |
| 24 × 32 | 2.188% | 1.176% | 0.01283 | 0.00326 |
| 48 × 32 | 0.731% | 0.821% | 0.00412 | 0.00301 |
| 96 × 32 | 0.311% | 0.711% | 0.00171 | 0.00289 |
| 48 × 64 | 0.620% | 0.331% | 0.00352 | 0.00250 |
| 96 × 64 | 0.199% | 0.210% | 0.00111 | 0.00240 |

At fixed pitch resolution the drifting gas benefits especially from momentum refinement. For the unequal beams the larger improvement comes from pitch refinement. The beam shape distance starts at 0.79788 on the finest mesh. After 0.14 s the fitted temperature is 58.4880 keV and the bulk speed is $0.118475c$. Their predictions are 58.4849 keV and $0.118221c$. The drifting gas reaches 40.8215 keV and $0.270192c$.

The native residual $\tau\sum_i |V_i C_i|/n$ is $6.389\times10^{-3}$, $1.255\times10^{-3}$ and $2.902\times10^{-4}$ along the jointly refined diagonal. The corresponding initial rates $\tau\dot P_\parallel/P_\parallel$ are $+1.311\times10^{-3}$, $+3.693\times10^{-4}$ and $+1.010\times10^{-4}$. Here $\tau=(2\theta)^{3/2}/\nu$, with $\nu=n\ln\Lambda\,(3.7592743\times10^{-19}\,\mathrm{m}^3\mathrm{s}^{-1})/(4\pi)$. The fine runs span 19.63 such times for the drifting gas and 11.47 for the beams, using each predicted equilibrium temperature.

### Controls and long-time behavior

Each change below starts from the 96 × 64 configuration. The domain control adds 24 momentum cells at the outer edge, preserving the interior grid to the precision of the specified boundary.

| Change | Peak momentum error, drifting gas | Peak momentum error, unequal beams |
|---|---:|---:|
| Baseline | 0.19872% | 0.21022% |
| Half the timestep | 0.19872% | 0.21325% |
| 18 angular harmonics | 0.19872% | 0.21364% |
| Extend to $p_{\max}=5.2868563$ | 0.19883% | 0.21018% |
| Evolve to 0.28 s at the original timestep | 0.39795% | 0.21022% |

At 0.28 s the drifting gas has gained 0.398% parallel momentum. Its initial residual has the same sign, and the bias approximately doubles when the integration time doubles. The beams continue to relax, reaching shape distance 0.000331 and a final momentum change of +0.165%. Across all 22 runs the maximum number drift is below $5\times10^{-16}$, the maximum relative energy drift is below $3.1\times10^{-9}$, and every saved distribution is nonnegative.

The [fitted flux](../../../src/Equations/Kinetic/BraamsKarney.cpp) applies a closed-domain energy constraint. The finite-grid residual and duration control identify parallel momentum conservation and preservation of the boosted equilibrium as the next numerical targets. Exact conservation of one moment alone would still allow a distortion of the shape, so the two regression checks measure different properties.

## Reproduction

Run from the root of the project DREAM checkout with its usual build dependencies.

```bash
cmake --build build --target dreami dreamtests -j4
build/tests/cxx/dreamtests dream/braamskarney
PYTHONPATH="$PWD/py" DREAMPATH="$PWD" OPENBLAS_NUM_THREADS=1 python3 tests/physics/runtests.py bk_relaxation
```

The registered test uses four meshes for each initial condition. Its 48 × 32 checks include less than 1% momentum error, improved momentum conservation under separate coordinate refinement and better than 1% agreement of the fitted temperature and speed. For the beams it also requires at least a hundredfold reduction of the shape distance. The C++ test includes the 96 × 64 residual.

The standalone entry point takes the distribution, momentum cells, pitch cells and destination directory. Each call writes the complete settings, output, solver log and measurement JSON.

```bash
runner=tests/physics/bk_relaxation/bk_relaxation.py
export OPENBLAS_NUM_THREADS=1
for gas in drift beams
do
    for mesh in '24 16' '48 16' '24 32' '48 32' '96 32' '48 64' '96 64'
    do
        read -r np nxi <<< "$mesh"
        python3 "$runner" "$gas" "$np" "$nxi" "runs/$gas-${np}x${nxi}"
    done
    python3 "$runner" "$gas" 96 64 "runs/$gas-time" --steps 120
    python3 "$runner" "$gas" 96 64 "runs/$gas-angular" --modes 18
    python3 "$runner" "$gas" 120 64 "runs/$gas-domain" --pmax 5.2868563
    python3 "$runner" "$gas" 96 64 "runs/$gas-extended" --duration 0.28 --steps 120
done
```
