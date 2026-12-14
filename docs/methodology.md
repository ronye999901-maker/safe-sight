# SafeSight Scientific & Mathematical Methodology

## 1. Physical Surrogate Safety Metrics

### 1.1 Time-to-Collision (TTC)
Time-to-Collision is defined as the expected duration before two vehicles collide if their current velocities and trajectories are maintained.

For two actors $A$ and $B$ with positions $\mathbf{p}_A, \mathbf{p}_B$ and velocity vectors $\mathbf{v}_A, \mathbf{v}_B$:

$$\mathbf{d}_{AB} = \mathbf{p}_B - \mathbf{p}_A, \quad d = \|\mathbf{d}_{AB}\|$$

$$\mathbf{u}_{AB} = \frac{\mathbf{d}_{AB}}{d}$$

The closing speed $v_{\text{closing}}$ is the projection of relative velocity onto the line of sight:

$$v_{\text{closing}} = (\mathbf{v}_A - \mathbf{v}_B) \cdot \mathbf{u}_{AB}$$

$$TTC = \begin{cases} \frac{d}{v_{\text{closing}}} & \text{if } v_{\text{closing}} > v_{\text{threshold}} \\ \infty & \text{if } v_{\text{closing}} \le v_{\text{threshold}} \end{cases}$$

### 1.2 Post-Encroachment Time (PET)
Post-Encroachment Time measures the time gap between the departure of vehicle $A$ from a shared conflict zone $\Omega$ and the arrival of vehicle $B$:

$$PET = t_{\text{entry}}(B, \Omega) - t_{\text{exit}}(A, \Omega)$$

If $t_{\text{entry}}(B, \Omega) < t_{\text{exit}}(A, \Omega)$, concurrent occupancy occurs ($PET = 0$, representing direct collision).

---

## 2. Risk Classification Tiers
- **CRITICAL** ($TTC < 1.5s$ or $PET < 1.0s$): Immediate automated collision avoidance warning.
- **HIGH** ($1.5s \le TTC < 2.5s$): Near-miss risk advisory.
- **MEDIUM** ($2.5s \le TTC < 4.0s$): Caution monitoring.
- **LOW** ($TTC \ge 4.0s$ or diverging): Normal traffic flow.

---

## 3. Temporal Deep Learning Architecture
SafeSight processes rolling temporal windows of feature vectors:
$$\mathbf{X}_t = [\mathbf{f}_{t-W+1}, \dots, \mathbf{f}_t], \quad \mathbf{f} \in \mathbb{R}^{D}$$

The Bi-LSTM with Temporal Attention mechanism weights critical turning or acceleration frames to output risk probabilities at future horizons $t + \Delta t$ (where $\Delta t \in \{500\text{ms}, 1000\text{ms}, 1500\text{ms}\}$).
