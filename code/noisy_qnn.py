"""S3c: the QNN classifier in a noisy hardware simulation (Qiskit Aer + IBM fake-backend noise model).

Same idea as noisy.py (E4b), with data input added. The circuit for one image x and weights theta is
    dense encoding  RY(x_q) then RX(x_{n+q}) on qubit q   (raw Qiskit/PennyLane angles, as qnn.py encoding="dense")
    ansatz          blocks x (CZ ring -> RX -> RY), paper angle convention (angle_scale 2), as ansatz.py
    output          <Z_0>
It is built ONCE with the image as circuit parameters, transpiled ONCE to the fake backend (real layout, native
gates, SWAPs for the CZ ring), and evaluated with the Aer EstimatorV2: density-matrix method with the backend's
noise model ("on"), or the exact statevector ("off"). No shot noise.

Gradient of the batch MSE  L = mean_i (f(x_i, theta) - y_i)^2  by the parameter-shift rule (paper Eq. 2):
    dL/dtheta_k = mean_i 2 (f_i - y_i) * [f_i(theta + s e_k) - f_i(theta - s e_k)] * factor
so each image costs 2P + 1 circuits, and the whole batch is ONE Estimator call (B * (2P + 1) parameter rows).
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.noise import NoiseModel
from qiskit_aer.primitives import EstimatorV2
from qiskit_ibm_runtime import fake_provider


def classifier_circuit(n, blocks, angle_scale=2.0):
    x = ParameterVector("x", 2 * n)
    theta = ParameterVector("t", 2 * blocks * n)
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.ry(x[q], q)
        qc.rx(x[n + q], q)
    k = 0
    for _ in range(blocks):
        for q in range(n):
            qc.cz(q, (q + 1) % n)
        for q in range(n):
            qc.rx(angle_scale * theta[k], q); k += 1
        for q in range(n):
            qc.ry(angle_scale * theta[k], q); k += 1
    return qc, x, theta


class NoisyQNN:
    """f(theta, X) = <Z_0> for every row of X, and the parameter-shift gradient of the batch MSE."""

    def __init__(self, backend, n, blocks, angle_scale=2.0, seed_transpiler=0):
        self.fake = getattr(fake_provider, backend)()
        self.n, self.blocks, self.P = n, blocks, 2 * blocks * n
        qc, x, theta = classifier_circuit(n, blocks, angle_scale)
        self.isa = transpile(qc, backend=self.fake, optimization_level=1, seed_transpiler=seed_transpiler)
        # column order of a parameter row = order of isa.parameters; map our (x, theta) into it
        order = {p: i for i, p in enumerate(self.isa.parameters)}
        missing = [p.name for p in list(x) + list(theta) if p not in order]
        if missing:
            raise RuntimeError(f"transpiler dropped parameters {missing}")
        self.col_x = np.array([order[p] for p in x])
        self.col_t = np.array([order[p] for p in theta])
        z0 = SparsePauliOp.from_sparse_list([("Z", [0], 1.0)], num_qubits=n)
        self.obs = z0.apply_layout(self.isa.layout)
        ops = self.isa.count_ops()
        self.two_qubit_gates = int(sum(v for k, v in ops.items() if k in ("cx", "ecr", "cz", "swap")))
        self.depth = self.isa.depth()
        nm = NoiseModel.from_backend(self.fake)
        self.est = {
            "off": EstimatorV2(options={"backend_options": {"method": "statevector"}, "default_precision": 0.0}),
            "on": EstimatorV2(options={"backend_options": {"method": "density_matrix", "noise_model": nm},
                                       "default_precision": 0.0}),
        }
        self.shift, self.factor = np.pi / (2 * angle_scale), angle_scale / 2
        self.circuit_evals = 0

    def _rows(self, thetas, X):
        """Parameter rows for every (theta, x) pair: thetas (T, P), X (B, 2n) -> (B*T, n_params), image-major."""
        T, B = len(thetas), len(X)
        R = np.empty((B * T, len(self.isa.parameters)))
        R[:, self.col_t] = np.tile(thetas, (B, 1))
        R[:, self.col_x] = np.repeat(X, T, axis=0)
        return R

    def _evs(self, rows, noise, chunk=4096):
        self.circuit_evals += len(rows)
        out = [np.asarray(self.est[noise].run([(self.isa, self.obs, rows[i:i + chunk])]).result()[0].data.evs,
                          dtype=float) for i in range(0, len(rows), chunk)]
        return np.concatenate(out)

    def predict(self, theta, X, noise):
        return self._evs(self._rows(np.asarray(theta, float).reshape(1, -1), X), noise)

    def metrics(self, theta, X, y, noise):
        out = self.predict(theta, X, noise)
        return float(np.mean((out - y) ** 2)), float(np.mean(np.sign(out) == y))

    def loss_and_grad(self, theta, X, y, noise):
        p = np.asarray(theta, dtype=float).reshape(-1)
        E = np.eye(self.P)
        thetas = np.vstack([p, p + self.shift * E, p - self.shift * E])          # (2P + 1, P)
        ev = self._evs(self._rows(thetas, X), noise).reshape(len(X), 2 * self.P + 1)
        f = ev[:, 0]
        df = self.factor * (ev[:, 1:self.P + 1] - ev[:, self.P + 1:])          # (B, P)
        r = f - y
        return float(np.mean(r ** 2)), (2.0 / len(X)) * (r @ df)
