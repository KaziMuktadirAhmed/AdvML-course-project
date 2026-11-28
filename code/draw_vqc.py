"""Draw the S2d (15 qubits, first 2 of 10 blocks) and S3c (5 qubits, 4 blocks) circuits with Qiskit's mpl drawer.
Run from the Project folder: python code/draw_vqc.py  (needs pylatexenc: pip install pylatexenc)
"""
import matplotlib; matplotlib.use("Agg")
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

def vqc(n, blocks, show_blocks=None):
    x = ParameterVector("x", 2 * n)
    th = ParameterVector("θ", 2 * blocks * n)
    qc = QuantumCircuit(n, 1, name="VQC")
    for q in range(n):
        qc.ry(x[q], q); qc.rx(x[n + q], q)
    qc.barrier(label="encoding")
    k = 0
    for b in range(show_blocks or blocks):
        for q in range(n):
            qc.cz(q, (q + 1) % n)
        for q in range(n):
            qc.rx(2 * th[k], q); k += 1
        for q in range(n):
            qc.ry(2 * th[k], q); k += 1
        qc.barrier(label=f"block {b + 1}")
    if show_blocks is None or show_blocks == blocks:
        qc.measure(0, 0)
    return qc

if __name__ == "__main__":
    style = {"fontsize": 13, "subfontsize": 10}
    # S2d: 15 qubits, 10 blocks -> show encoding + first 2 blocks
    qc = vqc(15, 10, show_blocks=2)
    fig = qc.draw("mpl", fold=-1, style=style)
    fig.suptitle("S2d VQC (15 qubits): dense encoding + first 2 of 10 identical blocks; readout ⟨Z₀⟩ on qubit 0 after block 10", fontsize=16, y=1.0)
    fig.savefig("figures/vqc_s2d_15q.png", dpi=130, bbox_inches="tight")
    # S3c: 5 qubits, all 4 blocks
    qc5 = vqc(5, 4)
    fig = qc5.draw("mpl", fold=-1, style=style)
    fig.suptitle("S3c VQC (5 qubits, complete): dense encoding + 4 blocks; readout ⟨Z₀⟩ on qubit 0", fontsize=16, y=1.02)
    fig.savefig("figures/vqc_s3c_5q.png", dpi=130, bbox_inches="tight")
    print("ok")
