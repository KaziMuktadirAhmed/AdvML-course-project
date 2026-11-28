"""Slide 10 circuit: the 15-qubit S2d classifier, encoding + ONE block (all 10 blocks are identical).
Run from the Project folder: python code/draw_vqc_slide.py  -> figures/vqc_s2d_15q_1block.pdf
"""
import os, sys
import matplotlib; matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from draw_vqc import vqc   # noqa: E402  (draw_vqc only runs its own drawings under __main__)

from qiskit import QuantumCircuit   # noqa: E402
full = vqc(15, 10, show_blocks=1)
qc = QuantumCircuit(*full.qregs)       # same gates, without the unused classical bit line
for inst in full.data:
    qc.append(inst.operation, inst.qubits)
fig = qc.draw("mpl", fold=-1, style={"fontsize": 13, "subfontsize": 10})
out = os.path.join("figures", "vqc_s2d_15q_1block.pdf")
fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
print("saved", out)
