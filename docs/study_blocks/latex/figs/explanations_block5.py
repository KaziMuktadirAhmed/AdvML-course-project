"""Numbers used in the explanation boxes added to Block 5 (Nov 30). Paper convention: R_P(theta) = exp(-i theta P)."""
import numpy as np
from scipy.linalg import expm
rng=np.random.default_rng(2)
I=np.eye(2); X=np.array([[0,1],[1,0]],complex); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1.,-1]).astype(complex)
print("XZ == -ZX:", np.allclose(X@Z,-Z@X), " iXZ == Y:", np.allclose(1j*X@Z, Y), " XZ =", (X@Z).tolist())
th=0.3; V=expm(-1j*th*X)
for name,v in [("|0>",np.array([1,0])),("|+i>",np.array([1,1j])/np.sqrt(2))]:
    r=np.outer(v,v.conj()); lhs=np.trace(Z@V@r@V.conj().T).real
    rhs=np.cos(2*th)*np.trace(Z@r).real+np.sin(2*th)*np.trace(1j*X@Z@r).real
    print(f"key identity, rho={name}: lhs={lhs:.4f} rhs={rhs:.4f}")
g2=1/160; t=rng.normal(0,np.sqrt(g2),2_000_000)
print("E[cos 4t] sampled", np.mean(np.cos(4*t)), " exp(-8 g2)", np.exp(-8*g2))
print("E[cos^2 2t]", np.mean(np.cos(2*t)**2), (1+np.exp(-8*g2))/2, ">= 1-4g2 =", 1-4*g2)
print("E[sin^2 2t]", np.mean(np.sin(2*t)**2), (1-np.exp(-8*g2))/2, ">= 4g2(1-4g2) =", 4*g2*(1-4*g2))
print("e^-x >= 1-x at x=0.05:", np.exp(-0.05), 0.95)
print("Lemma B.2 example: E[(d/dth)^2] = 4 E[sin^2 2t] =", 4*np.mean(np.sin(2*t)**2), " bound 16 g2 (1-4g2) =", 16*g2*(1-4*g2))
for x in (2,4,10,40,1000): print(f"g({x}) = {(1-1/x)**x:.4f}")
print("e^-1 =", np.exp(-1))
print("sigma for gamma^2=1/160:", np.sqrt(1/160), " for 1/147456:", np.sqrt(1/147456))
print("||Z1Z2||_2 =", np.linalg.norm(np.kron(Z,Z),2), " ||XX+YY+ZZ||_2 =", np.linalg.norm(np.kron(X,X)+np.kron(Y,Y)+np.kron(Z,Z),2))
