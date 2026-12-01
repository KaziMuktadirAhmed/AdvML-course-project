"""Numbers used in the explanation boxes added to Block 7 (Nov 30). Library convention R_P(phi) = exp(-i phi P/2)."""
import numpy as np, itertools
from scipy.linalg import expm
I=np.eye(2); X=np.array([[0,1],[1,0]],complex); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1.,-1]).astype(complex)
R=lambda P,a: expm(-1j*a*P/2)
a,b=1.9,0.7; psi=R(X,b)@R(Y,a)@np.array([1,0]); rho=np.outer(psi,psi.conj())
n=np.real([np.trace(P@rho) for P in (X,Y,Z)]); print("Bloch n =",np.round(n,3))
print("rho == (I + nx X + ny Y + nz Z)/2:", np.allclose(rho,(I+n[0]*X+n[1]*Y+n[2]*Z)/2))
th=0.5; U=R(Y,th); M=U.conj().T@Z@U
c={L:np.real(np.trace(M@P))/2 for L,P in zip("IXYZ",(I,X,Y,Z))}; print("c_P =",{k:round(v,4) for k,v in c.items()}, " sum c^2 =", sum(v*v for v in c.values()))
f_exp=c["X"]*n[0]+c["Y"]*n[1]+c["Z"]*n[2]; f_dir=np.real((U@psi).conj()@Z@(U@psi)); print("f expansion =",round(f_exp,4)," direct =",round(f_dir,4))
print("number of strings, N=2:", len(list(itertools.product("IXYZ",repeat=2))), " N=15:", 4**15)
# 2-qubit expansion check with entangling circuit
CZ=np.diag([1,1,1,-1.]).astype(complex); k=np.kron
U2=k(R(Y,0.4),R(X,0.9))@CZ@k(R(X,0.3),R(Y,-0.6)); M2=U2.conj().T@k(Z,I)@U2
P1={"I":I,"X":X,"Y":Y,"Z":Z}
x2=[(1.9,0.7),(0.4,2.5)]; ns=[]
for (aa,bb) in x2:
    v=R(X,bb)@R(Y,aa)@np.array([1,0]); r=np.outer(v,v.conj()); ns.append({L:np.real(np.trace(P1[L]@r)) for L in "IXYZ"})
tot=0; s2=0
for s in itertools.product("IXYZ",repeat=2):
    cP=np.real(np.trace(M2@k(P1[s[0]],P1[s[1]])))/4; s2+=cP**2; tot+=cP*ns[0][s[0]]*ns[1][s[1]]
v=np.kron(*[R(X,bb)@R(Y,aa)@np.array([1,0]) for aa,bb in x2]); print("2-qubit: expansion",round(tot,6)," direct",round(np.real(v.conj()@M2@v),6)," sum c^2",round(s2,6))
p0=np.array([1,0]); pp=np.array([1,1])/np.sqrt(2); print("kernel |0>,|+>: fidelity",abs(p0@pp)**2," (1+n.n')/2 =",(1+0)/2)
A=np.array([[1,2],[3,4]]);B=np.array([[5,6],[7,8]]); print("Tr(A^T B) =",np.trace(A.T@B)," elementwise sum =",(A*B).sum())
print("0.848^15 =",0.848**15)
print("Haar fidelity density N=2 at F=0: (2^N-1)(1-F)^(2^N-2) =",3*1**2, " mean F = 1/2^N =",1/4)
