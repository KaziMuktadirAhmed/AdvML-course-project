"""Numbers used in the explanation boxes added to Block 6 (Nov 30)."""
import numpy as np
from math import comb, log
I=np.eye(2); X=np.array([[0,1],[1,0]],complex); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1.,-1]).astype(complex); k=np.kron
SW=np.array([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]])
print("XX+YY+ZZ == 2SWAP - I:", np.allclose(k(X,X)+k(Y,Y)+k(Z,Z), 2*SW-np.eye(4)))
print("4 S.S == XX+YY+ZZ:", np.allclose(4*sum(k(P/2,P/2) for P in (X,Y,Z)), k(X,X)+k(Y,Y)+k(Z,Z)))
def bloch(v): r=np.outer(v,v.conj()); return np.real([np.trace(P@r) for P in (X,Y,Z)])
for a,b,name in [((1,0),(0,1),"|0>|1>"),((1,1),(1,-1),"|+>|->"),((1,0),(1,1),"|0>|+>")]:
    a=np.array(a,complex)/np.linalg.norm(a); b=np.array(b,complex)/np.linalg.norm(b)
    n1,n2=bloch(a),bloch(b); E=np.real(np.kron(a,b).conj()@(k(X,X)+k(Y,Y)+k(Z,Z))@np.kron(a,b))
    print(f"{name}: n1={n1} n2={n2} n1.n2={n1@n2:.3f} energy={E:.3f}")
def ent(psi,na):
    s=np.linalg.svd(psi.reshape(2**na,-1),compute_uv=False); p=s**2; p=p[p>1e-12]; return s,-(p*np.log2(p)).sum()
sing=np.array([0,1,-1,0])/np.sqrt(2); print("singlet matrix", sing.reshape(2,2), "SVD+entropy", ent(sing,1))
print("|01> entropy", ent(np.array([0,1,0,0.]),1))
plus=np.array([1,1])/np.sqrt(2); print("|+>|+> entropy", ent(np.kron(plus,plus),1))
print("C(15,7)=",comb(15,7)," C(10,5)=",comb(10,5), " 2^15=",2**15)
print("1/4 - ln2 =",0.25-log(2)," 1-4ln2 =",1-4*log(2)," -25.67/14 =",-25.6677/14)
print("sum Z on |0110> =", 4-2*2)
