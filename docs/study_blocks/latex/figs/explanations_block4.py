"""Numbers used in the explanation boxes added to Block 4 (Nov 30)."""
import numpy as np, itertools
from scipy.linalg import expm
rng=np.random.default_rng(1)
I=np.eye(2); X=np.array([[0,1],[1,0]],complex); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1.,-1]).astype(complex)
print("eq1: 2^-15 =",2**-15," typical size sqrt =",2**-7.5)
print("eq2: Pr(|g|>=0.05) <=", 2**-15/0.05**2)
for N in (15,20,30): print(f"shots: N={N}: gradient ~{2**(-N/2):.2e}; need 1/sqrt(2T) < that -> T > {2**N/2:,.0f}")
# Haar moments, one qubit and general
def haar(d,n): v=rng.normal(size=(n,d))+1j*rng.normal(size=(n,d)); return v/np.linalg.norm(v,axis=1,keepdims=True)
s=haar(2,400000); p=abs(s[:,0])**2
print(f"d=2: E[p]={p.mean():.4f} (1/2)  E[p^2]={np.mean(p**2):.4f} (1/3)  E[p0 p1]={np.mean(p*(1-p)):.4f} (1/6)  Var<Z>={np.var(2*p-1):.4f} (1/3)")
print("p uniform on [0,1]? deciles:", np.round(np.quantile(p,[.1,.5,.9]),3))
d=2**15; print("N=15: 1/(d+1) =",1/(d+1)," std =",np.sqrt(1/(d+1)))
for d in (2,4): print(f"d={d}: Var(p)=(d-1)/(d^2(d+1))={(d-1)/(d*d*(d+1)):.5f}  Cov={-1/(d*d*(d+1)):.5f}")
# gradient as commutator, one qubit
th=0.7; rho_t=(lambda v: np.outer(v,v.conj()))(expm(-1j*th*Y/2)@np.array([1,0]))
V=Y/2; g=1j*np.trace((V@Z-Z@V)@rho_t); print("eq6: i Tr[[V,O] rho~] =",np.round(g,6)," -sin(th) =",-np.sin(th))
print("[Y/2,Z] = iX:", np.allclose(V@Z-Z@V, 1j*X))
# global/local
print("E[sin^2]=",np.mean(np.sin(rng.uniform(0,2*np.pi,10**6))**2)," E[cos^4(t/2)]=",np.mean(np.cos(rng.uniform(0,2*np.pi,10**6)/2)**4))
for N in (2,5,10,20): print(f"N={N}: VarG={(1/8)*(3/8)**(N-1):.3e} VarL={1/(8*N*N):.3e}")
# Lie algebra dims
def dla(gens):
    basis=[]
    def add(M):
        v=M.flatten(); 
        B=np.array(basis+[v]); 
        if np.linalg.matrix_rank(B,tol=1e-9)>len(basis): basis.append(v); return True
        return False
    for G in gens: add(G)
    changed=True
    while changed:
        changed=False; cur=[b.reshape(gens[0].shape) for b in basis]
        for A,B in itertools.combinations(cur,2):
            C=A@B-B@A
            if np.linalg.norm(C)>1e-9 and add(C): changed=True
    return len(basis)
k=np.kron
print("DLA one qubit {X,Y}:",dla([X,Y]))
print("DLA two qubits {Z1,Z2}:",dla([k(Z,I),k(I,Z)]))
print("DLA two qubits {X1,X2,Y1,Y2}:",dla([k(X,I),k(I,X),k(Y,I),k(I,Y)]))
print("DLA two qubits {X1,X2,Y1,Y2,Z1Z2}:",dla([k(X,I),k(I,X),k(Y,I),k(I,Y),k(Z,Z)]), " full su(4) =",4**2-1)
print("4^15-1 =",4**15-1)
print("gain 0.5^20 =",0.5**20, " 0.9^20 =",0.9**20)
