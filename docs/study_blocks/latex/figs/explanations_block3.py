"""Numbers used in the 'Reading the notation' / 'New concept' boxes added to Block 3 (Nov 30)."""
import numpy as np
from scipy.linalg import expm
np.set_printoptions(precision=4, suppress=True)
I=np.eye(2); X=np.array([[0,1],[1,0]],complex); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1.,-1]).astype(complex)
k=np.kron; nrm=lambda A: np.linalg.norm(A,2)
H2=k(X,X)+k(Y,Y)+k(Z,Z)
print("eq1: H=Z, |+> evolved t=0.3:", expm(-1j*Z*0.3)@np.array([1,1])/np.sqrt(2))
p0=np.array([0,1,0,0],complex)
for t in (0,np.pi/8,np.pi/4):
    p=expm(-1j*H2*t)@p0; print(f"eq2: t={t:.4f} P(01)={abs(p[1])**2:.4f} cos^2 2t={np.cos(2*t)**2:.4f} energy={np.real(p.conj()@H2@p):.4f}")
s=np.array([1,1j])/np.sqrt(2); C=Z@X-X@Z
print("eq3: [Z,X]=\n",C,"\n<[Z,X]> on |+i> =",s.conj()@C@s,"; i*<>=",1j*(s.conj()@C@s))
print("eq3 direct: <X>(t)=-sin2t slope at 0 =", (np.real((expm(-1j*Z*1e-6)@s).conj()@X@(expm(-1j*Z*1e-6)@s))-0)/1e-6)
def R(P,a): return expm(-1j*a*P/2)
for th in (0.2,1.0,np.pi):
    print(f"eq5: theta={th:.4f} ||R_X-I||={nrm(R(X,th)-I):.5f}  2|sin(th/4)|={2*abs(np.sin(th/4)):.5f}  th/2={th/2:.5f}")
proj11=np.diag([0,0,0,1.]); print("eq6: (I-Z1)(I-Z2)/4 =",np.diag(((k(I,I)-k(Z,I))@(k(I,I)-k(I,Z))/4).real))
print("eq6: expm(i pi |11><11|) diag =", np.diag(expm(1j*np.pi*proj11)).real)
CNOT=np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]],complex)
print("CNOT (I x Z) CNOT == Z x Z:", np.allclose(CNOT@k(I,Z)@CNOT, k(Z,Z)))
CZ=np.diag([1,1,1,-1.]).astype(complex)
print("CZ (X x I) CZ == X x Z:", np.allclose(CZ@k(X,I)@CZ, k(X,Z)), " CZ (Z x I) CZ == Z x I:", np.allclose(CZ@k(Z,I)@CZ,k(Z,I)))
sig=0.158; print("pitfall: E|theta|/2 =", sig*np.sqrt(2/np.pi)/2, " x300 =", 300*sig*np.sqrt(2/np.pi)/2)
a=0.3; U=R(Y,a); print("eq7: R_Y^dag Z R_Y =", np.round(U.conj().T@Z@U,4).tolist(), " cos a Z - sin a X =",np.round(np.cos(a)*Z-np.sin(a)*X,4).tolist())
z0=np.array([1,0]); print("eq7: Schrodinger <0|U^dag Z U|0> =", np.real((U@z0).conj()@Z@(U@z0)), " cos a =", np.cos(a))
for d in (0.1,0.05):
    e=nrm(expm(-1j*X*d)@expm(-1j*Z*d)-expm(-1j*(X+Z)*d)); print(f"eq8: delta={d}: ||e^-iXd e^-iZd - e^-i(X+Z)d|| = {e:.5f}; d^2/2*||[X,Z]|| = {d*d/2*nrm(X@Z-Z@X):.5f}")
print("[X,Z] =", (X@Z-Z@X).tolist(), " = -2iY:", np.allclose(X@Z-Z@X,-2j*Y))
for tau in (0,0.25,0.5,1.0):
    v=expm(-tau*H2)@p0; v/=np.linalg.norm(v); g=np.array([0,1,-1,0])/np.sqrt(2)
    print(f"eq11: tau={tau}: P(ground)={abs(g@v)**2:.4f} energy={np.real(v.conj()@H2@v):.4f}  1/(1+e^-8tau)={1/(1+np.exp(-8*tau)):.4f}")
# adiabatic numbers, 6 qubits
def op(P,i,n): 
    M=np.array([[1.]]); 
    for j in range(n): M=k(M,P if j==i else I)
    return M
n=6; H1=sum(op(P,i,n)@op(P,i+1,n) for i in range(n-1) for P in (X,Y,Z)); H0=sum(((-1)**i)*op(Z,i,n) for i in range(n))   # 0-indexed: Z_1 - Z_2 + Z_3 - ... in 1-indexed text
print("adiabatic: ||H1-H0|| =", nrm(H1-H0), " ratio /1.80^2 =", nrm(H1-H0)/1.8**2)
print("H0 ground energy", np.linalg.eigvalsh(H0)[0], " Neel |101010> energy under H0:", np.real(H0[int('101010',2),int('101010',2)]))
