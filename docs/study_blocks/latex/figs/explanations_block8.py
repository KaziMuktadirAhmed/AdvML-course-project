"""Numbers used in the explanation boxes added to Block 8 (Nov 30)."""
import numpy as np
rng=np.random.default_rng(3)
I=np.eye(2); X=np.array([[0,1],[1,0]],complex); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1.,-1]).astype(complex)
th,eta=1.0,0.1; g=-np.sin(th); new=th-eta*g
print(f"taylor: f'(1)={g:.4f} new theta={new:.4f} predicted drop={eta*g*g:.4f} actual={np.cos(th)-np.cos(new):.4f}")
# Adam first steps
b1,b2,eps=0.9,0.999,1e-8
for gv in (5.0,0.003):
    m=(1-b1)*gv; v=(1-b2)*gv*gv; mh=m/(1-b1); vh=v/(1-b2); print(f"adam t=1 g={gv}: m1={m:.4g} mhat={mh:.4g} step={0.01*mh/(np.sqrt(vh)+eps):.5f}")
mu,sig=0.01,0.1; print("noisy adam factor mu/sqrt(mu^2+sig^2) =", mu/np.sqrt(mu*mu+sig*sig))
# simulate Adam on pure noise + small signal
m=v=0; steps=[]
for t in range(1,200001):
    gg=mu+sig*rng.normal(); m=b1*m+(1-b1)*gg; v=b2*v+(1-b2)*gg*gg
    steps.append((m/(1-b1**t))/(np.sqrt(v/(1-b2**t))+eps))
print("simulated mean Adam step / eta over steps 500-200000:", np.mean(steps[500:]))
for gv in (0.1,0.01): print(f"shots: g={gv}: S >= 18/g^2 = {18/gv**2:,.0f}")
def bloch(r): return np.real([np.trace(P@r) for P in (X,Y,Z)])
v=np.array([np.cos(0.6),np.exp(0.4j)*np.sin(0.6)]); r=np.outer(v,v.conj()); n=bloch(r); p=0.3
dep=(1-p)*r+p*I/2; dph=(1-p)*r+p*Z@r@Z; gam=0.3; K0=np.array([[1,0],[0,np.sqrt(1-gam)]]); K1=np.array([[0,np.sqrt(gam)],[0,0]]); ad=K0@r@K0.T+K1@r@K1.T
print("n =",np.round(n,4)); print("depolarising:",np.round(bloch(dep),4)," expected",np.round((1-p)*n,4))
print("dephasing:",np.round(bloch(dph),4)," expected",np.round([(1-2*p)*n[0],(1-2*p)*n[1],n[2]],4))
print("amp damping:",np.round(bloch(ad),4)," expected",np.round([np.sqrt(1-gam)*n[0],np.sqrt(1-gam)*n[1],gam+(1-gam)*n[2]],4))
print("Kraus completeness:",np.allclose(K0.T@K0+K1.T@K1,I))
one=np.diag([0,1.]); print("amp damping on |1>: z =",bloch(K0@one@K0.T+K1@one@K1.T)[2]," (= -1+2gamma =",-1+2*gam,")")
eps_r=0.02; p0=0.8; meas=(1-eps_r)*p0+eps_r*(1-p0); print("readout: true <Z>",2*p0-1," measured",2*meas-1," (1-2eps)<Z> =",(1-2*eps_r)*(2*p0-1))
for w in (1,2,3,5): print(f"(1-0.03)^{w} =",round(0.97**w,4))
print("0.99^154 =",0.99**154)
