"""Every number and figure in Study Block 10 (training without backprop). Run from the latex folder."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
RED, BLUE, GREY = "#862633", "#1f4e8c", "#63666A"
rng = np.random.default_rng(10)
f = np.cos; df = lambda t: -np.sin(t)
print("== backprop toy: x=2,w1=0.5,w2=3"); x,w1,w2=2,0.5,3; h=w1*x; y=w2*h; print("h",h,"y",y,"dy/dw2",h,"dy/dw1",w2*x)
print("== state size: 2^15 =",2**15," bytes(complex128) at 30 qubits =",16*2**30)
th=0.5; up,dn=f(th+np.pi/2),f(th-np.pi/2)
print(f"== shift rule at 0.5: up {up:.4f} down {dn:.4f} grad {(up-dn)/2:.4f} exact {df(th):.4f}")
print("paper convention f=cos2t, shift pi/4:", f(2*(th/2+np.pi/4))-f(2*(th/2-np.pi/4)), "= d/dt' cos(2t') at t'=0.25:", -2*np.sin(0.5))
# shot noise
T=1000
def se(fv): return np.sqrt((1-fv**2)/T)
hh=0.01; s_fd=se(f(th)); s_ps=se(up)
print(f"== shots T={T}: SE of f near 0.878 = {s_fd:.4f}; FD error = sqrt2*SE/(2h) = {np.sqrt(2)*s_fd/(2*hh):.3f}")
print(f"   SE of f near 0.479 = {s_ps:.4f}; PS error = sqrt2*SE/2 = {np.sqrt(2)*s_ps/2:.4f}  ({np.sqrt(2)*s_ps/2/0.479*100:.1f}% of gradient)")
print(f"   FD truncation error at h=0.01: {(f(th+hh)-f(th-hh))/(2*hh)-df(th):.2e}")
def est(fv,n): p=(1+fv)/2; return 2*rng.binomial(T,p,size=n)/T-1
n=20000
fd=(est(f(th+hh),n)-est(f(th-hh),n))/(2*hh); ps=(est(up,n)-est(dn,n))/2
print(f"   simulated {n} estimates: FD mean {fd.mean():.3f} std {fd.std():.3f}; PS mean {ps.mean():.4f} std {ps.std():.4f}")
print(f"   FD wrong sign fraction {np.mean(fd>0):.3f}; PS wrong sign {np.mean(ps>0):.4f}")
print("== cost: classifier 1+2*300 =",1+2*300," x16 =",16*(1+2*300),"; heisenberg 8q 3*(2*64+1) =",3*(2*64+1))
print("   with 1000 shots/run, classifier batch shots =",16*601*1000)
# Adam
eta,b1,b2,eps=0.01,0.9,0.999,1e-8; t_=0.5; m=v=0
print("== Adam on f=cos from 0.5")
for t in range(1,4):
    g=(f(t_+np.pi/2)-f(t_-np.pi/2))/2; m=b1*m+(1-b1)*g; v=b2*v+(1-b2)*g*g; mh=m/(1-b1**t); vh=v/(1-b2**t); step=eta*mh/(np.sqrt(vh)+eps)
    print(f"t={t} theta={t_:.3f} g={g:.4f} m={m:.4f} v={v:.6f} mh={mh:.4f} vh={vh:.4f} step={step:.4f} new={t_-step:.3f}")
    t_=t_-step
print(f"f: {f(0.5):.4f} -> {f(t_):.4f}")
g=1e-4; print("== small g: GD step",eta*g," Adam t=1 step",eta*g/(abs(g)+eps))
print("== EMA weights b=0.9:", [round(0.1*0.9**k,4) for k in range(4)], " window 1/(1-b) =",1/(1-b1), 1/(1-b2))
print("== noisy tiny gradient: true 1e-4, error 0.02 -> P(wrong sign) =", 0.5*(1-__import__('math').erf(1e-4/0.02/np.sqrt(2))))
# figures
fig,axs=plt.subplots(1,2,figsize=(11,3.5))
tt=np.linspace(-np.pi,np.pi,400); a=axs[0]; a.plot(tt,f(tt),color=GREY,lw=1.5,label=r"$f(\theta)=\cos\theta$")
a.plot([th],[f(th)],"o",color="k"); a.plot([th+np.pi/2,th-np.pi/2],[up,dn],"o",color=RED,ms=7,label=r"the two shifted runs, $\theta\pm\pi/2$")
tl=np.linspace(th-0.9,th+0.9,10); a.plot(tl,f(th)+df(th)*(tl-th),color=BLUE,lw=1.5,label=r"tangent at $\theta=0.5$, slope $-0.479$")
a.annotate("",xy=(2.45,up),xytext=(2.45,dn),arrowprops=dict(arrowstyle="<->",color=RED))
a.text(2.55,0.0,"gap $=-0.959$\n$=2\\times(-0.479)$",fontsize=8.5,color=RED,va="center")
a.hlines([up],th+np.pi/2,2.45,color=RED,ls=":",lw=1); a.hlines([dn],th-np.pi/2,2.45,color=RED,ls=":",lw=1)
a.set_xlim(-3.2,3.9); a.set_xlabel(r"$\theta$"); a.set_title("(a) the two shifted runs differ by exactly\ntwice the slope at $\\theta$",fontsize=10); a.legend(fontsize=8,frameon=False,loc="lower left")
b=axs[1]
b.hist(fd,bins=np.arange(-4.55,3.6,0.1),density=True,color=GREY,alpha=.75,label=f"finite difference, $h=0.01$ (spread $\\pm${fd.std():.2f})")
b.hist(ps,bins=np.arange(-0.6,-0.35,0.004),density=True,color=RED,alpha=.9,label=f"parameter shift (spread $\\pm${ps.std():.2f})")
b.axvline(df(th),color="k",ls=":",lw=1.2); b.axvline(0,color=GREY,lw=0.8)
b.set_yscale("log"); b.set_ylim(1e-3,40); b.set_xlabel("gradient estimate"); b.set_ylabel("density (log scale)")
b.set_title("(b) 20,000 gradient estimates, 1,000 shots per run\n(true value $-0.479$, dotted)",fontsize=10); b.legend(fontsize=8.5,frameon=False,loc="upper left")
fig.tight_layout(); fig.savefig("figs/b10_shift_rule.pdf"); print("figure written")
