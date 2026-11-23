import os, sys, time
for k in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[k]="1"
import numpy as np, scipy.optimize as so, scipy.sparse.linalg as sl
PK=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","radar_package")
sys.path.insert(0,PK)
import problem
def cd(p,T,x0=None,tol=0):
    t0=time.perf_counter(); x=(p.x0 if x0 is None else x0).copy(); A=p.A; Ac=p.Ac; d=p.d
    g=A@x; sw=0; N=p.N
    while time.perf_counter()-t0<T:
        ch=0.0
        for n in range(N):
            r=g[n]-d[n]*x[n]; a=abs(r)
            if a<1e-14: continue
            xn=-r/a; dl=xn-x[n]
            g+=Ac[n]*dl; x[n]=xn; ch=max(ch,abs(dl))
        sw+=1
        if sw%50==0: g=A@x
        if ch<tol: break
    return x,sw
def lbfgs(p,T,x0=None):
    A=p.A;N=p.N;t0=time.perf_counter()
    class Stop(Exception): pass
    best=[None,np.inf]
    def fg(th):
        x=np.exp(1j*th); Ax=A@x; f=np.real(np.vdot(x,Ax))/N
        if f<best[1]: best[0],best[1]=th.copy(),f
        if time.perf_counter()-t0>T: raise Stop
        return f, 2*np.imag(np.conj(x)*Ax)/N
    try: so.minimize(fg,np.angle(p.x0 if x0 is None else x0),jac=True,method="L-BFGS-B",options=dict(maxiter=10**7,maxfun=10**7,ftol=0,gtol=1e-12,maxcor=20))
    except Stop: pass
    return np.exp(1j*best[0])
def cert(p,x):
    Ax=p.A@x; d=np.real(np.conj(x)*Ax); S=p.A-np.diag(d)
    lm=np.linalg.eigvalsh(S)[0] if p.N<=2048 else sl.eigsh(S,k=1,which="SA",tol=1e-6)[0][0]
    gradn=np.abs(np.imag(np.conj(x)*Ax)).max()
    return lm,gradn
# derivative check
p=problem.load(PK+"/public/A_1.npz"); N=p.N; A=p.A
rng=np.random.default_rng(1); th=rng.uniform(0,2*np.pi,N); v=rng.standard_normal(N)
F=lambda th:(lambda x:np.real(np.vdot(x,A@x))/N)(np.exp(1j*th))
G=lambda th:(lambda x:2*np.imag(np.conj(x)*(A@x))/N)(np.exp(1j*th))
x=np.exp(1j*th); e=1e-6
print("grad check",(F(th+e*v)-F(th-e*v))/(2*e), G(th)@v)
Hv=(2/N)*(np.real(np.conj(x)*(A@(x*v)))-np.real(np.conj(x)*(A@x))*v)
print("hess check",np.abs((G(th+e*v)-G(th-e*v))/(2*e)-Hv).max())
for name in ["A_1","A_2","A_3","B_1","C_1","D_1"]:
    p=problem.load(PK+f"/public/{name}.npz"); p.Ac=np.ascontiguousarray(p.A.conj()); p.d=np.real(np.diag(p.A)).copy(); N=p.N
    if name[0]=="A":
        vals=[]
        for s in range(300):
            x0=np.exp(2j*np.pi*rng.random(N)); x,_=cd(p,0.3,x0,tol=1e-12); vals.append(p.objective(x))
        vals=np.array(vals); x,_=cd(p,1,tol=1e-13)
        print(name,"300 random starts CD: min %.8f max %.8f, frac within 1e-6 of min %.2f, distinct(1e-5) %d; from x0 %.8f"%(vals.min(),vals.max(),np.mean(vals<vals.min()+1e-6),len(np.unique(np.round(vals,5))),p.objective(x)))
        lm,gn=cert(p,x); print("   cert: lmin(A-Diag d)=%.3e  gradmax=%.1e  lmin(A)=%.5f"%(lm,gn,np.linalg.eigvalsh(p.A)[0]))
        continue
    res={}
    for T in (5,20):
        x,sw=cd(p,T); res["cd%d"%T]=p.objective(x); xc=x
        x=lbfgs(p,T); res["lbfgs%d"%T]=p.objective(x)
    # random start CD 5s
    x,_=cd(p,5,np.exp(2j*np.pi*rng.random(N))); res["cd5_rand"]=p.objective(x)
    # spectral init
    w,V=sl.eigsh(p.A,k=1,which="SA",tol=1e-4); xs=V[:,0]/np.abs(V[:,0]); res["spec_init_f"]=p.objective(xs)
    x,_=cd(p,5,xs); res["cd5_spec"]=p.objective(x)
    lm,gn=cert(p,xc); res["cert_lmin_S"]=lm; res["lower_bound"]=res["cd20"]+lm; res["gradmax"]=gn
    print(name,{k:float("%.6g"%v) for k,v in res.items()},flush=True)
