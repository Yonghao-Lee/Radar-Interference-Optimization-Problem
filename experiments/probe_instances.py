import os, sys, time, glob, json
for k in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[k]="1"
import numpy as np
PK=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","radar_package")
sys.path.insert(0,PK)
import problem
ph=lambda y: y/np.maximum(np.abs(y),1e-300)
def mm(p,T,lam):
    t0=time.perf_counter(); x=p.x0.copy(); it=0
    while time.perf_counter()-t0<T:
        x=ph(lam*x-p.A@x); it+=1
    return x,it
def cd(p,T):
    t0=time.perf_counter(); x=p.x0.copy(); A=p.A; Ac=np.ascontiguousarray(A.conj()); d=np.real(np.diag(A)).copy()
    g=A@x; sw=0; N=p.N
    while time.perf_counter()-t0<T:
        for n in range(N):
            r=g[n]-d[n]*x[n]
            a=abs(r)
            if a<1e-14: continue
            xn=-r/a; dl=xn-x[n]
            if dl!=0:
                g+=Ac[n]*dl   # column n of A = conj(row n)
                x[n]=xn
        sw+=1
        if sw%50==0: g=A@x
    return x,sw
def gd(p,T):
    t0=time.perf_counter(); x=p.x0.copy(); A=p.A; N=p.N; th=np.angle(x)
    f=np.real(np.vdot(x,A@x))/N; s=1.0; it=0
    while time.perf_counter()-t0<T:
        g=2*np.imag(np.conj(x)*(A@x))/N
        gg=g@g
        while True:
            xn=np.exp(1j*(th-s*g)); fn=np.real(np.vdot(xn,A@xn))/N
            if fn<=f-1e-4*s*gg or s<1e-16: break
            s*=0.5
            if time.perf_counter()-t0>T: break
        if fn<f: th=th-s*g; x=xn; f=fn
        s*=2; it+=1
    return x,it
out={}
for f in sorted(glob.glob(PK+"/public/*.npz")):
    name=os.path.basename(f); t=time.perf_counter(); p=problem.load(f); tl=time.perf_counter()-t
    t=time.perf_counter(); w=np.linalg.eigvalsh(p.A); te=time.perf_counter()-t
    x=p.x0; t=time.perf_counter()
    for _ in range(10): y=p.A@x
    tm=(time.perf_counter()-t)/10
    d=np.real(np.diag(p.A))
    r={"N":p.N,"K":p.K,"J":p.J,"load_s":tl,"eigvalsh_s":te,"matvec_ms":tm*1e3,"f_x0":p.objective(p.x0),
       "lmin":w[0],"lmax":w[-1],"n_neg":int((w<-1e-9).sum()),"trace_over_N":d.sum()/p.N,
       "eig_q":[float(np.quantile(w,q)) for q in (0.01,0.1,0.25,0.5,0.75,0.9,0.99)],
       "n_small(<1e-3 lmax)":int((np.abs(w)<1e-3*w[-1]).sum()),
       "diag_min":d.min(),"diag_max":d.max(),
       "width_q":[float(np.quantile(p.width,q)) for q in (0,0.1,0.5,0.9,1)],
       "amp_q":[float(np.quantile(p.amp,q)) for q in (0,0.5,1)],
       "chirp_absmax":float(np.abs(p.chirp).max()),"meta":p.meta}
    rng=np.random.default_rng(0)
    r["f_rand"]=float(np.mean([p.objective(np.exp(2j*np.pi*rng.random(p.N))) for _ in range(5)]))
    xm,it=mm(p,5,w[-1]); r["mm_lmax"]=(p.objective(xm),it)
    xm,it=mm(p,5,d.max()); r["mm_dmax(not guaranteed)"]=(p.objective(xm),it)
    xg,it=gd(p,5); r["gd"]=(p.objective(xg),it)
    xc,it=cd(p,5); r["cd"]=(p.objective(xc),it)
    out[name]=r
    print(name,json.dumps(r,default=float),flush=True)
json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"probe_instances.json"),"w"),default=float,indent=1)
