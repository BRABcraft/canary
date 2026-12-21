import sys,os,json,time,numpy as np,pandas as pd,cv2; S=sys.argv[1]; sys.path[:0]=[S,"canary"]
from cam import *; from canary.site import SiteConfig; from canary.trajectories import build_trajectories
from canary.measures import movements; from canary.conflicts import pet_conflicts,ttc_conflicts,hard_braking
P=np.load(S+"/P.npy"); V=np.load(S+"/rv.npy"); f,k1,k2,pi,ro,hc=P; R0=Rcam(pi,ro)
class Hh:
    rmse_m=float("nan")
    def __init__(s,h): s.M=cv2.Rodrigues(V[h])[0]            # ray(ref)=M ray(hour)
    def to_world(s,p):
        u=undist(np.asarray(p,float).reshape(-1,2),f,k1,k2); d=np.c_[u,np.ones(len(u))]@s.M.T@R0; t=hc/np.clip(-d[:,2],1e-3,None); return d[:,:2]*t[:,None]
    def to_image(s,X):
        X=np.asarray(X,float).reshape(-1,2); c=(np.c_[X,np.zeros(len(X))]-[0,0,hc])@R0.T@s.M; u=c[:,:2]/np.clip(c[:,2:],.3,None); r=(u**2).sum(1,keepdims=True); return u*(1+k1*r+k2*r*r)*f+C
    def px_per_m(s,w):
        a=s.to_image(w); return np.minimum(np.hypot(*(s.to_image(w+[1.,0])-a).T),np.hypot(*(s.to_image(w+[0,1.])-a).T))
class Site(SiteConfig):
    def homography(s): return s.HH
Z={"A":[(0,540),(0,300),(80,300),(120,340),(165,440),(205,540)],"B":[(90,285),(118,268),(290,200),(330,168),(90,168)],"C":[(590,166),(590,197),(640,205),(745,222),(745,166)],"D":[(690,262),(760,262),(760,540),(590,540),(640,400)]}
def zw():
    o={}
    for n,p in Z.items():
        p=np.array(p,float); q=np.concatenate([np.linspace(p[i],p[(i+1)%len(p)],8,endpoint=False) for i in range(len(p))]); o[n]=ground(q,P)
    return o
ZW=zw(); RUN="canary_results/runs/final/MIOP000769_2026_12_04-1220.%05d"
def traj(h,mp=4.):
    s=Site(); s.HH=Hh(h); s.min_px_per_m=mp; m=json.load(open(RUN%h+"/meta.json")); t=pd.read_csv(RUN%h+"/tracks.csv"); return build_trajectories(t,s,m["fps"]),s,m,t
if __name__=="__main__":
    for h in map(int,sys.argv[2:]):
        t0=time.time(); T,s,m,_=traj(h); t1=time.time(); M=movements(T,ZW); t2=time.time(); pet=pet_conflicts(T,s.conflicts); t3=time.time(); ttc=ttc_conflicts(T,s.conflicts); t4=time.time(); hb=hard_braking(T,s.conflicts)
        O=S+"/an/%03d_"%h; os.makedirs(S+"/an",exist_ok=True)
        for n,d in(("mov",M),("pet",pet),("ttc",ttc),("hb",hb)): d.to_csv(O+n+".csv",index=False)
        print(h,"traj %.0f mov %.0f pet %.0f ttc %.0f"%(t1-t0,t2-t1,t3-t2,t4-t3),len(M),"complete",int(M.exit.notna().sum()),"pet",pet.severity.value_counts().to_dict(),"ttc",len(ttc),"hb",len(hb),flush=True)
