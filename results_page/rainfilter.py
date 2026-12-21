# do the strict near-miss filters drop more events on wet roads? argv: scratch k n  -> per-hour counts with filters loosened
from nm import trj; from cl import *
import time
k,n=int(sys.argv[2]),int(sys.argv[3]); lim=float(sys.argv[4]) if len(sys.argv)>4 else 1e9; t0=time.time()
hs=[h for h in range(1,168) if (h+12)%24 in (0,1,2,3,4,5,6,7,8,22,23)]
def count(T,s):
    s.conflicts.pet_s=3.0; s.conflicts.min_angle_deg=80; p=pet_conflicts(T,s.conflicts); D={i:g for i,g in T.groupby("track_id")}; c=dict(strict=0,speed=0,path=0,both=0)
    for e in p.itertuples():
        lo,hi=sorted((e.first_speed,e.second_speed))
        if e.overlap or hi<3 or lo<1.5 or not 125<=e.angle_deg<=168: continue
        good=True; turn=True
        for i,tc in((e.first_id,e.t-e.pet_s),(e.second_id,e.t)):
            g=D[i]; w=g[(g.t>=tc-1.6)&(g.t<=tc+1.6)]
            if len(w)<5: good=turn=False; break
            st=np.c_[np.diff(w.x_raw),np.diff(w.y_raw)]; kink=np.hypot(*(np.diff(st,axis=0)).T).max(); dev=np.hypot(w.x-w.x_raw,w.y-w.y_raw).max(); L=np.hypot(np.diff(g.x),np.diff(g.y)).sum()
            if kink>2.6 or dev>1.3 or L<8 or w.speed.max()>30: good=False
            hd=np.unwrap(np.arctan2(g.vy,g.vx)[g.speed>1.5]); turn&=abs(np.degrees(hd[-1]-hd[0]))<75 if len(hd)>3 else True
        if not turn: continue
        f=lo>=4; c["strict"]+=good and f; c["speed"]+=good; c["path"]+=f; c["both"]+=1
    return c
for h in hs[k::n]:
    o=S+f"/fun/{h}.json"
    if os.path.exists(o): continue
    if time.time()-t0>lim: break
    T,s,m,t,nd=trj(h); c=count(T,s); g=T.groupby("track_id"); c.update(h=h,n=len(g),len=float(g.t.agg(lambda x:x.iloc[-1]-x.iloc[0]).median()),saved=sum(1 for _ in open(S+f"/all/{h}_n.csv"))-1); json.dump(c,open(o,"w"),default=float); print(c,round(time.time()-t0),flush=True)
