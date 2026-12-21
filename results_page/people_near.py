# vehicle passes a spot a walker or cyclist used (or will use) within 3 s. argv: scratch k n
from nm import *; from cl import *
k,n=int(sys.argv[2]),int(sys.argv[3]); DL={"car":4.6,"truck":6.,"bus":11.,"pickup":5.6,"van":5.4}
for h in range(169)[k::n]:
    p=pd.read_csv(RUN%h+"/people.csv"); p=p[p.cls.isin(["pedestrian","cyclist"])]; out=[]; st=[]
    if len(p):
        m=json.load(open(RUN%h+"/meta.json")); s=Site(); s.HH=Hh(h); s.min_px_per_m=3.; raw=pd.read_csv(RUN%h+"/tracks.csv"); rep=set(pd.read_csv(RUN%h+"/people.csv").replaces.dropna().astype(str).str.split(r"[ ;,|]").explode().replace("",np.nan).dropna().astype(float).astype(int)); raw=raw[~raw.track_id.isin(rep)]
        near=np.zeros(len(raw),bool)
        for _,g in p.groupby("track_id"): near|=((raw.t>=g.t.min()-5)&(raw.t<=g.t.max()+5)).to_numpy()
        v,_=dedupe(raw[raw.track_id.isin(raw.track_id[near].unique())&near]); V=build_trajectories(v,s,m["fps"]) if len(v) else pd.DataFrame(); P=build_trajectories(p[[c for c in v.columns if c in p.columns]] if len(v) else p,s,m["fps"])
        if len(P): st=[dict(h=h,id=int(i),cls=g.cls.iat[0],n=len(g),dur=g.t.iat[-1]-g.t.iat[0],dist=float(np.hypot(g.x.iat[-1]-g.x.iat[0],g.y.iat[-1]-g.y.iat[0]))) for i,g in P.groupby("track_id")]
        if len(P) and len(V):
            VG=[(i,g) for i,g in V.groupby("track_id")]
            for i,a in P.groupby("track_id"):
                A=a[["x","y"]].to_numpy(); ta=a.t.to_numpy()
                for j,b in VG:
                    if b.t.iat[0]>ta[-1]+4 or b.t.iat[-1]<ta[0]-4: continue
                    d=np.hypot(A[:,None,0]-b.x.to_numpy()[None],A[:,None,1]-b.y.to_numpy()[None]); dt=b.t.to_numpy()[None]-ta[:,None]; sv=b.speed.to_numpy(); ok=(d<1.8)&(np.abs(dt)<4.5)&(sv[None]>=2.2)&(a.speed.to_numpy()[:,None]>=.4)
                    if not ok.any(): continue
                    q=np.where(ok,np.abs(dt)+d*.15,9e9); u,w=np.unravel_index(q.argmin(),q.shape); ang=abs(np.degrees(np.angle(np.exp(1j*(np.arctan2(a.vy.iat[u],a.vx.iat[u])-np.arctan2(b.vy.iat[w],b.vx.iat[w]))))))
                    if min(ang,180-ang)<25 and a.cls.iat[0]=="cyclist": continue
                    gap=max(0,abs(dt[u,w])-DL.get(b.cls.iat[0],4.6)/2/sv[w]); same=np.abs(dt)<.15; sep=float(d[same].min()) if same.any() else np.nan
                    if gap<=3: out.append(dict(h=h,p=int(i),v=int(j),pc=a.cls.iat[0],vc=b.cls.iat[0],tp=ta[u],tv=b.t.iat[w],gap=round(gap,2),d=round(float(d[u,w]),2),ang=round(float(ang)),vs=round(float(sv[w]),1),ps=round(float(a.speed.iat[u]),1),sep=round(sep,1),x=float(A[u,0]),y=float(A[u,1])))
    pd.DataFrame(out).to_csv(S+f"/ped/{h}.csv",index=False); pd.DataFrame(st).to_csv(S+f"/ped/{h}_s.csv",index=False)
