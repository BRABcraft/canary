from n2 import *
from canary.measures import sustained_speed
k,n=int(sys.argv[2]),int(sys.argv[3]); AX=np.radians(63.)
for h in range(168,-1,-1):
    if h%n!=k or os.path.exists(S+f"/all/{h}_sp.csv"): continue
    T,s,m,t,nd=trj(h); raw=pd.read_csv(RUN%h+"/tracks.csv",usecols=["track_id","cls"]); gates(dedupe(pd.read_csv(RUN%h+"/tracks.csv"))[0],h).assign(hour=h).to_csv(S+f"/all/{h}_g.csv",index=False)
    N=near2(T,s,h)
    if len(N):
        N=N[(N.angle_deg>=125)&(N.angle_deg<=168)&(N[["first_speed","second_speed"]].min(axis=1)>=4)&(N.turn1.abs()<75)&(N.turn2.abs()<75)].copy(); D={i:g for i,g in T.groupby("track_id")}; L=[]
        for e in N.itertuples():
            f_=[]
            for i,tc in((e.first_id,e.t-e.pet_s),(e.second_id,e.t)):
                g=D[i]; w=g[(g.t-tc).abs()<.5]; a=np.arctan2(w.vy.mean(),w.vx.mean()); f_.append(abs(((np.degrees(a-AX)+90)%180)-90))
            L.append("first" if f_[0]>f_[1] else "second")
        N["turner"]=L
    N.to_csv(S+f"/all/{h}_n.csv",index=False); R=[]
    for i,g in T.groupby("track_id"):
        w=g[(g.y>22)&(g.y<48)]
        if len(w)<5: continue
        a=np.arctan2(w.vy,w.vx); d=np.degrees(np.abs(np.angle(np.exp(1j*(a-AX))))); dr="AC" if d.max()<22 else "CA" if d.min()>158 else None
        if dr and np.hypot(w.ax,w.ay).max()<6: R.append((h,i,g.cls.iat[0],dr,w.t.iat[0],w.speed.median()*2.236936))
    pd.DataFrame(R,columns=["hour","id","cls","dir","t","mph"]).to_csv(S+f"/all/{h}_sp.csv",index=False)
    json.dump(dict(h=h,rows=len(t),dup=nd,dur=m["duration_s"],cls=t.drop_duplicates("track_id").cls.value_counts().to_dict()),open(S+f"/all/{h}_m.json","w")); print(h,len(N),len(R),flush=True)
