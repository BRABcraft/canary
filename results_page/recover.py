# add back video-checked near misses that the smooth-path filter rejected; same one-behind/one-in-front rule as the main list. argv: scratch k n
from nm import trj; from cl import *
BAD={(137,638),(43,3192),(68,2270),(115,2929),(163,2860),(163,3383),(164,82),(64,2781)}  # not a crossing of two vehicles (7) or not confirmable (64)
k,n=int(sys.argv[2]),int(sys.argv[3]); AX=np.radians(63.); d=pd.read_csv(S+"/fun/dropped.csv"); d["ok"]=[(int(h),int(round(t))) not in BAD for h,t in zip(d.h,d.t)]; d=d[d.ok]; out=[]
for h in sorted(d.h.unique())[k::n]:
    T,*_=trj(h); D={i:g for i,g in T.groupby("track_id")}
    for e in d[d.h==h].itertuples():
        f_=[]
        for i,tc in((e.a,e.t-e.pet),(e.b,e.t)):
            g=D[i]; w=g[(g.t-tc).abs()<.5]; a=np.arctan2(w.vy.mean(),w.vx.mean()); f_.append(abs(((np.degrees(a-AX)+90)%180)-90))
        tu="first" if f_[0]>f_[1] else "second"; out.append(dict(hour=h,t=e.t,pet_s=e.pet,first_id=e.a,second_id=e.b,turner=tu))
pd.DataFrame(out).to_csv(S+f"/fun/rec{k}.csv",index=False)
