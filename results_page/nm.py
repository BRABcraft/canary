from cl import *
def trj(h,mp=4.):
    s=Site(); s.HH=Hh(h); s.min_px_per_m=mp; s.conflicts.pet_s=3.0; s.conflicts.min_angle_deg=35; m=json.load(open(RUN%h+"/meta.json")); raw=pd.read_csv(RUN%h+"/tracks.csv"); t,nd=dedupe(raw); e=t[(t.x1>4)&(t.y2<535)]; pe=r2h([(x,y) for x,y in((740,200),(737,262),(690,430),(668,530))],h); e=e[e.x2<np.interp(e.y2,pe[:,1],pe[:,0])+6]; return build_trajectories(e,s,m["fps"]),s,m,t,nd
RZ={}
def near(T,cfg):
    """CANARY PET conflicts, kept only if both paths are trustworthy at the event"""
    p=pet_conflicts(T,cfg); n0=len(p); D={k:g for k,g in T.groupby("track_id")}; keep=[]
    for e in p.itertuples():
        a,b=D[e.first_id],D[e.second_id]; t2=e.t; ok=max(e.first_speed,e.second_speed)>=3 and min(e.first_speed,e.second_speed)>=1.5
        t1=t2-e.pet_s
        for g in(a,b):
            if not ok: RZ['slow']=RZ.get('slow',0)+(g is a); break
            w=g[(g.t>=t2-3)&(g.t<=t2+2)]; pa=np.hypot(np.diff(g.x),np.diff(g.y)).sum()
            ok=len(w)>=8 and pa>=9 and g.t.iat[-1]-g.t.iat[0]>=2 and np.hypot(w.ax,w.ay).max()<9 and np.sqrt(((w.x-w.x_raw)**2+(w.y-w.y_raw)**2).mean())<.7 and w.speed.max()<27
        if ok:  # both seen at the same time, clearly apart, before the crossing (rules out one car with two IDs)
            m=a.merge(b,on="k",suffixes=("","2")); q=m[m.t<=t1+.3]; ok=len(q)>=5 and np.hypot(q.x-q.x2,q.y-q.y2).iloc[:-3].min()>3 if len(q)>=5 else False
        if ok: keep.append(e)
    return pd.DataFrame(keep),n0
if __name__=="__main__":
    for h in map(int,sys.argv[2:]):
        t0=time.time(); T,s,m,t,nd=trj(h); N,n0=near(T,s.conflicts); N.to_csv(S+f"/nm{h}.csv",index=False); print(h,"raw",n0,"kept",len(N),"<1.5:",int((N.pet_s<1.5).sum()) if len(N) else 0,round(time.time()-t0),"s",RZ,flush=True)
        v=cv2.VideoCapture(f"miovision sample/MIOP000769_2026_12_04-1220.{h:05d}.mp4"); rows=[]
        for e in (N.sort_values("pet_s").head(15).itertuples() if len(N) else []):
            cells=[]
            for tt in(e.t-e.pet_s-.8,e.t-e.pet_s/2,e.t+.4):
                v.set(1,int(tt*15)); _,im=v.read()
                for i,c in((e.first_id,(60,200,255)),(e.second_id,(255,120,60))):
                    g=t[t.track_id==i//100]; g=g[(g.t>tt-2.5)&(g.t<tt+2.5)]; cv2.polylines(im,[np.int32(np.c_[(g.x1+g.x2)/2,g.y2])],False,c,1,16); r=g.iloc[(g.t-tt).abs().argsort()[:1]]
                    for q in r.itertuples(): cv2.rectangle(im,(int(q.x1),int(q.y1)),(int(q.x2),int(q.y2)),c,1)
                cells.append(im[150:540,:800])
            im=np.hstack(cells); cv2.putText(im,f"h{h} t{e.t:.1f} PET {e.pet_s:.2f} ang {e.angle_deg:.0f} v {e.first_speed:.0f}/{e.second_speed:.0f}",(5,20),0,.7,(0,255,255),2); rows.append(cv2.resize(im,None,fx=.75,fy=.75,interpolation=3))
        for i in range(0,len(rows),5): cv2.imwrite(f"{S}/nm{h}_{i//5}.jpg",np.vstack(rows[i:i+5]))
