from nm import trj; from cl import *
def near2(T,s,h):
    s.conflicts.pet_s=3.0; s.conflicts.min_angle_deg=80; p=pet_conflicts(T,s.conflicts); D={k:g for k,g in T.groupby("track_id")}; out=[]
    for e in p.itertuples():
        if e.overlap or max(e.first_speed,e.second_speed)<3 or min(e.first_speed,e.second_speed)<1.5: continue
        ok=True; r=[]
        for i,tc in((e.first_id,e.t-e.pet_s),(e.second_id,e.t)):
            g=D[i]; w=g[(g.t>=tc-1.6)&(g.t<=tc+1.6)]; st=np.c_[np.diff(w.x_raw),np.diff(w.y_raw)]
            if len(w)<5: ok=False;break
            kink=np.hypot(*(np.diff(st,axis=0)).T).max(); dev=np.hypot(w.x-w.x_raw,w.y-w.y_raw).max(); L=np.hypot(np.diff(g.x),np.diff(g.y)).sum()
            if kink>2.6 or dev>1.3 or L<8 or w.speed.max()>30: ok=False;break
            hd=np.unwrap(np.arctan2(g.vy,g.vx)[g.speed>1.5]); r.append(float(np.degrees(hd[-1]-hd[0])) if len(hd)>3 else 0.)
        if not ok: continue
        d=e._asdict(); d.pop("Index"); d.update(hour=h,turn1=r[0],turn2=r[1]); out.append(d)
    return pd.DataFrame(out)
def cell(v,t,e,tt,s,crop=True):
    v.set(1,max(0,int(round(tt*15)))); _,im=v.read()
    for k,c in((e.first_id,(60,200,255)),(e.second_id,(255,120,60))):
        g=t[t.track_id==int(k)//100]; g=g[(g.t>e.t-5)&(g.t<e.t+4)]; cv2.polylines(im,[np.int32(np.c_[(g.x1+g.x2)/2,g.y2])],False,c,1,16)
        for r in g.iloc[(g.t-tt).abs().argsort()[:1]].itertuples():
            if abs(r.t-tt)<.3: cv2.rectangle(im,(int(r.x1),int(r.y1)),(int(r.x2),int(r.y2)),c,1)
    return im
if __name__=="__main__":
    for h in map(int,sys.argv[2:]):
        t0=time.time(); T,s,m,t,nd=trj(h); N=near2(T,s,h); N.to_csv(S+f"/n2_{h}.csv",index=False); print(h,len(N),"<1.5",int((N.pet_s<1.5).sum()) if len(N) else 0,round(time.time()-t0),"s",flush=True)
        if not len(N): continue
        v=cv2.VideoCapture(f"miovision sample/MIOP000769_2026_12_04-1220.{h:05d}.mp4"); rows=[]
        for i,e in enumerate(N.sort_values("pet_s").head(16).itertuples()):
            c=[cv2.resize(cell(v,t,e,x,s)[150:530,60:800],(444,228),interpolation=3) for x in(e.t-e.pet_s-.3,e.t+.2)]; c=np.hstack(c); cv2.putText(c,f"{h}#{i} t{e.t:.0f} PET{e.pet_s:.1f} {e.angle_deg:.0f}d {e.first_speed:.0f}/{e.second_speed:.0f} turn{e.turn1:.0f}/{e.turn2:.0f}",(4,18),0,.5,(0,255,255),1,16); rows.append(c)
        while len(rows)%2: rows.append(rows[0]*0)
        cv2.imwrite(f"{S}/n2_{h}.jpg",np.vstack([np.hstack(rows[i:i+2]) for i in range(0,len(rows),2)]))
