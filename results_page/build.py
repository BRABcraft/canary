from n2 import *; import base64,glob
VH=[4,21,36,70,90,113,130,152]; T0=pd.Timestamp("2026-12-04 12:00"); A=S+"/all/"
g=pd.concat([pd.read_csv(f) for f in glob.glob(A+"*_g.csv")]); M={m["h"]:m for m in(json.load(open(f)) for f in glob.glob(A+"*_m.json"))}; sp=pd.concat([pd.read_csv(f) for f in glob.glob(A+"*_sp.csv")]); n=pd.concat([d for d in(pd.read_csv(f) if os.path.getsize(f)>5 else pd.DataFrame() for f in glob.glob(A+"*_n.csv")) if len(d)])
assert len(M)==169
g=g[~g.cls.isin(["pedestrian","cyclist"])]; ex=g[g.dir=="out"]; n["front"]=n.turner=="first"; n["tid"]=np.where(n.front,n.first_id,n.second_id); n=n.sort_values("pet_s").drop_duplicates(["hour","tid","front"]); sp=sp[(sp.mph>0)&(sp.cls!="pedestrian")]
lab=lambda t:t.strftime("%a %b ")+str(t.day)+", "+str(t.hour%12 or 12)+(" am" if t.hour<12 else " pm")
H=[]
for h in range(169):
    t=T0+pd.Timedelta(hours=h); s=sp[sp.hour==h].mph; H.append(dict(h=t.hour,lab=lab(t),day=t.strftime("%a ")+str(t.day),n=int((ex.hour==h).sum()),full=M[h]["dur"]>3500,nm=int((n.hour==h).sum()),sp=round(s.median()) if len(s)>20 else None,we=t.day_of_week>4))
tot=sum(x["n"] for x in H); hrs=sum(m["dur"] for m in M.values())/3600; fh=[x for x in H if x["full"]]
av=lambda f,k:[float(np.mean([x[k] for x in fh if x["h"]==q and f(x)])) for q in range(24)]
E=np.arange(0,2.75,.25); hist=lambda d:np.histogram(d.pet_s,np.r_[E,2.75001])[0].tolist()
sp["h"]=(sp.hour+12)%24; b=np.histogram(sp.mph,np.arange(0,76,5))[0]/len(sp)*100
b64=lambda im,q:"data:image/jpeg;base64,"+base64.b64encode(cv2.imencode(".jpg",im,[1,q])[1]).decode()
vid=lambda h:cv2.VideoCapture(f"miovision sample/MIOP000769_2026_12_04-1220.{h:05d}.mp4")
tracks=[]; ev=[]; rng=np.random.default_rng(1); AX=63.
sel=n[n.hour.isin(VH)].copy(); sel=sel.sort_values("pet_s"); pick=pd.concat([sel[sel.front].head(6),sel[~sel.front].head(10)]).sort_values("pet_s")
for h in VH:
    T,s,m,t,_=trj(h); v=vid(h); v.set(1,15000); _,im=v.read(); P_=[]
    for i,q in T.groupby("track_id"):
        if np.hypot(np.diff(q.x),np.diff(q.y)).sum()<22 or len(q)<6: continue
        w=q[q.speed>2]
        if len(w)<5: continue
        a=np.unwrap(np.arctan2(w.vy,w.vx)); d=np.degrees(a[-1]-a[0]) if isinstance(a,np.ndarray) else 0; ax=abs((np.degrees(np.median(a))-AX+90)%180-90); k=2 if abs(d)>38 else 0 if ax<28 else 1
        st=np.r_[np.arange(0,len(q),3),len(q)-1]; p=s.HH.to_image(q[["x","y"]].to_numpy()[np.unique(st)]); p=p[np.r_[True,np.hypot(*np.diff(p,axis=0).T)>3]]
        if len(p)>2: P_.append([k,np.round(p).astype(int).ravel().tolist()])
    ix=rng.permutation(len(P_))[:260]; tracks.append(dict(lab=lab(T0+pd.Timedelta(hours=h)),img=b64(im,80),p=[P_[i] for i in ix]))
    for e in pick[pick.hour==h].itertuples():
        ks=[k for k in range(int((e.t-3)*5),int((e.t+1.8)*5)) if k>=0]; X0,Y0,X1,Y1=300,140,820,470; d=dict(hour=h,pet=round(e.pet_s,1),front=bool(e.front),w=X1-X0,h=Y1-Y0,v1=round(e.first_speed*2.237),v2=round(e.second_speed*2.237),t=[],f=[],a=[],b=[])
        tt=T0+pd.Timedelta(hours=h)+pd.Timedelta(seconds=float(e.t)); d["lab"]=tt.strftime("%a %b ")+str(tt.day)+", "+str(tt.hour%12 or 12)+tt.strftime(":%M:%S ")+("am" if tt.hour<12 else "pm")
        G_={x:t[t.track_id==int(i)//100].set_index("frame") for x,i in(("a",e.first_id),("b",e.second_id))}
        for x,q in G_.items(): q=q[(q.t>e.t-5)&(q.t<e.t+4)]; d["p"+x]=np.round(np.c_[(q.x1+q.x2)/2-X0,q.y2-Y0]).astype(int).tolist()
        for k in ks:
            v.set(1,k*3); ok,im=v.read()
            if not ok: continue
            d["t"].append(round(k/5-e.t,1)); d["f"].append(b64(im[Y0:Y1,X0:X1],72))
            for x,q in G_.items():
                r=q.loc[q.index==k*3] if k*3 in q.index else None; d[x].append([int(r.x1.iloc[0]-X0),int(r.y1.iloc[0]-Y0),int(r.x2.iloc[0]-X0),int(r.y2.iloc[0]-Y0)] if r is not None else None)
        ev.append(d)
ev.sort(key=lambda d:d["pet"]); LN={"A":"Near left","B":"Far left","C":"Far right","D":"Near right"}
acc=json.load(open(S+"/acc.json")); pc=lambda x:round(100*x)
D=dict(hours=H,pet=dict(lab=[f"{x:g}" for x in E],b=hist(n[~n.front]),f=hist(n[n.front])),nmh=[float(np.mean([x["nm"] for x in fh if x["h"]==q])) for q in range(24)],wd=av(lambda x:not x["we"],"n"),we=av(lambda x:x["we"],"n"),
 legs=sorted([(LN[k],int((ex.gate==k).sum())) for k in "ABCD"],key=lambda x:-x[1]),sp=dict(lab=[str(x) for x in range(0,75,5)],v=b.tolist()),p50=[round(sp[sp.h==q].mph.median()) for q in range(24)],p85=[round(sp[sp.h==q].mph.quantile(.85)) for q in range(24)],
 acc=[dict(n="Vehicles it found",v=[pc(acc["before"]["rec"]),pc(acc["after"]["rec"])],c=["var(--ax)","var(--c1)"],s=["before","after"]),dict(n="Boxes that were right",v=[pc(acc["before"]["prec"]),pc(acc["after"]["prec"])],c=["var(--ax)","var(--c1)"],s=["before","after"])],
 chk=[dict(n=a,v=v,c=["var(--ax)","var(--c1)"],s=["video","CANARY"]) for a,v in(("Near left, day",[86,88]),("Far right, night",[64,63]),("Near right, day",[25,26]),("Far left, day",[45,37]))],tracks=tracks,ev=ev)
json.dump(D,open(S+"/D.json","w"),default=lambda o:o.item()); 
pk=max(fh,key=lambda x:x["n"]); print(dict(tot=tot,hrs=round(hrs,1),n=len(n),front=int(n.front.sum()),u15=int((n.pet_s<1.5).sum()),u1=int((n.pet_s<1).sum()),f15=int((n.front&(n.pet_s<1.5)).sum()),peak=pk,legs=D["legs"],p50=sp.mph.median(),p85=sp.mph.quantile(.85),dup=sum(m["dup"] for m in M.values())/sum(m["rows"]+m["dup"] for m in M.values()),ntracks=len(sp),samp=len(sel),evs=len(ev)))
print("wd",np.round(D["wd"]),"we",np.round(D["we"])); print("nmh",np.round(D["nmh"],1)); print("pet",D["pet"]); print("p50",D["p50"],"p85",D["p85"]); print("sph",np.round(b,1)); print(acc); print(n.groupby((n.hour+12)//24).size().to_dict()); print({m: sum(x["cls"].get(m,0) for x in M.values()) for m in("car","truck","bus","pedestrian","motorcycle","cyclist")})

R=dict(tot=tot,n=len(n),front=int(n.front.sum()),u15=int((n.pet_s<1.5).sum()),f15=int((n.front&(n.pet_s<1.5)).sum()),samp=len(sel),peak=pk); json.dump(R,open(S+"/R.json","w"))
n.drop(columns=["tid"]).sort_values(["hour","t"]).round(3).to_csv("canary_results/analysis_close_crossings.csv",index=False); pd.DataFrame(H).rename(columns=dict(lab="hour_start",n="vehicles",nm="close_crossings",sp="median_mph_est",full="full_hour"))[["hour_start","full_hour","vehicles","close_crossings","median_mph_est"]].to_csv("canary_results/analysis_hourly.csv",index=False)
