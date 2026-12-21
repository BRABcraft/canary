# confirmed passes (looked at in the video) -> csv + people.json for the page
from cl import *
import base64,glob
OK={0:"bike",11:"bike",12:"bike",35:"bike",102:"bike",40:"scooter or bike",121:"scooter or bike",**{i:"walking" for i in(1,2,3,4,5,9,20,29,32,34,36,37,38,41,42,113,117,123,126,127,128)}}
d=pd.concat([pd.read_csv(S+"/ped_rev.csv",index_col=0),pd.read_csv(S+"/ped_rev2.csv",index_col=0)]); d=d.loc[list(OK)].copy(); d["who"]=[OK[i] for i in d.index]; T0=pd.Timestamp("2026-12-04 12:00")
def spot(r):
    if r.x<-12 and r.y<30: return "Right-turn lane, near left"
    if r.x>12 and r.y>48 or (r.x>10 and r.y>49): return "Far right road"
    return "Elsewhere"
d["spot"]=d.apply(spot,axis=1); d["vehicle_second"]=d.tv>d.tp
def lab(h,s):
    t=T0+pd.Timedelta(hours=int(h),seconds=float(s)+(1258 if h==0 else 0)); return t.strftime("%a %b ")+str(t.day)+", "+str(t.hour%12 or 12)+t.strftime(":%M:%S ")+("am" if t.hour<12 else "pm")
d["when"]=[lab(h,s) for h,s in zip(d.h,d.tp)]; d=d.sort_values("gap"); d[["when","h","tp","tv","who","vc","gap","vehicle_second","spot"]].round(2).rename(columns={"h":"recording","tp":"person_s","tv":"vehicle_s","vc":"vehicle","gap":"gap_s"}).to_csv("canary_results/analysis_people_passes.csv",index=False)
ev=[]
for r in d[(d.gap<1.5)|(d.who=="bike")].itertuples():
    v=cv2.VideoCapture(f"D:/MIOP000769_2026_12_04-1220/MIOP000769_2026_12_04-1220.{r.h:05d}.mp4"); p=pd.read_csv(RUN%r.h+"/people.csv"); t=pd.read_csv(RUN%r.h+"/tracks.csv"); p=p[p.track_id==r.p//100]; t=t[t.track_id==r.v//100]; q=p.iloc[(p.t-r.tp).abs().argsort()[:1]].iloc[0]; W,H=440,276; X0=int(np.clip((q.x1+q.x2)/2-W/2,0,960-W)); Y0=int(np.clip((q.y1+q.y2)/2-H/2,0,540-H)); a,b=sorted((r.tp,r.tv)); e=dict(pet=round(r.gap,1),lab=r.when,who=r.who,spot=r.spot,vs=bool(r.vehicle_second),w=W,h=H,t=[],f=[],a=[],b=[])
    for n,g in(("pa",p),("pb",t)): g=g[(g.t>a-3)&(g.t<b+3)]; e[n]=np.round(np.c_[(g.x1+g.x2)/2-X0,g.y2-Y0]).astype(int).tolist()
    for k in range(max(0,int((a-2)*5)),int((b+1.6)*5)+1):
        v.set(1,k*3); ok,im=v.read()
        if not ok: continue
        e["t"].append(round(k/5-b,1)); e["f"].append("data:image/jpeg;base64,"+base64.b64encode(cv2.imencode(".jpg",im[Y0:Y0+H,X0:X0+W],[1,52])[1]).decode())
        for n,g in(("a",p),("b",t)):
            z=g[(g.t-k/5).abs()<.11]; e[n].append([int(z.x1.iloc[0]-X0),int(z.y1.iloc[0]-Y0),int(z.x2.iloc[0]-X0),int(z.y2.iloc[0]-Y0)] if len(z) else None)
    ev.append(e)
L=[]
for h in range(169):
    q=pd.read_csv(RUN%h+"/people.csv")
    if len(q): L+= [((h+12)%24,c) for c in q.groupby("track_id").cls.first()]
L=pd.DataFrame(L,columns=["hod","cls"]); pb=L[L.cls!="motorcycle"]; full=np.array([sum(1 for h in range(1,168) if (h+12)%24==i) for i in range(24)])
X=dict(n=len(d),u15=int((d.gap<1.5).sum()),bike=int((d.who=="bike").sum()),vs=int(d.vehicle_second.sum()),spot=d.spot.value_counts().to_dict(),gap=np.histogram(d.gap,[0,.5,1,1.5,2,2.5,3.01])[0].tolist(),tr=L.cls.value_counts().to_dict(),hod=[round(float((pb.hod==i).sum()/max(full[i],1)),1) for i in range(24)],ev=ev)
json.dump(X,open(S+"/people.json","w"),default=int); print({k:v for k,v in X.items() if k!="ev"},len(ev),round(len(json.dumps(ev))/1e6,1),"MB"); print(d[["when","who","gap","vehicle_second","spot"]].to_string())
