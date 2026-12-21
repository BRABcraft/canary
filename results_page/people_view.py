from cl import *
d=pd.read_csv(S+"/ped_all.csv"); lim=np.where(d.pc=="cyclist",12,4.5); bad=d.ps>lim; print("too fast for a person:",int(bad.sum())); d=d[~bad].sort_values(["h","tp"]).reset_index(drop=True); d.to_csv(S+"/ped_rev.csv"); print(len(d))
from concurrent.futures import ThreadPoolExecutor
def row(r):
    v=cv2.VideoCapture(f"D:/MIOP000769_2026_12_04-1220/MIOP000769_2026_12_04-1220.{r.h:05d}.mp4"); fps=v.get(5); p=pd.read_csv(RUN%r.h+"/people.csv"); t=pd.read_csv(RUN%r.h+"/tracks.csv"); p=p[p.track_id==r.p//100]; t=t[t.track_id==r.v//100]; q=p.iloc[(p.t-r.tp).abs().argsort()[:1]].iloc[0]; cx,cy=(q.x1+q.x2)/2,(q.y1+q.y2)/2; a,b=sorted((r.tp,r.tv)); cs=[]
    H=max(60,min(130,(q.y2-q.y1)*3)); W=H*1.6; x0=int(np.clip(cx-W,0,960-2*W)); y0=int(np.clip(cy-H,0,540-2*H))
    for tt in(a-.6,(a+b)/2,b+.6):
        v.set(1,max(0,int(round(tt*fps)))); ok,im=v.read()
        for g,c in((p,(60,230,60)),(t,(255,120,60))):
            for e in g.iloc[(g.t-tt).abs().argsort()[:1]].itertuples():
                if abs(e.t-tt)<.3: cv2.rectangle(im,(int(e.x1),int(e.y1)),(int(e.x2),int(e.y2)),c,1)
        cs.append(cv2.resize(im[y0:int(y0+2*H),x0:int(x0+2*W)],(384,240),interpolation=cv2.INTER_CUBIC))
    o=np.hstack(cs); cv2.putText(o,f"#{r.Index} h{r.h} {r.pc[:4]} gap{r.gap:.1f} ang{r.ang:.0f} v{r.vs:.0f}/{r.ps:.1f} sep{r.sep}",(4,16),0,.5,(0,255,255),1,16); return o
with ThreadPoolExecutor(4) as e: I=list(e.map(row,d.itertuples()))
for j in range(0,len(I),14):
    b=I[j:j+14]; b+= [I[0]*0]*(len(b)%2); cv2.imwrite(S+f"/ped/R{j//14}.jpg",np.vstack([np.hstack(b[i:i+2]) for i in range(0,len(b),2)]))
