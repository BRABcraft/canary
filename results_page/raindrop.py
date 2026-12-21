# events rejected only by the smooth-path filter: save them and draw before/at/after frames. argv: scratch k n
from n2 import trj,cell; from cl import *
import glob; k,n=int(sys.argv[2]),int(sys.argv[3]); J=[json.load(open(f)) for f in glob.glob(S+"/fun/*.json")]; hs=sorted(int(j["h"]) for j in J if j["path"]>j["strict"])
for h in hs[k::n]:
    if os.path.exists(S+f"/fun/{h}_d.csv"): continue
    T,s,m,t,nd=trj(h); s.conflicts.pet_s=3.0; s.conflicts.min_angle_deg=80; p=pet_conflicts(T,s.conflicts); D={i:g for i,g in T.groupby("track_id")}; v=cv2.VideoCapture(f"D:/MIOP000769_2026_12_04-1220/MIOP000769_2026_12_04-1220.{h:05d}.mp4"); out=[]
    for e in p.itertuples():
        if e.overlap or min(e.first_speed,e.second_speed)<4 or not 125<=e.angle_deg<=168: continue
        good=True; turn=True; why=[]
        for i,tc in((e.first_id,e.t-e.pet_s),(e.second_id,e.t)):
            g=D[i]; w=g[(g.t>=tc-1.6)&(g.t<=tc+1.6)]
            if len(w)<5: turn=False; break
            st=np.c_[np.diff(w.x_raw),np.diff(w.y_raw)]; kink=np.hypot(*(np.diff(st,axis=0)).T).max(); dev=np.hypot(w.x-w.x_raw,w.y-w.y_raw).max(); L=np.hypot(np.diff(g.x),np.diff(g.y)).sum()
            b=[a for a,c in(("kink%.1f"%kink,kink>2.6),("dev%.1f"%dev,dev>1.3),("short%.0f"%L,L<8),("fast",w.speed.max()>30)) if c]; why+=b; good&=not b
            hd=np.unwrap(np.arctan2(g.vy,g.vx)[g.speed>1.5]); turn&=abs(np.degrees(hd[-1]-hd[0]))<75 if len(hd)>3 else True
        if good or not turn: continue
        c=[cv2.resize(cell(v,t,e,x,s)[150:530,60:800],(400,205)) for x in(e.t-e.pet_s-.6,e.t-e.pet_s/2,e.t+.3)]; c=np.hstack(c); cv2.putText(c,f"h{h} t{e.t:.0f} gap{e.pet_s:.1f} {' '.join(why)}",(4,16),0,.5,(0,255,255),1,16); cv2.imwrite(S+f"/fun/e{h}_{len(out)}.png",c); out.append(dict(h=h,i=len(out),t=e.t,pet=e.pet_s,a=e.first_id,b=e.second_id,why=" ".join(why)))
    pd.DataFrame(out).to_csv(S+f"/fun/{h}_d.csv",index=False)
