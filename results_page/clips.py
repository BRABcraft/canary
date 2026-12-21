# film clips with CANARY's boxes, growing paths and a gap timer. argv: clip number 1-4
import sys,subprocess,cv2,numpy as np,pandas as pd
from PIL import Image,ImageDraw,ImageFont
OUT="canary_video_clips/"; RUN="canary_results/runs/final/MIOP000769_2026_12_04-1220.%05d/"; VID="D:/MIOP000769_2026_12_04-1220/MIOP000769_2026_12_04-1220.%05d.mp4"
AM,BL,WH=(255,176,32),(77,163,255),(255,255,255); K=2; FB=lambda s:ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf",s)
def tr(h,i):
    f="people.csv" if i>=1000000 else "tracks.csv"; d=pd.read_csv(RUN%h+f); d=d[d.track_id==i].sort_values("t"); assert len(d),(h,i); return d
def box(d,t,c):
    T=d.t.to_numpy()
    if t<T[0]-.05 or t>T[-1]+.05: return None
    j=np.searchsorted(T,t); j0,j1=max(0,j-1),min(len(T)-1,j)
    if T[j1]-T[j0]>1.2: return None
    return np.array([np.interp(t,T,c[:,k]) for k in range(4)])
def smooth(d): return d[["x1","y1","x2","y2"]].rolling(3,center=True,min_periods=1).mean().to_numpy()
cc=pd.read_csv("canary_results/analysis_close_crossings.csv"); r=cc[(cc.hour==70)&((cc.t-1696.061).abs()<.1)].iloc[0]
C={1:dict(n="1_left_turn_oncoming",h=70,a=(int(r.first_id)//100,AM),b=(int(r.second_id)//100,BL),g=(r.t-r.pet_s,r.t),gap=r.pet_s),
   2:dict(n="2_car_beside_person",h=3,a=(1000110,AM),b=(1807,BL),g=(1859.6,1859.85),gap=.25),
   3:dict(n="3_cyclist_behind_car",h=91,a=(1836,BL),b=(1000075,AM),g=(2216.4-1.9,2216.4),gap=1.9),
   4:dict(n="4_cyclist_waiting",h=4,a=(1000016,AM),b=None,g=None)}
k=int(sys.argv[1]); c=C[k]; v=cv2.VideoCapture(VID%c["h"]); fps=v.get(5); S=[(tr(c["h"],x[0]),x[1]) for x in(c["a"],c["b"]) if x]; S=[(d,q,smooth(d)) for d,q in S]
def enc(p): return subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080","-r","15","-i","-","-vf","fps=30","-c:v","libx264","-preset","fast","-crf","16","-pix_fmt","yuv420p","-movflags","+faststart",p],stdin=subprocess.PIPE)
e1,e2=enc(OUT+c["n"]+".mp4"),enc(OUT+"clean/"+c["n"]+"_clean.mp4")
if k==4: plan=[(500+i/fps*12,12) for i in range(int(100/12*fps))]+[(600+i/fps,1) for i in range(int(13*fps))]; on=602
else: s0,s1=c["g"][0]-5,c["g"][1]+3.5; plan=[(s0+i/fps,1) for i in range(int((s1-s0)*fps))]; on=-1
sp=None
if c["g"]:  # ring where the two drawn paths meet (or come closest)
    Pq=[]
    for d,_,q in S:
        m=((d.t>c["g"][0]-4)&(d.t<c["g"][1]+4)).to_numpy(); z=np.c_[(q[m,0]+q[m,2])/2,q[m,3]]; u=np.linspace(0,len(z)-1,len(z)*15); Pq.append(np.c_[np.interp(u,range(len(z)),z[:,0]),np.interp(u,range(len(z)),z[:,1])])
    g=np.hypot(*(Pq[0][:,None]-Pq[1][None]).transpose(2,0,1)); a_,b_=np.unravel_index(g.argmin(),g.shape); sp=(Pq[0][a_]+Pq[1][b_])/2; print("paths meet within",round(float(g.min()),1),"px")
pos=-9
for t,sx in plan:
    f=int(round(t*fps))
    if f!=pos: 
        if not 0<f-pos<=13: v.set(1,f)
        else:
            for _ in range(f-pos-1): v.grab()
        ok,im=v.read(); pos=f+0
        if not ok: break
        pos=f+0
    im2=cv2.resize(im,(1920,1080),interpolation=cv2.INTER_LANCZOS4)[:,:,::-1]; e2.stdin.write(im2.tobytes()); P=Image.fromarray(im2).convert("RGBA"); L=Image.new("RGBA",P.size,(0,0,0,0)); D=ImageDraw.Draw(L)
    if t>=on:
        for d,q,x in S:
            m=((d.t<=t)&(d.t>=t-6)).to_numpy(); bb=box(d,t,x); pts=[((a[0]+a[2])/2*K,a[3]*K) for a in x[m]]+([((bb[0]+bb[2])/2*K,bb[3]*K)] if bb is not None else [])
            if len(pts)>1 and k!=4 or (k==4 and t>607 and len(pts)>1): D.line(pts,fill=q+(170,),width=6,joint="curve")
            if bb is not None: D.rounded_rectangle([z*K for z in bb],8,outline=q+(255,),width=4)
        if c["g"]:
            a,b=c["g"]; X,Y=sp[0]*K,sp[1]*K
            if t>=a-.03 and k!=2: D.ellipse([X-26,Y-13,X+26,Y+13],outline=WH+(230,),width=4)
            if t>=a-.03:
                done=t>=b; val=c["gap"] if done else max(0,t-a); tx=f"GAP  {val:.1f} s"; D.rounded_rectangle([60,60,450,164],16,fill=(0,0,0,170)); D.text((88,76),tx,font=FB(54),fill=(AM if done else WH)+(255,))
    if sx>1: D.rounded_rectangle([60,60,372,136],14,fill=(0,0,0,150)); D.text((84,72),"12x speed",font=FB(40),fill=WH+(255,))
    e1.stdin.write(np.asarray(Image.alpha_composite(P,L).convert("RGB")).tobytes())
for e in(e1,e2): e.stdin.close(); e.wait()
print(c["n"],"first/second",c["a"][0],c["b"] and c["b"][0],round(c.get("gap",0),2))
