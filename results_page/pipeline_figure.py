import sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch as FB, Rectangle as R, Circle as C, Polygon as PG, FancyArrowPatch as FA, Wedge
plt.rcParams["font.family"]="Times New Roman"
f,ax=plt.subplots(figsize=(8,5.4),dpi=300); ax.set_xlim(0,100); ax.set_ylim(0,68); ax.axis("off")
BL,OR,GR,PU,YE="#2f6fd0","#f08a24","#2e9e5b","#7a4fc4","#f2c230"
def panel(x,y,w,h,t,c):
    ax.add_patch(FB((x,y),w,h,"round,pad=0,rounding_size=1.2",fc="white",ec=c,lw=1.6)); ax.add_patch(FB((x,y+h-5),w,5,"round,pad=0,rounding_size=1.2",fc=c,ec=c)); ax.text(x+w/2,y+h-2.5,t,ha="center",va="center",color="white",fontsize=10.5,weight="bold")
def box(x,y,w,h,t,s):
    ax.add_patch(R((x,y),w,h,fc="white",ec="black",lw=.9)); ax.text(x+w/2,y+h*.36,t,ha="center",va="center",fontsize=9,weight="bold"); ax.text(x+w/2,y+h*.15,s,ha="center",va="center",fontsize=7.6,color="#333")
def arr(a,b,cs="arc3",ls="-",lab=None,lp=None):
    ax.add_patch(FA(a,b,arrowstyle="-|>",mutation_scale=11,lw=1.2,color="black",connectionstyle=cs,ls=ls))
    if lab: ax.text(*lp,lab,fontsize=7.5,style="italic",ha="center")
# icons (cx,cy = icon center)
def cam(x,y): ax.add_patch(R((x-3,y-1.8),5,3.6,fc="#555",ec="black",lw=.6)); ax.add_patch(PG([(x+2,y),(x+3.6,y+1.6),(x+3.6,y-1.6)],fc="#555")); ax.add_patch(C((x-.5,y),1.1,fc=BL,ec="white",lw=.6)); ax.add_patch(R((x-2.3,y+1.8),1.2,.8,fc="#c00"))
def pic(x,y): ax.add_patch(R((x-3,y-2.2),6,4.4,fc="#dff0ff",ec="black",lw=.6)); ax.add_patch(PG([(x-3,y-2.2),(x-.6,y+.6),(x+1,y-.8),(x+3,y-2.2)],fc=GR)); ax.add_patch(R((x-2.4,y-1.6),2.2,1.6,fill=False,ec=OR,lw=1)); ax.add_patch(R((x+.6,y+.1),1.8,1.4,fill=False,ec=OR,lw=1))
def car(x,y): ax.add_patch(FB((x-3,y-1.2),6,2,"round,pad=0,rounding_size=.6",fc=BL,ec="black",lw=.5)); ax.add_patch(PG([(x-1.6,y+.8),(x-.8,y+2),(x+1,y+2),(x+1.8,y+.8)],fc=BL,ec="black",lw=.5)); [ax.add_patch(C((x+d,y-1.2),.7,fc="#222")) for d in(-1.8,1.8)]; ax.add_patch(R((x-3.6,y-2.2),7.2,5,fill=False,ec=OR,lw=1,ls="--"))
def ped(x,y,c=OR): ax.add_patch(C((x-1.6,y+1.8),.7,fc=c)); ax.plot([x-1.6,x-1.6,x-2.4],[y+1.1,y-.6,y-2],color=c,lw=1.6); ax.plot([x-1.6,x-.9],[y-.6,y-2],color=c,lw=1.6); ax.add_patch(C((x+1.2,y-1.4),.9,fill=False,ec=GR,lw=1.2)); ax.add_patch(C((x+3.2,y-1.4),.9,fill=False,ec=GR,lw=1.2)); ax.plot([x+1.2,x+2,x+3.2],[y-1.4,y,y-1.4],color=GR,lw=1.2)
def trk(x,y): import numpy as np; t=np.linspace(0,1,20); ax.plot(x-3+6*t,y-2+3*t**2,color=PU,lw=1.6); ax.plot(x-3+6*t,y+1.5-3*t,color=OR,lw=1.6); [ax.add_patch(C((x-3+6*s,y-2+3*s*s),.35,fc=PU)) for s in(0,.33,.66,1)]
def grid(x,y): ax.add_patch(PG([(x-3,y-2),(x+3,y-2),(x+2,y+2),(x-2,y+2)],fc="#e8f5e9",ec="black",lw=.6)); [ax.plot([x-3+1.5*i,x-2+i],[y-2,y+2],color=GR,lw=.6) for i in range(5)]; ax.plot([x-2.5,x+2.5],[y,y],color=GR,lw=.6)
def bars(x,y): [ax.add_patch(R((x-3+i*1.5,y-2),1.1,h,fc=c)) for i,(h,c) in enumerate([(1.5,BL),(3,BL),(4.2,OR),(2.3,BL)])]; ax.plot([x-3.2,x+3],[y-2,y-2],color="black",lw=.7)
def eng(x,y): ax.add_patch(C((x-1.5,y+1.4),1.1,fc="#f1c27d",ec="black",lw=.5)); ax.add_patch(Wedge((x-1.5,y-2.1),2.4,0,180,fc=YE,ec="black",lw=.5)); ax.add_patch(R((x+.6,y-1.8),2.8,3.4,fc="white",ec="black",lw=.6)); [ax.plot([x+1.1,x+3],[y+.9-i*.9]*2,color="#888",lw=.7) for i in range(3)]; ax.text(x+.9,y+.7,"✓",color=GR,fontsize=6)
def cloud(x,y): [ax.add_patch(C((x+dx,y+dy),r,fc="#9cc8f0",ec="none")) for dx,dy,r in((-1.5,0,1.3),(0,.7,1.7),(1.6,0,1.3))]; [ax.plot([x+d,x+d-.4],[y-1.4,y-2.4],color=BL,lw=1) for d in(-1,0,1)]
panel(1,3,24,62,"1. Data Collection",BL); panel(29,3,33,62,"2. Detection and Tracking",OR); panel(66,36,33,29,"3. Measurement",GR); panel(66,3,33,29,"4. Human Review",PU)
B=[(3,36,20,20,"City camera video","168 hours, 15 fps",cam),(3,7,20,20,"Hand-labeled frames","496 pictures",pic),
   (31,36,14.5,20,"Vehicle AI","RF-DETR, tuned",car),(46.5,36,14,20,"People AI","RF-DETR, stock",ped),(36,7,21,20,"Tracker","ByteTrack: one path each",trk),
   (68,38,14.5,21,"Ground map","pixels to meters",grid),(83.5,38,14,21,"Near misses","gaps, counts, score",bars),
   (83.5,5,14,21,"Results page","charts, replays",bars),(68,5,14.5,21,"Engineer","checks flags",eng)]
for x,y,w,h,t,s,ic in B: box(x,y,w,h,t,s); ic(x+w/2,y+h*.72)
arr((13,36),(13,27),lab="sample frames",lp=(19.2,31))
arr((23,14),(31,40),"arc3,rad=.25",ls="--",lab="train",lp=(26.6,31))
arr((23,47),(31,47)); arr((16,56),(53.5,56),"arc3,rad=-.15")
arr((38.2,36),(43,27),"arc3,rad=.1"); arr((53.5,36),(50,27),"arc3,rad=-.1")
arr((57,22),(68,46),"arc3,rad=-.25"); arr((82.5,48),(83.5,48))
arr((90.5,38),(90.5,26)); arr((83.5,15),(82.5,15))
arr((75.2,5),(46.5,7),"arc3,rad=-.15",ls="--",lab="feedback: fix labels and rules",lp=(62,.4))
plt.savefig(sys.argv[1] if len(sys.argv)>1 else "canary_pipeline_figure.png",bbox_inches="tight",pad_inches=.05,facecolor="white"); print("ok")
