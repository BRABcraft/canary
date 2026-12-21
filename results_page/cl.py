from an import *
def r2h(p,h):   # reference-view pixel -> that hour's pixel
    M=cv2.Rodrigues(V[h])[0]; u=undist(np.asarray(p,float),f,k1,k2); c=np.c_[u,np.ones(len(u))]@M; u=c[:,:2]/c[:,2:]; r=(u**2).sum(1,keepdims=True); return u*(1+k1*r+k2*r*r)*f+C
def h2r(p,h):
    M=cv2.Rodrigues(V[h])[0]; u=undist(np.asarray(p,float),f,k1,k2); c=np.c_[u,np.ones(len(u))]@M.T; u=c[:,:2]/c[:,2:]; r=(u**2).sum(1,keepdims=True); return u*(1+k1*r+k2*r*r)*f+C
G={"A":[(40,255),(150,290),(390,525)],"B":[(112,268),(385,186)],"C":[(480,182),(740,226)],"D":[(640,290),(600,520)]}
IN={"A":(1,-.6),"B":(.6,1),"C":(-.35,1),"D":(-1,-.2)}   # image direction pointing into the junction
def dedupe(t):
    """same vehicle boxed twice in a frame: keep the box of the longer-lived track"""
    n=t.groupby("track_id").frame.transform("size").to_numpy(); t=t.assign(n=n).sort_values(["frame","n"],ascending=[True,False],kind="stable").reset_index(drop=True)
    fr=t.frame.to_numpy(); B=t[["x1","y1","x2","y2"]].to_numpy(); ar=(B[:,2]-B[:,0])*(B[:,3]-B[:,1]); drop=np.zeros(len(t),bool); sh=1
    while True:
        s=np.zeros(len(t),bool); s[:-sh]=fr[:-sh]==fr[sh:]; i=np.flatnonzero(s)
        if len(i)==0: break
        j=i+sh; w=np.clip(np.minimum(B[i,2],B[j,2])-np.maximum(B[i,0],B[j,0]),0,None); hh=np.clip(np.minimum(B[i,3],B[j,3])-np.maximum(B[i,1],B[j,1]),0,None); I=w*hh
        bad=(I/(ar[i]+ar[j]-I)>.6)|(I/np.minimum(ar[i],ar[j])>.9); drop[j[bad&~drop[i]]]=True; sh+=1
    return t[~drop],int(drop.sum())
def gates(t,h):
    t=t.sort_values(["track_id","frame"]); R=h2r(np.c_[(t.x1+t.x2)/2,t.y2],h); id_=t.track_id.to_numpy(); tt=t.t.to_numpy(); ok=(id_[1:]==id_[:-1])&(np.diff(tt)<2.6); p,q=R[:-1][ok],R[1:][ok]; I=id_[1:][ok]; T=tt[1:][ok]; out=[]
    X=lambda a,b,c:(b[...,0]-a[...,0])*(c[...,1]-a[...,1])-(b[...,1]-a[...,1])*(c[...,0]-a[...,0])
    for g,L in G.items():
        for a,b in zip(np.array(L[:-1],float),np.array(L[1:],float)):
            m=(X(a,b,p)*X(a,b,q)<0)&(X(p,q,a[None])*X(p,q,b[None])<0); s=np.sign((q-p)[m]@np.array(IN[g]))
            nrm=np.array([-(b-a)[1],(b-a)[0]]); nrm=nrm*np.sign(nrm@np.array(IN[g])); s=np.sign((q-p)[m]@nrm)
            out+= [(g,"in" if k>0 else "out",i,x) for k,i,x in zip(s,I[m],T[m])]
    d=pd.DataFrame(out,columns=["gate","dir","track_id","t"]); net=d.assign(v=np.where(d.dir=="in",1,-1)).groupby(["gate","track_id"]).agg(v=("v","sum"),t=("t","last")).reset_index(); net=net[net.v!=0]; net["dir"]=np.where(net.v>0,"in","out")
    cls=t.assign(w=t.conf).groupby(["track_id","cls"]).w.sum().reset_index().sort_values("w").drop_duplicates("track_id",keep="last").set_index("track_id").cls; net["cls"]=net.track_id.map(cls); return net.drop(columns="v")
