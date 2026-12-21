from cl import *; from scipy.signal import savgol_filter
D=json.load(open(S+"/D.json")); rng=np.random.default_rng(1); AX=63.
for j,h in enumerate([4,21,36,70,90,113,130,152]):
    t,_=dedupe(pd.read_csv(RUN%h+"/tracks.csv")); H_=Hh(h); P_=[]
    for i,q in t.sort_values("frame").groupby("track_id"):
        if len(q)<9 or np.diff(q.t).max()>2.6: continue
        c=np.c_[(q.x1+q.x2)/2,q.y2]; 
        if np.abs(np.diff(c,axis=0,n=2)).max()>45: continue      # box jumped to another vehicle
        c=savgol_filter(c,7,2,axis=0)
        if np.hypot(*(c-c[0]).T).max()<130: continue
        w=H_.to_world(c); s=np.r_[0,np.cumsum(np.hypot(*np.diff(w,axis=0).T))]
        if s[-1]<22: continue
        a=w[np.searchsorted(s,9)]-w[0]; b=w[-1]-w[np.searchsorted(s,s[-1]-9)]; A=np.degrees(np.arctan2(a[1],a[0])); B=np.degrees(np.arctan2(b[1],b[0])); d=abs((B-A+180)%360-180); m=np.degrees(np.arctan2(*(w[-1]-w[0])[::-1])); ax=abs((m-AX+90)%180-90)
        e=h2r(c[[0,-1]],h); L=["D" if x>560 and y>=232 else "C" if x>430 and y<232 else "A" if y>288 else "B" for x,y in e]; pr="".join(sorted(L))
        if L[0]==L[1]: continue
        k=0 if pr=="AC" else 1 if pr=="BD" else 2; keep=[0]
        for z in range(1,len(c)):
            if np.hypot(*(c[z]-c[keep[-1]]))>14 or z==len(c)-1: keep.append(z)
        P_.append([k,np.round(c[keep]).astype(int).ravel().tolist()])
    D["tracks"][j]["p"]=[P_[i] for i in rng.permutation(len(P_))[:260]]; print(h,len(P_),np.bincount([p[0] for p in P_],minlength=3))
json.dump(D,open(S+"/D.json","w"))
