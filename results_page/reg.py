import sys,numpy as np,cv2,glob,os,json; S=sys.argv[1]; sys.path.insert(0,S); k,n=int(sys.argv[2]),int(sys.argv[3])
from cam import *; P=np.load(S+"/P.npy"); f,k1,k2=P[:3]; cv2.setNumThreads(2)
fs=sorted(sum([glob.glob(f"canary_results/dataset/final/{s}/*.jpg") for s in("train","valid","test")],[]),key=os.path.basename)
hr=lambda p:int(os.path.basename(p).split(".")[1].split("_")[0])
m=np.full((540,960),255,np.uint8); m[495:,700:]=0; cl=cv2.createCLAHE(3,(8,8)); sf=cv2.SIFT_create(3000,contrastThreshold=.02); bf=cv2.BFMatcher()
ray=lambda p:(lambda q:q/np.linalg.norm(q,axis=1,keepdims=True))(np.c_[undist(p,f,k1,k2),np.ones(len(p))])
ks,ds=sf.detectAndCompute(cl.apply(cv2.imread(S+"/fr_00070.png",0)),m); r0=ray(np.array([a.pt for a in ks]))
def kab(a,b):
    U,_,V=np.linalg.svd(a.T@b); d=np.sign(np.linalg.det(V.T@U.T)); return V.T@np.diag([1,1,d])@U.T   # b=R a
out=[]; rng=np.random.default_rng(0)
for p in fs:
    if hr(p)%n!=k: continue
    kk,d=sf.detectAndCompute(cl.apply(cv2.imread(p,0)),m)
    if d is None or len(kk)<10: continue
    g=[a for a,b in bf.knnMatch(d,ds,k=2) if a.distance<.75*b.distance]
    if len(g)<10: continue
    a=ray(np.array([kk[x.queryIdx].pt for x in g])); b=r0[[x.trainIdx for x in g]]; best=(0,None)
    for _ in range(300):
        i=rng.choice(len(a),2,False); R=kab(a[i],b[i]); e=np.linalg.norm(a@R.T-b,axis=1)<4/f
        if e.sum()>best[0]: best=(e.sum(),e)
    e=best[1]
    if best[0]<8: continue
    R=kab(a[e],b[e]); rv=cv2.Rodrigues(R)[0].ravel(); out.append([hr(p),int(best[0]),*rv.tolist(),float(np.median(np.linalg.norm(a[e]@R.T-b[e],axis=1))*f)])
json.dump(out,open(f"{S}/reg{k}.json","w"))
