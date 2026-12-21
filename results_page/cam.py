import numpy as np
C=np.array([480.,270.])
def undist(p,f,k1,k2):
    q=(np.asarray(p,float)-C)/f; u=q.copy()
    for _ in range(25):
        r2=(u**2).sum(-1,keepdims=True); u=q/np.clip(1+k1*r2+k2*r2*r2,.2,None)
    return u
def Rcam(pitch,roll,yaw=0.):
    # rows: camera axes (right,down,forward) in world (x,y,z up); forward=+y tilted down by pitch
    cp,sp=np.cos(pitch),np.sin(pitch)
    R=np.array([[1,0,0],[0,-sp,-cp],[0,cp,-sp]])
    cr,sr=np.cos(roll),np.sin(roll); R=np.array([[cr,sr,0],[-sr,cr,0],[0,0,1]])@R
    cy,sy=np.cos(yaw),np.sin(yaw); return R@np.array([[cy,sy,0],[-sy,cy,0],[0,0,1]])
def ground(p,P,yaw=0.,dp=0.):
    f,k1,k2,pi,ro,h=P; u=undist(p,f,k1,k2); d=np.concatenate([u,np.ones(u.shape[:-1]+(1,))],-1)@Rcam(pi+dp,ro,yaw)
    s=h/np.clip(-d[...,2],1e-3,None); return d[...,:2]*s[...,None]
def proj(X,P,yaw=0.,dp=0.):
    f,k1,k2,pi,ro,h=P; c=(X-np.array([0,0,h]))@Rcam(pi+dp,ro,yaw).T; u=c[...,:2]/np.clip(c[...,2:],.3,None)
    r2=(u**2).sum(-1,keepdims=True); return u*(1+k1*r2+k2*r2*r2)*f+C
