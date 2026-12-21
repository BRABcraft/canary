# weather vs close crossings. argv[1] = scratch folder with D.json and all/*_g.csv; needs weather_oceana.csv from `canary weather`
import sys,glob,json,numpy as np,pandas as pd; from scipy import stats
S=sys.argv[1]; C='canary_results/'; T0=pd.Timestamp('2026-12-04 12:00'); N=169
w=pd.read_csv(C+'weather_oceana.csv',parse_dates=['hour_start']).set_index('hour_start').reindex(pd.date_range(T0,periods=N,freq='h')); assert w.rain_in.notna().all()
g=pd.concat([pd.read_csv(f) for f in glob.glob(S+'/all/*_g.csv')]); g['e']=g.gate+g.dir; m=g.groupby(['hour','track_id']).e.agg(set)
L=m[m.map(lambda s:s=={'Ain','Bout'} or s=={'Cin','Dout'})].reset_index(); h=w.reset_index(names='ts'); h['turns']=L.groupby('hour').size().reindex(range(N)).fillna(0).values
D=json.load(open(S+'/D.json')); K=['hour','t','pet_s','first_id','second_id','turner']; c=pd.concat([pd.read_csv(C+'analysis_close_crossings.csv')[K],pd.read_csv(C+'analysis_rain_recovered.csv')[K]])
c['tid']=c.first_id.where(c.turner=='first',c.second_id)//100; c=c.sort_values('pet_s').drop_duplicates(['hour','tid','turner']); h['nm']=c.groupby('hour').size().reindex(range(N)).fillna(0).astype(int).values; old=np.array([x['nm'] for x in D['hours']]); h['sp']=[x['sp'] for x in D['hours']]; h['hod']=h.ts.dt.hour
# road looked wet in one frame at the middle of the hour (67 frames around every rain report were looked at, before any rates were computed)
EV=[('Sat Dec 5, 1 to 9 am',range(13,21)),('Mon Dec 7, 12 to 8 am',range(60,68)),('Thu Dec 10, 12 to 7 am',range(132,139)),('Dec 10 to 11, 10 pm to 7 am',range(154,163))]
h['wet']=h.index.isin([i for _,e in EV for i in e]); h['rainy']=h.rain_in>=.01
def mh(flag):
    a=b=v=0
    for _,q in h.groupby('hod'):
        A,B=q[q[flag]],q[~q[flag]]; n1,n0=A.turns.sum(),B.turns.sum()
        if n1 and n0: a1,a0,T=A.nm.sum(),B.nm.sum(),n1+n0; a+=a1*n0/T; b+=a0*n1/T; v+=(a1+a0)*n1*n0/T**2
    r=a/b; se=np.sqrt(v/a/b); return [round(float(x),2) for x in (r,r*np.exp(-1.96*se),r*np.exp(1.96*se))]
d=h[~h.wet].groupby('hod')[['nm','turns']].sum(); h['exp']=h.turns*h.hod.map(d.nm/d.turns)
t=h.groupby('hod')[['nm','turns']].transform('sum'); e=h.turns*(t.nm-h.nm)/(t.turns-h.turns); h['res']=(h.nm-e)/np.sqrt(e.clip(.5)); k=h[h.turns>=50]
cor=[]
for x,n in(('rain_in','Rain'),('visibility_mi','Visibility'),('temp_f','Temperature'),('wind_mph','Wind')):
    r=stats.spearmanr(k[x],k.res)[0]; s=[stats.spearmanr(np.roll(h[x].values,j)[k.index],k.res)[0] for j in range(1,N)]
    cor.append([n,round(float(r),2),round((1+sum(abs(q)>=abs(r)-1e-12 for q in s))/N,2)])
W=h[h.wet]; sd=h[~h.wet].groupby('hod').sp.mean(); so=W.groupby('hod').sp.mean()
R=dict(nm=[int(x) for x in h.nm],exp_h=[round(float(x),2) for x in h.exp],addw=int((h.nm-old)[h.wet].sum()),addd=int((h.nm-old)[~h.wet].sum()),rain=[round(float(x),3) for x in h.rain_in],tr=[int(x) for x in h.trace.astype(bool)],wet=[int(x) for x in h.wet],turns=[int(x) for x in h.turns],rate=[round(100*a/b,1) if b>=50 else None for a,b in zip(h.nm,h.turns)],
 ev=[[n,int(h.nm[list(q)].sum()),round(float(h.exp[list(q)].sum()),1),int(h.turns[list(q)].sum())] for n,q in EV],obs=int(W.nm.sum()),exp=round(float(W.exp.sum()),1),wt=int(W.turns.sum()),wh=len(W),dh=int((~h.wet).sum()),rh=int(h.rainy.sum()),tot=round(float(h.rain_in[h.rainy].sum()),2),
 rw=round(100*W.nm.sum()/W.turns.sum(),1),rx=round(100*W.exp.sum()/W.turns.sum(),1),rr=mh('wet'),rr2=mh('rainy'),cor=cor,nk=len(k),slow=[int((so<sd[so.index]).sum()),len(so)])
# share of left turns with at least one near miss. strict = main list; the wet/dry comparison includes the video-checked ones
c0=pd.read_csv(C+'analysis_close_crossings.csv'); c0['tid']=c0.first_id.where(c0.turner=='first',c0.second_id)//100; L['hod']=(L.hour+12)%24
has=lambda q:pd.MultiIndex.from_frame(L[['hour','track_id']].astype(int)).isin(pd.MultiIndex.from_frame(q[['hour','tid']].astype(int)))
L['m']=has(c0); L['m15']=has(c0[c0.pet_s<1.5]); L['mf']=has(c0[c0.turner=='first']); L['mw']=has(c); L['wet']=L.hour.map(h.wet)
q=L.groupby('hod').m.agg(['mean','size']); dw=L[~L.wet].groupby('hod').mw.mean(); lw=L[L.wet]
R.update(p=round(100*float(L.m.mean()),1),p15=round(100*float(L.m15.mean()),1),pf=round(100*float(L.mf.mean()),1),pn=int(L.m.sum()),pt=len(L),ph=[[round(100*float(q['mean'][i]),1) if q['size'][i]>=50 else None,int(q['size'][i])] for i in range(24)],pw=round(100*float(lw.mw.mean()),1),pd=round(100*float(lw.hod.map(dw).mean()),1),pwn=int(lw.mw.sum()))
json.dump(R,open(S+'/weather.json','w')); print({a:b for a,b in R.items() if a not in('nm','exp_h','rain','tr','wet','turns','rate')}); print('agree: rain hours where road looked wet',int((h.rainy&h.wet).sum()),'of',int(h.rainy.sum()),'not:',[str(x) for x in h.ts[h.rainy&~h.wet]])
