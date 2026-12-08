from load import *
import pickle
out=pickle.load(open('ens.pkl','rb')); B=Lm.B
ix={n:i for i,n in enumerate(names)}
rows=[]
for d in ('b10','b01'):
  P,G=out[d]
  lym=P[:,ix['grp:CD3/CD19/CD56']]; gran=P[:,ix['grp:CD16']]; mono=P[:,ix['single:CD14']]
  cls=np.argmax(np.stack([lym,gran,mono],1),1)
  for j in c11:
    k=M[G,j]; g=G[k]; p=P[k,j]; y=Y[g,j]; c=cls[k]; f=B.SLIDE[g].astype(np.int64)*100000+B.FOV[g]
    uf=np.unique(f); rng=np.random.default_rng(1); fold=dict(zip(uf,rng.integers(0,5,len(uf)))); fo=np.array([fold[x] for x in f])
    q_off=np.zeros_like(p); q_aff=np.zeros_like(p)
    for kk in range(5):
        tr=fo!=kk
        for u in range(3):
            m=tr&(c==u); t=(~tr)&(c==u)
            if m.sum()<20 or t.sum()==0: q_off[t]=p[t]; q_aff[t]=p[t]; continue
            q_off[t]=p[t]-p[m].mean()+y[m].mean()
            A=np.polyfit(p[m],y[m],1); q_aff[t]=np.polyval(A,p[t])
    rows.append(dict(dir=d,t=names[j],r=np.corrcoef(p,y)[0,1],cls_offset_oracle=np.corrcoef(q_off,y)[0,1],cls_affine_oracle=np.corrcoef(q_aff,y)[0,1]))
df=pd.DataFrame(rows); print(df.round(3).to_string(index=False)); print(df.groupby('dir').mean(numeric_only=True).round(4)); print(df.mean(numeric_only=True).round(4))
df.round(4).to_csv('a7_classoffset.csv',index=False)
