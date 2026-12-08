from load import *
import pickle
out=pickle.load(open('ens.pkl','rb')); B=Lm.B
ix={n:i for i,n in enumerate(names)}
P,G=out['b01']
for t in ('grp:CD3/CD19/CD56','grp:CD45','grp:CD16'):
    j=ix[t]; k=M[G,j]; g=G[k]; p=P[k,j]; y=Y[g,j]; s=B.SLIDE[g]
    print(t,{int(u):round(np.corrcoef(p[s==u],y[s==u])[0,1],3) for u in (13,14)},'pooled',round(np.corrcoef(p,y)[0,1],3))
# GOAL with b01 grp scored on slide 13 only vs all (descriptive)
def goal(only13):
    r={}
    for d in ('b10','b01'):
        P,G=out[d]
        for j in c11:
            k=M[G,j]; 
            if d=='b01' and only13 and names[j].startswith('grp'): k=k&(B.SLIDE[G]==13)
            r[(d,j)]=np.corrcoef(P[k,j],Y[G[k],j])[0,1]
    return np.mean(list(r.values()))
print('GOAL all',round(goal(False),4),'b01 grp on slide13 only',round(goal(True),4))
# FOV bootstrap SE per target
rng=np.random.default_rng(5); rows=[]
for d in ('b10','b01'):
  P,G=out[d]
  for j in c11:
    k=M[G,j]; g=G[k]; p=P[k,j]; y=Y[g,j]; f=B.SLIDE[g].astype(np.int64)*100000+B.FOV[g]
    uf,inv=np.unique(f,return_inverse=True); rs=[]
    for _ in range(400):
        w=np.bincount(rng.integers(0,len(uf),len(uf)),minlength=len(uf))[inv].astype(float)
        mx=(w*p).sum()/w.sum(); my=(w*y).sum()/w.sum()
        rs.append((w*(p-mx)*(y-my)).sum()/np.sqrt((w*(p-mx)**2).sum()*(w*(y-my)**2).sum()))
    rows.append((d,names[j],np.std(rs)))
df=pd.DataFrame(rows,columns=['d','t','fov_boot_se']); print(df.round(3).to_string(index=False))
