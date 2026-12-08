from load import *
import pickle
from sklearn.isotonic import IsotonicRegression
out=pickle.load(open('ens.pkl','rb')); B=Lm.B
def get(d,j):
    P,G=out[d]; k=M[G,j]; g=G[k]; return P[k,j],Y[g,j],B.SLIDE[g].astype(np.int64)*100000+B.FOV[g]
rows=[]
for d in ('b10','b01'):
  o='b01' if d=='b10' else 'b10'
  for j in c11:
    p,y,f=get(d,j); r0=np.corrcoef(p,y)[0,1]
    uf=np.unique(f); rng=np.random.default_rng(0); fold=dict(zip(uf,rng.integers(0,5,len(uf)))); fo=np.array([fold[x] for x in f])
    q=np.zeros_like(p); q3=np.zeros_like(p)
    for k in range(5):
        tr=fo!=k; ir=IsotonicRegression(out_of_bounds='clip').fit(p[tr],y[tr]); q[~tr]=ir.predict(p[~tr])
        c=np.polyfit(p[tr],y[tr],3); q3[~tr]=np.polyval(c,p[~tr])
    # transfer from the other direction's (p,y)
    p2,y2,_=get(o,j); ir=IsotonicRegression(out_of_bounds='clip').fit(p2,y2); qt=ir.predict(p)
    c=np.polyfit(p2,y2,3); qc=np.polyval(c,p)
    rows.append(dict(dir=d,t=names[j],r=r0,iso_oracleCV=np.corrcoef(q,y)[0,1],cubic_oracleCV=np.corrcoef(q3,y)[0,1],iso_xdir=np.corrcoef(qt,y)[0,1] if qt.std()>0 else np.nan,cubic_xdir=np.corrcoef(qc,y)[0,1]))
df=pd.DataFrame(rows).round(3); print(df.to_string(index=False))
g=df.groupby('dir').mean(numeric_only=True); print(g.round(4)); print(g.mean().round(4))
df.to_csv('a4_recal.csv',index=False)
