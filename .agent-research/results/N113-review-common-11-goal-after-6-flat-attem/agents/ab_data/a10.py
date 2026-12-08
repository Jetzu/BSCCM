from load import *
import pickle
from sklearn.ensemble import HistGradientBoostingRegressor as H
from sklearn.linear_model import Ridge
out=pickle.load(open('ens.pkl','rb')); B=Lm.B; ix={n:i for i,n in enumerate(names)}
oth=[ix[n] for n in ('single:CD45','single:CD123','single:CD19','single:CD56','single:CD14','single:CD16','single:HLA-DR','single:CD3','grp:CD3/CD19/CD56','grp:CD45','grp:CD16','autofl')]
rows=[]
for d in ('b10','b01'):
  P,G=out[d]
  for t in ('single:HLA-DR','single:CD19','single:CD56','single:CD123','grp:CD45'):
    j=ix[t]; k=M[G,j]; g=G[k]; Pk=P[k]; y=Y[g,j]; f=B.SLIDE[g].astype(np.int64)*100000+B.FOV[g]
    uf=np.unique(f); rng=np.random.default_rng(2); fold=dict(zip(uf,rng.integers(0,5,len(uf)))); fo=np.array([fold[x] for x in f])
    X=Pk[:,[c for c in oth]]
    q=np.zeros(len(y)); q2=np.zeros(len(y))
    for kk in range(5):
        tr=fo!=kk
        q[~tr]=H(max_iter=150,learning_rate=.06,max_depth=3).fit(X[tr],y[tr]).predict(X[~tr])
        q2[~tr]=Ridge(1.0).fit(X[tr],y[tr]).predict(X[~tr])
    rows.append(dict(dir=d,t=t,r=np.corrcoef(Pk[:,j],y)[0,1],oracle_gbm_all13=np.corrcoef(q,y)[0,1],oracle_ridge_all13=np.corrcoef(q2,y)[0,1]))
print(pd.DataFrame(rows).round(3).to_string(index=False))
