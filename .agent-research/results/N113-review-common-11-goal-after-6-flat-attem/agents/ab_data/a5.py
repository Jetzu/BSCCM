from load import *
import pickle
out=pickle.load(open('ens.pkl','rb')); B=Lm.B
rows=[]
for d in ('b10','b01'):
  P,G=out[d]
  for j in c11:
    k=M[G,j]; g=G[k]; p=P[k,j]; y=Y[g,j]; s=B.SLIDE[g].astype(np.int64); f=s*100000+B.FOV[g]
    uf,inv=np.unique(f,return_inverse=True); n=np.bincount(inv)
    pm=np.bincount(inv,p)/n; ym=np.bincount(inv,y)/n
    pw=p-pm[inv]; yw=y-ym[inv]
    # between-FOV share of variance
    rows.append(dict(dir=d,t=names[j],nFOV=len(uf),r=np.corrcoef(p,y)[0,1],r_within=np.corrcoef(pw,yw)[0,1],r_between_fovmeans=np.corrcoef(pm,ym)[0,1],
      share_y_between=(ym[inv].var()/y.var()),share_p_between=(pm[inv].var()/p.var()),
      r_oracleFOVlabelmean=np.corrcoef(pw+ym[inv],y)[0,1], r_oracleFOVpredmean=np.corrcoef(p,yw+pm[inv])[0,1]))
df=pd.DataFrame(rows); pd.set_option('display.width',250); print(df.round(3).to_string(index=False))
print(df.groupby('dir')[['r','r_within','r_oracleFOVlabelmean']].mean().round(4))
df.round(4).to_csv('a5_fov.csv',index=False)
