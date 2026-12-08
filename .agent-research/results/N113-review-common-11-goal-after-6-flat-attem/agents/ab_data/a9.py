from load import *
import pickle
out=pickle.load(open('ens.pkl','rb')); B=Lm.B
T=np.load('/hnvme/workspace/v181bb10-bsccm/targets_v5cx_v10.npz',allow_pickle=True); C=T['censored']; print(C.shape,C.dtype)
for d in ('b10','b01'):
  P,G=out[d]; s=''
  for j in c11:
    k=M[G,j]; g=G[k]; p=P[k,j]; y=Y[g,j]; c=C[g,j].astype(bool)
    rn=np.corrcoef(p[~c],y[~c])[0,1] if (~c).sum()>30 else np.nan
    s+=f'\n {d} {names[j]:20s} cens_frac_test {c.mean():.3f} r_all {np.corrcoef(p,y)[0,1]:.3f} r_noncens {rn:.3f} mean_p cens {p[c].mean() if c.any() else np.nan:.2f} noncens-low(y<q50) {p[~c][y[~c]<np.median(y[~c])].mean():.2f}'
  print(s)
