from load import *
import pickle
out=pickle.load(open('ens.pkl','rb')); B=Lm.B
ix={n:i for i,n in enumerate(names)}
for d in ('b10','b01'):
  P,G=out[d]
  # lineage proxy from the model's own predictions of OTHER targets (the eval cells' P has all 13 columns)
  lym=P[:,ix['grp:CD3/CD19/CD56']]; gran=P[:,ix['grp:CD16']]; mono=P[:,ix['single:CD14']]
  cls=np.argmax(np.stack([lym,gran,mono],1),1)   # 0 lym 1 gran 2 mono
  for t in ('single:HLA-DR','single:CD123','single:CD19','single:CD56'):
    j=ix[t]; k=M[G,j]; g=G[k]; p=P[k,j]; y=Y[g,j]; c=cls[k]
    r=np.corrcoef(p,y)[0,1]
    # class-mean-only predictor (cross-fit not needed: uses test labels = oracle) vs within-class r
    cm=np.array([p[c==u].mean() for u in range(3)])
    s=f'{d} {t} r={r:.3f} '
    for u,nm in enumerate(('lym','gran','mono')):
        q=c==u
        s+=f'| {nm} n={q.sum()} mean_y={y[q].mean():.2f} mean_p={p[q].mean():.2f} sd_y={y[q].std():.2f} sd_p={p[q].std():.2f} r_in={np.corrcoef(p[q],y[q])[0,1]:.2f} '
    # variance of y explained by class means
    ycm=np.array([y[c==u].mean() for u in range(3)])[c]
    s+=f'| R2 y~class {1-((y-ycm)**2).sum()/((y-y.mean())**2).sum():.2f}; r(p,ycm)={np.corrcoef(p,ycm)[0,1]:.2f}'
    print(s)
