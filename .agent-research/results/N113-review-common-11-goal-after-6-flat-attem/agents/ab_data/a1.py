from load import *
import pickle
out=pickle.load(open('ens.pkl','rb')); B=Lm.B
idx=pd.read_parquet('/hnvme/workspace/v181bb10-bsccm/bsccm_index.parquet'); print(idx.columns.tolist())
pd.set_option('display.width',250)
for d in ('b10','b01'):
    P,G=out[d]
    for j in c11:
        k=M[G,j]; g=G[k]; p=P[k,j]; y=Y[g,j]; s=B.SLIDE[g]; f=B.FOV[g]
        r=np.corrcoef(p,y)[0,1]
        rows=[]
        for u in np.unique(s):
            q=s==u; rr=np.corrcoef(p[q],y[q])[0,1] if q.sum()>30 else np.nan
            rows.append((int(u),str(idx.antibodies.iloc[g[q][0]]),q.sum(),p[q].mean().round(2),y[q].mean().round(2),p[q].std().round(2),y[q].std().round(2),round(rr,3)))
        # slide-demeaned both
        pd_=p.copy(); yd=y.copy()
        for u in np.unique(s):
            q=s==u; pd_[q]-=p[q].mean(); yd[q]-=y[q].mean()
        print(d,names[j],'pooled r %.3f within-slide-demeaned r %.3f  pooled-with-pred-demeaned %.3f'%(r,np.corrcoef(pd_,yd)[0,1],np.corrcoef(pd_,y)[0,1]))
        if names[j] in ('single:CD19','single:HLA-DR','single:CD56','single:CD123','grp:CD45'):
            print(pd.DataFrame(rows,columns=['slide','ab','n','mp','my','sp','sy','r']).to_string(index=False))
