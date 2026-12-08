from load import *
B=Lm.B
T=np.load('/hnvme/workspace/v181bb10-bsccm/targets_v5cx_v10.npz',allow_pickle=True)
Mk=T['mask']; c3=T['cls3']; c10=T['cls10']; hr=T['hist_row']
has=Mk.any(1)|(c3>=0)
print('cls3 names',T['cls3_names'], 'slide_names',T['slide_names'])
for s in np.unique(B.SLIDE):
    q=B.SLIDE==s
    print(s, 'n',q.sum(),'has',has[q].sum(),'masks',Mk[q].sum(0).tolist(),'c3>=0',(c3[q]>=0).sum(),'c10>=0',(c10[q]>=0).sum(), 'hist',(hr[q]>=0).sum())
# label distribution per target per source slide vs test slide (raw Y stats of single markers)
for j in c11[:8]:
    out=[]
    for s in np.unique(B.SLIDE):
        q=(B.SLIDE==s)&Mk[:,j]
        if q.sum(): out.append((int(s),int(q.sum()),round(float(Y[q,j].mean()),2),round(float(Y[q,j].std()),2),round(float(np.quantile(Y[q,j],.95)),2)))
    print(names[j],out)
