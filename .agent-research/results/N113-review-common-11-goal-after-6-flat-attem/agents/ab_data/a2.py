from load import *
B=Lm.B
idx=pd.read_parquet('/hnvme/workspace/v181bb10-bsccm/bsccm_index.parquet')
T=np.load('/hnvme/workspace/v181bb10-bsccm/targets_v5cx_v10.npz',allow_pickle=True)
print(T.files)
sp=T['split']; b=T['batch']
df=pd.DataFrame(dict(slide=B.SLIDE,batch=b,split=sp,ab=idx.antibodies.values,rep=idx.slide_replicate.values))
for j in range(12): df[names[j][:9]]=M[:,j]
g=df.groupby(['batch','slide','ab','rep']).agg(n=('split','size'),s0=('split',lambda x:(x==0).sum()),s1=('split',lambda x:(x==1).sum()),s2=('split',lambda x:(x==2).sum()),**{names[j][:9]:(names[j][:9],'sum') for j in range(12)})
pd.set_option('display.width',300); print(g.to_string())
