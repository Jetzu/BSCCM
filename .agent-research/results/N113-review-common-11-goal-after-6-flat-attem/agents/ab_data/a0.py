from load import *
import pickle
out={}
for d in ('b10','b01'):
    P,G=ens(d); out[d]=(P,G)
pickle.dump(out,open('/tmp/n113_ab/ens.pkl','wb'))
B=Lm.B; print([a for a in dir(B) if not a.startswith('_')][:40])
print(names)
