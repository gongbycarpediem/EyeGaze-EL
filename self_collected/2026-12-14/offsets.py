import numpy as np
d=np.load('inputs.npz');i=d['I'];y=d['Y'];m=y[(i>=28)&(i<32)].mean(0)
print(m,np.linalg.norm(y[i>=32]-m,axis=1).mean())
for name in ['original','adapt','masked','masked_adapt']:
 import os
 if not os.path.exists(name+'_prediction.csv'):continue
 p=np.loadtxt(name+'_prediction.csv',delimiter=',',skiprows=1)[:,4:]
 off=(y-p)[(i>=28)&(i<32)].mean(0)
 print(name,off,np.linalg.norm((y-p-off)[i>=32],axis=1).mean(),np.corrcoef(y[i>=32].T,p[i>=32].T)[:2,2:])
