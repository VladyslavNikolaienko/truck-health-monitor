import numpy as np,pandas as pd,json
from pathlib import Path
p=Path('vhi-research');m=pd.read_parquet(p/'train_meta.parquet');X=np.load(p/'train_features.npy',mmap_mode='r');names=json.loads((p/'features.json').read_text());a=pd.read_csv(p/'numeric_audit.csv')
pairs=[]
for k in [1,4]:
    pairs.append(m[(m.event==1)&(m.label==k)].sort_values('time_step').groupby('vehicle_id').tail(1).reset_index().set_index('vehicle_id'))
left,right=pairs;ids=left.index.intersection(right.index);i=left.loc[ids,'index'].to_numpy();j=right.loc[ids,'index'].to_numpy()
out=[]
for param in a.parameter:
    n=names.index('rate_'+param);x=X[i,n];y=X[j,n];mask=np.isfinite(x)&np.isfinite(y)
    if mask.sum():
        diff=np.zeros_like(x[mask]);den=np.abs(y[mask])+np.abs(x[mask]);np.divide(2*(y[mask]-x[mask]),den,out=diff,where=den>0)
        pos=(x[mask]>0)&(y[mask]>=0)
        out.append({'parameter':param,'paired_n':int(mask.sum()),'earlier_rate_median':float(np.median(x[mask])),'near_rate_median':float(np.median(y[mask])),'pct_increase':float(np.mean(y[mask]>x[mask])*100),'pct_decrease':float(np.mean(y[mask]<x[mask])*100),'median_symmetric_pct_change':float(np.median(diff)*100),'median_relative_pct_change_positive_initial':float(np.median((y[mask][pos]/x[mask][pos]-1))*100) if pos.sum() else np.nan,'positive_initial_n':int(pos.sum())})
df=pd.DataFrame(out);df.to_csv(p/'paired_rate_audit.csv',index=False);a.merge(df,on='parameter',how='left').to_csv(p/'all_105_parameters.csv',index=False)
