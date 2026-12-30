import os
os.environ['OMP_NUM_THREADS']='6'
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import numpy as np,pandas as pd,json,time,sys,gc
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix,log_loss,brier_score_loss
from scipy.stats import mannwhitneyu, rankdata
from scipy.special import softmax
from sklearn.model_selection import train_test_split
import joblib
P=Path('scania-data'); OUT=Path('vhi-research'); rng=np.random.default_rng(26)
COST=np.array([[0,7,8,9,10],[200,0,7,8,9],[300,200,0,7,8],[400,300,200,0,7],[500,400,300,200,0]],float)
def log(*s):print(*s,flush=True)
def cls(r): return np.select([r<=6+1e-7,r<=12+1e-7,r<=24+1e-7,r<=48+1e-7],[4,3,2,1],default=0).astype('int8')
specs=[f'Spec_{i}' for i in range(8)]
def preprocess(split):
    df=pd.read_csv(P/f'{split}_operational_readouts.csv',engine='pyarrow')
    values=list(df.columns[2:])
    a=df[values].to_numpy(dtype='float32',copy=True)
    t=df.time_step.to_numpy(dtype='float32'); v=df.vehicle_id.to_numpy()
    starts=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1]; ends=np.r_[starts[1:],len(v)]
    info=pd.read_csv(P/f'{split}_specifications.csv').set_index('vehicle_id')
    sc=info[specs].apply(lambda c:c.str.extract(r'(\d+)$',expand=False).astype(float)).astype('float32')
    ids=v[starts]; specs_arr=sc.loc[ids].to_numpy()
    if split=='train':
      info=pd.read_csv(P/'train_tte.csv').set_index('vehicle_id').loc[ids]
      et=info.length_of_study_time_step.to_numpy(); event=info.in_study_repair.to_numpy()
    else:
      labs=pd.read_csv(P/f'{split}_labels.csv').set_index('vehicle_id').loc[ids].class_label.to_numpy()
    del df; gc.collect()
    # choose at most 5 control snapshots and up to 3 per event class; all snapshot probabilities are known.
    rows=[]; Y=[]; W=[]; IDS=[]; WGT=[]; AUD=[]; E=[]; rems=[]; pref=[]
    for j,(s,e) in enumerate(zip(starts,ends)):
      if split=='train':
        rem=et[j]-t[s:e]
        if event[j]:
          yy=cls(rem); eligible=np.arange(e-s)
        else:
          yy=np.zeros(e-s,dtype='int8')
          eligible=np.flatnonzero(rem>=48-1e-6)
        if not len(eligible):continue
        # one independent representative per vehicle for descriptive analysis:
        audpos=eligible[yy[eligible]>0] if event[j] else eligible
        audit=int(rng.choice(audpos)) if len(audpos) else -1
        idx=[]; wt=[]
        for k in np.unique(yy[eligible]):
          pool=eligible[yy[eligible]==k]; n=min(len(pool),5 if k==0 else 3)
          draw=rng.choice(pool,n,replace=False)
          if audit in pool and audit not in draw: draw[0]=audit
          idx.extend(draw); wt.extend([len(pool)/len(eligible)/n]*n)
        idx=np.array(idx); wt=np.array(wt)
        rows.extend(s+idx); Y.extend(yy[idx]); W.extend(wt)
        AUD.extend(idx==audit); E.extend([event[j]]*len(idx)); rems.extend(rem[idx])
      else:
        idx=np.array([e-s-1]); rows.extend([e-1]); Y.append(labs[j]);W.append(1.);AUD.append(False);E.append(-1);rems.append(np.nan)
      IDS.extend([ids[j]]*len(idx)); pref.extend([j]*len(idx))
    rows=np.asarray(rows); pref=np.asarray(pref); result=pd.DataFrame({'vehicle_id':IDS,'label':Y,'weight':W,'audit':AUD,'event':E,'rem':rems})
    start=starts[pref]; last=a[rows]
    # rates across previous three readout intervals and full observed interval; use only history at or before snapshot
    prev=np.maximum(start,rows-3)
    dshort=(t[rows]-t[prev]); dlong=t[rows]-t[start]
    def rates(old,delta):
      with np.errstate(invalid='ignore',divide='ignore'):
        return np.where(delta[:,None]>0,(last-a[old])/delta[:,None],np.nan).astype('float32')
    recent=rates(prev,dshort); long=rates(start,dlong)
    # histogram shares and recent increment share, preserving anonymous bins and NaN.
    hs=['167','272','291','158','459','397']
    comp=[]; histnames=[]
    for group in hs:
      ix=[i for i,c in enumerate(values) if c.split('_')[0]==group]
      for mat,prefix in [(last,'share'),(recent,'rshare')]:
        ar=mat[:,ix]
        # proportion only if nonnegative and finite: negative differences can be resets or noise
        den=np.sum(ar,axis=1)
        with np.errstate(divide='ignore',invalid='ignore'):
          ratio=np.where((den>0)[:,None] & (np.min(ar,axis=1)>=0)[:,None],ar/den[:,None],np.nan)
        comp.append(ratio.astype('float32'));histnames.extend([prefix+'_'+values[i] for i in ix])
    base=np.column_stack([t[rows],specs_arr[pref]]).astype('float32')
    # absolute last reading + features from data availability and temporal changes
    other=np.column_stack([rows-start+1,dlong,dshort,t[rows]-t[np.maximum(start,rows-1)]]).astype('float32')
    allx=np.column_stack([base,last,other,recent,long,*comp]).astype('float32')
    names=['time_step']+specs+['raw_'+x for x in values]+['readout_count','observed_span','short_span','last_gap']+['rate_'+x for x in values]+['longrate_'+x for x in values]+histnames
    del a,last,comp,recent,long,base;gc.collect()
    result['time_step']=t[rows]
    log(split,allx.shape,'label counts',np.bincount(Y,minlength=5),'weighted',np.bincount(Y,weights=W,minlength=5),'vehicles',result.vehicle_id.nunique(),'events',result.query('event==1').vehicle_id.nunique())
    np.save(OUT/f'{split}_features.npy',allx)
    result.to_parquet(OUT/f'{split}_meta.parquet',index=False)
    (OUT/'features.json').write_text(json.dumps(names))
    return allx,result,names
def load(split):
    if not (OUT/f'{split}_features.npy').exists(): return preprocess(split)
    return np.load(OUT/f'{split}_features.npy'),pd.read_parquet(OUT/f'{split}_meta.parquet'),json.loads((OUT/'features.json').read_text())
def aucstrat(x,y,age):
    # age-stratified concordance; compare within 20-unit time windows. Each vehicle represented once.
    count=0.; score=0.; strata=0
    valid=np.isfinite(x)
    for b in np.unique(np.floor(age[valid]/20)):
      m=valid&(np.floor(age/20)==b)
      n1=int(y[m].sum());n0=int(m.sum()-n1)
      if n1<5 or n0<5:continue
      u=mannwhitneyu(x[m&y],x[m&~y],method='asymptotic').statistic
      count+=n1*n0;score+=u;strata+=1
    return (float(score/count) if count else None,int(valid.sum()),strata)
def audit(X,m,names):
    # independent event/non-event representative, age adjustment; no test data involved.
    mask=m.audit.to_numpy()
    A=X[mask];mm=m.loc[mask].reset_index(drop=True); y=mm.label.to_numpy()>0;age=mm.time_step.to_numpy()
    log('audit population',len(mm),int(y.sum()),'age median near/control',np.median(age[y]),np.median(age[~y]))
    rows=[]
    for f in range(9,114):
      name=names[f][4:]
      r=names.index('rate_'+name);l=names.index('longrate_'+name)
      raw=aucstrat(A[:,f],y,age); rr=aucstrat(A[:,r],y,age);lr=aucstrat(A[:,l],y,age)
      rows.append(dict(parameter=name,raw_auc=raw[0],short_rate_auc=rr[0],long_rate_auc=lr[0],raw_n=raw[1],short_rate_n=rr[1],long_rate_n=lr[1],raw_median_event=float(np.nanmedian(A[y,f])),raw_median_control=float(np.nanmedian(A[~y,f])),short_rate_median_event=float(np.nanmedian(A[y,r])),short_rate_median_control=float(np.nanmedian(A[~y,r]))))
    table=pd.DataFrame(rows)
    table['largest_deviation']=table[['raw_auc','short_rate_auc','long_rate_auc']].sub(.5).abs().max(axis=1)
    table=table.sort_values('largest_deviation',ascending=False)
    table.to_csv(OUT/'numeric_audit.csv',index=False)
    log('TOP adjusted association',table.head(15).to_string(index=False))
    cat=[]
    for i,sp in enumerate(specs,1):
      for val in np.unique(A[:,i]):
        mask=A[:,i]==val
        a=aucstrat(mask.astype(float),y,age)
        cat.append(dict(specification=sp,category=int(val),near_event_count=int((mask&y).sum()),control_count=int((mask&~y).sum()),age_adjusted_auc=a[0]))
    pd.DataFrame(cat).to_csv(OUT/'specification_audit.csv',index=False)
    log('AUDIT completed')
def predict(p,scale=1):
    # scale increases the penalty of underprediction, applied to cost decision, not probability.
    cost=COST.copy()
    cost[np.tril_indices(5,-1)]*=scale
    return (p@cost).argmin(axis=1)
def metrics(y,p,decision):
    cm=confusion_matrix(y,decision,labels=np.arange(5)); tp=int(((y>0)&(decision>0)).sum()); alerts=int((decision>0).sum()); near=int((y>0).sum())
    return {'accuracy':float(np.mean(y==decision)),'cost':int((cm*COST).sum()),'alerts':alerts,'true_alerts':tp,'false_alerts':alerts-tp,'missed':near-tp,'recall':tp/near,'precision':tp/alerts if alerts else 0.,'urgent_recall':float(np.mean(decision[y==4]>0)),'urgent_priority_recall':float(np.mean(decision[y==4]==4)),'average_precision':float(average_precision_score(y>0,p[:,1:].sum(axis=1))),'roc_auc':float(roc_auc_score(y>0,p[:,1:].sum(axis=1))),'brier_binary':float(brier_score_loss(y>0,p[:,1:].sum(axis=1))),'confusion':cm.tolist(),'avg_risk':float(p[:,1:].sum(axis=1).mean())}
def cost_threshold(y,p):
    options=np.geomspace(.08,8,41)
    return min(options,key=lambda s:((COST[y,predict(p,s)]).sum(),abs(np.log(s))))
def main():
    X,m,names=load('train'); audit(X,m,names)
    V,vm,_=load('validation'); T,tm,_=load('test')
    # training rows are weighted to approximate selecting a single random eligible snapshot per vehicle.
    # boost rare class learning a little but avoid inverse prevalence distortion: sqrt frequency boost with analytical prior reversal.
    w=m.weight.to_numpy();w=w/w.mean(); y=m.label.to_numpy(); vy=vm.label.to_numpy();ty=tm.label.to_numpy()
    # authoritative validation determines scale and selection. No test predictions until all models trained+fixed.
    sets={'age_and_spec':list(range(9)),'latest_readout':list(range(114)), 'history':list(range(len(names)))}
    results={'data':{'training_rows':len(m),'training_vehicles':m.vehicle_id.nunique(),'training_class_counts':np.bincount(y,minlength=5).tolist(),'training_weighted_class_prior':(np.bincount(y,weights=w,minlength=5)/w.sum()).tolist()},'validation':{},'test':{}}
    preds={}; vp={}
    for name,ix in sets.items():
      log('FIT',name,len(ix),'features',time.strftime('%H:%M:%S'))
      start=time.time()
      mdl=HistGradientBoostingClassifier(max_iter=70 if name=='history' else 85,max_leaf_nodes=15,max_bins=127,learning_rate=.12,l2_regularization=2.,min_samples_leaf=35,early_stopping=False,random_state=26,categorical_features=[False]+[True]*8+[False]*(len(ix)-9))
      mdl.fit(X[:,ix],y,sample_weight=w)
      p=mdl.predict_proba(V[:,ix]); scale=cost_threshold(vy,p);d=predict(p,scale)
      met=metrics(vy,p,d);met['cost_scale']=float(scale);met['features']=len(ix);met['train_seconds']=time.time()-start
      results['validation'][name]=met
      log('VALIDATION',name,json.dumps(met))
      joblib.dump({'model':mdl,'indices':ix,'features':[names[i] for i in ix],'cost_scale':float(scale)},OUT/f'{name}.joblib',compress=3)
      vp[name]=p
      (OUT/'results_partial.json').write_text(json.dumps(results,indent=2))
    winner=min(results['validation'],key=lambda n:results['validation'][n]['cost']); results['winner']=winner
    log('FROZEN selected model by validation cost:',winner)
    # test once post-selection; report all pre-specified comparators for transparency, no test tuning.
    for name,ix in sets.items():
      obj=joblib.load(OUT/f'{name}.joblib');p=obj['model'].predict_proba(T[:,ix]);d=predict(p,obj['cost_scale']); met=metrics(ty,p,d)
      results['test'][name]=met; preds[name]=p
      log('TEST',name,json.dumps(met))
    p=preds[winner];d=predict(p,results['validation'][winner]['cost_scale'])
    pd.DataFrame({'vehicle_id':tm.vehicle_id,'actual_class':ty,'predicted_action':d,'risk_48':p[:,1:].sum(axis=1),'risk_24':p[:,2:].sum(axis=1),'risk_12':p[:,3:].sum(axis=1),'risk_6':p[:,4],**{f'p_class_{i}':p[:,i] for i in range(5)}}).to_csv(OUT/'test_predictions.csv',index=False)
    # PERMUTATION on validation only, rank grouped raw, rate, longrate, share, rshare per signal.
    mdl=joblib.load(OUT/f'{winner}.joblib')['model']; ix=sets[winner]; vv=V[:,ix].copy()
    base=average_precision_score(vy>0,vp[winner][:,1:].sum(axis=1)); basecost=results['validation'][winner]['cost']
    perm=[]
    groups=sorted(set(c.split('_')[1] for c in names if c.startswith('raw_')))
    grouping={g:[j for j,feature in enumerate([names[i] for i in ix]) if feature.split('_')[0] in ['raw','rate','longrate','share','rshare'] and feature.split('_')[1]==g] for g in groups}
    grouping['specifications']=list(range(1,9));grouping['age']=[0]
    if winner=='history':grouping['sampling_history']=[114,115,116,117]
    for g,indices in grouping.items():
      if not indices:continue
      vals=[]
      for rep in range(3):
        order=rng.permutation(len(vv)); altered=vv.copy();altered[:,indices]=vv[order][:,indices]
        pp=mdl.predict_proba(altered); vals.append(float(base-average_precision_score(vy>0,pp[:,1:].sum(axis=1))))
      perm.append({'group':g,'n_features':len(indices),'validation_ap_drop_mean':float(np.mean(vals)),'min':float(np.min(vals)),'max':float(np.max(vals))})
    results['validation_group_permutation']=sorted(perm,key=lambda a:-a['validation_ap_drop_mean'])
    (OUT/'results.json').write_text(json.dumps(results,indent=2));log('DONE',json.dumps(results['validation_group_permutation']))
if __name__=='__main__':main()
