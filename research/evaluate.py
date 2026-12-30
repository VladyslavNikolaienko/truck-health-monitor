from study import *
from scipy.stats import norm
from sklearn.metrics import precision_recall_curve
r=json.loads((OUT/'results.json').read_text());alt=json.loads((OUT/'benchmark/validation_results.json').read_text())
r['validation'].update(alt);winner=min(r['validation'],key=lambda n:r['validation'][n]['cost']);r['winner_all']=winner
log('Selection frozen by validation loss (all six):',winner, {k:v['cost'] for k,v in r['validation'].items()})
vm=pd.read_parquet(OUT/'validation_meta.parquet'); V=np.load(OUT/'validation_features.npy');vy=vm.label.to_numpy()
# First access to benchmark test outcomes after selecting operating policy.
T,tm,names=load('test');y=tm.label.to_numpy()
def obj_for(name):return joblib.load((OUT/'benchmark' if name.startswith('benchmark') else OUT)/f'{name}.joblib')
def infer(obj,arr):
 a=arr[:,obj['indices']]
 if obj.get('kind')=='two':
  risk=obj['model'].predict_proba(a)[:,1]; cond=obj['conditional'].predict_proba(a)
  return np.column_stack([1-risk,risk[:,None]*cond])
 return obj['model'].predict_proba(a)
for n in r['validation']:
 obj=obj_for(n)
 p=infer(obj,T);d=predict(p,obj['cost_scale'])
 met=metrics(y,p,d)
 r['test'][n]=met
 log('TEST',n,'cost',met['cost'],'AUC',round(met['roc_auc'],3),'AP',round(met['average_precision'],3),'alerts',met['alerts'],'tp',met['true_alerts'],'missed',met['missed'],'urgent detected',met['urgent_recall'],'prec',met['precision'],'accuracy',met['accuracy'])
 if n==winner:winp=p;wind=d;winobj=obj
p=winp;d=wind; risk=p[:,1:].sum(axis=1); predicted_argmax=p.argmax(axis=1)
r['selected_exact_argmax_accuracy']=float((predicted_argmax==y).mean())
r['selected_argmax_confusion']=confusion_matrix(y,predicted_argmax,labels=np.arange(5)).tolist()
r['test_baseline']={'cost':int(COST[y,0].sum()),'accuracy':float((y==0).mean()),'event_prevalence':float((y>0).mean()),'alerts':0,'missed':int((y>0).sum())}
r['selected_rank_budget']=[]
for proportion in [.05,.1,.2,.3,.4,.5]:
 n=int(np.ceil(len(y)*proportion)); i=np.argsort(-risk,kind='stable')[:n]
 ntrue=int((y[i]>0).sum()); urg=int((y[i]==4).sum())
 r['selected_rank_budget'].append({'budget_pct':proportion*100,'vehicles':n,'true_events':ntrue,'false_alerts':n-ntrue,'recall':ntrue/(y>0).sum(),'precision':ntrue/n,'urgent_detected':urg,'urgent_recall':urg/(y==4).sum()})
# actual risk is uncalibrated; inspect quintile ranking, not re-fit test.
bounds=np.array_split(np.argsort(risk),5);r['selected_risk_quintiles']=[{'vehicles':len(i),'actual_events':int((y[i]>0).sum()),'actual_fraction':float((y[i]>0).mean()),'mean_model_score':float(risk[i].mean())} for i in bounds]
# test uncertainty intervals, vehicle level bootstrap
rd=np.random.default_rng(2601);bs=[];obs=(y>0); base=COST[y,0];actual=COST[y,d]
for k in range(650):
 i=rd.integers(0,len(y),len(y));o=obs[i];z=d[i]>0
 if o.sum()==0:continue
 bs.append([roc_auc_score(o,risk[i]),average_precision_score(o,risk[i]),(o&z).sum()/o.sum(),(o&z).sum()/max(z.sum(),1),1-actual[i].sum()/base[i].sum()])
r['selected_bootstrap_95']={k:[float(x) for x in np.quantile(np.array(bs)[:,j],[.025,.975])] for j,k in enumerate(['roc_auc','average_precision','recall','precision','cost_reduction'])}
pd.DataFrame({'vehicle_id':tm.vehicle_id,'actual_class':y,'recommended_priority':d,'most_likely_class':predicted_argmax,'risk_score_48':risk,'risk_score_24':p[:,2:].sum(axis=1),'risk_score_12':p[:,3:].sum(axis=1),'risk_score_6':p[:,4],**{f'score_class_{i}':p[:,i] for i in range(5)}}).to_csv(OUT/'selected_test_predictions.csv',index=False)
basep=infer(winobj,V); baseap=average_precision_score(vy>0,basep[:,1:].sum(axis=1)); groups={}
for i,c in enumerate(names):
 if i not in winobj['indices']:continue
 if c.startswith(('raw_','rate_','longrate_','share_','rshare_')):g=c.split('_')[1]
 elif c in specs:g='specifications'
 elif c=='time_step':g='age'
 else:g='sampling_history'
 groups.setdefault(g,[]).append(i)
perm=[]
for g,cols in groups.items():
 dr=[]
 for rep in range(4):
  w=V.copy();order=rd.permutation(len(V));w[:,cols]=V[order][:,cols];pp=infer(winobj,w);dr.append(baseap-average_precision_score(vy>0,pp[:,1:].sum(axis=1)))
 perm.append({'group':g,'n_features':len(cols),'validation_ap_drop_mean':float(np.mean(dr)),'min':float(np.min(dr)),'max':float(np.max(dr))})
r['selected_group_permutation']=sorted(perm,key=lambda a:-a['validation_ap_drop_mean'])
(OUT/'complete_results.json').write_text(json.dumps(r,indent=2))
log('SELECTED DETAIL',json.dumps({'winner':winner,'test':r['test'][winner],'ranking':r['selected_rank_budget'],'quintiles':r['selected_risk_quintiles'],'CI':r['selected_bootstrap_95'],'perm':r['selected_group_permutation']},indent=2))
