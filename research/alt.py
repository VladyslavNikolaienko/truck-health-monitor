from benchmark_study import *
# Other model family: binary risk and separately the distribution of horizon given event.
X,m,names=load('train')
V=np.load('vhi-research/validation_features.npy'); vm=pd.read_parquet('vhi-research/validation_meta.parquet')
y=m.label.to_numpy();w=m.weight.to_numpy();w=w/w.mean();vy=vm.label.to_numpy()
results={}; models={}
# keep variants fixed at start, validation cost used to choose operating threshold.
variants=[('benchmark_latest',list(range(114)),'multi'),('benchmark_history',list(range(len(names))),'multi'),('benchmark_twostage',list(range(len(names))),'two')]
for name,ix,kind in variants:
 log('FIT ALT',name)
 start=time.time()
 def model(n_iter):
  return HistGradientBoostingClassifier(max_iter=n_iter,max_leaf_nodes=15,max_bins=127,learning_rate=.12,l2_regularization=2.,min_samples_leaf=35,early_stopping=False,random_state=26,categorical_features=[False]+[True]*8+[False]*(len(ix)-9))
 if kind=='multi':
  mdl=model(80);mdl.fit(X[:,ix],y,sample_weight=w);p=mdl.predict_proba(V[:,ix]);obj={'model':mdl,'kind':kind}
 else:
  mdl=model(120); mdl.fit(X[:,ix],y>0,sample_weight=w);event=y>0
  sub=model(75);sub.fit(X[event][:,ix],y[event],sample_weight=w[event]/w[event].mean())
  risk=mdl.predict_proba(V[:,ix])[:,1];conditional=sub.predict_proba(V[:,ix]);p=np.column_stack([1-risk,risk[:,None]*conditional]);obj={'model':mdl,'conditional':sub,'kind':kind}
 scale=cost_threshold(vy,p);d=predict(p,scale);met=metrics(vy,p,d);met['cost_scale']=float(scale);met['train_seconds']=time.time()-start;met['features']=len(ix);results[name]=met
 joblib.dump({**obj,'indices':ix,'features':[names[i] for i in ix],'cost_scale':float(scale)},OUT/f'{name}.joblib',compress=3)
 np.save(OUT/f'{name}_validation_probs.npy',p)
 log('ALT VALIDATION',name,json.dumps(met))
 (OUT/'validation_results.json').write_text(json.dumps(results,indent=2))
log('ALT VALIDATION FINISHED')
