"""Build browser assets from the public test set and the recovered fitted model."""
import argparse, json, gzip, shutil
from pathlib import Path
import joblib, pandas as pd, numpy as np
P=Path(__file__).resolve().parents[1]; R=P/'research'; D=P/'data'
parser=argparse.ArgumentParser();parser.add_argument('source',type=Path); args=parser.parse_args(); S=args.source
obj=joblib.load(R/'benchmark_history.joblib'); m=obj['model']; names=obj['features']
specs=[f'Spec_{i}' for i in range(8)]
pnames=[n[4:] for n in names if n.startswith('raw_')]
enc=m._preprocessor.transformers_[0][1]
cats=[c.tolist() for c in enc.categories_]; trees=[]
for row in m._predictors:
    out=[]
    for tree in row:
        nodes=[]
        for n in tree.nodes:
            if n['is_leaf']: nodes.append([float(n['value'])]);continue
            idx=int(n['feature_idx']); left=int(n['left']);right=int(n['right']);miss=int(n['missing_go_to_left'])
            if n['is_categorical']:
                bits=tree.raw_left_cat_bitsets[int(n['bitset_idx'])]
                members=[i for i in range(len(cats[idx])) if (int(bits[i//32])>>(i%32))&1]
                nodes.append([idx,left,right,miss,members])
            else: nodes.append([idx,left,right,miss,float(n['num_threshold'])])
        out.append(nodes)
    trees.append(out)
model={'features':names,'categories':cats,'baseline':m._baseline_prediction.ravel().tolist(),'trees':trees,'scale':obj['cost_scale']}
(D/'model.json').write_text(json.dumps(model,separators=(',',':')))
print('Exported model',len(names),len(trees),flush=True)
df=pd.read_csv(S/'test_operational_readouts.csv',engine='pyarrow')
assert list(df.columns[2:])==pnames
sc0=pd.read_csv(S/'test_specifications.csv')
sc=sc0.set_index('vehicle_id')[specs].apply(lambda c:c.str.extract(r'(\d+)$',expand=False).astype(float))
pred=pd.read_csv(R/'selected_test_predictions.csv').set_index('vehicle_id')
assert len(df)==198140 and len(pred)==5045
df=df.sort_values(['vehicle_id','time_step'],kind='stable')
entries=[]; chunk=[]; nrow=0; ix=0; chunk_meta=[]
def flush():
    global chunk,nrow,ix
    mat=np.concatenate(chunk).astype('<f4',copy=False)
    name=f'part-{ix:02d}.bin.gz'
    with gzip.open(D/'chunks'/name,'wb',compresslevel=5) as f: f.write(mat.tobytes())
    chunk_meta.append({'file':name,'rows':len(mat)})
    chunk=[];nrow=0;ix+=1
for vid, grp in df.groupby('vehicle_id',sort=True):
    assert vid in pred.index
    mat=grp[['time_step']+pnames].to_numpy(dtype='float32',copy=True)
    if len(chunk)>=200:flush()
    s=sc.loc[vid].tolist(); pr=pred.loc[vid]
    entries.append([int(vid),ix,nrow,len(mat),float(mat[0,0]),float(mat[-1,0]),s,[float(pr[f'score_class_{i}']) for i in range(5)],int(pr.recommended_priority),int(pr.actual_class)])
    chunk.append(mat); nrow+=len(mat)
if chunk:flush()
(D/'vehicles.json').write_text(json.dumps(entries,separators=(',',':')))
r=json.loads((R/'complete_results.json').read_text())
meta={'parameters':pnames,'specifications':specs,'groups':['167','272','291','158','459','397'],'costMatrix':[[0,7,8,9,10],[200,0,7,8,9],[300,200,0,7,8],[400,300,200,0,7],[500,400,300,200,0]],'costScale':obj['cost_scale'],'stats':r['test']['benchmark_history'],'baselineCost':56100,'features':len(names),'vehicles':len(entries),'readouts':len(df),'chunks':chunk_meta,'groupImportance':r['selected_group_permutation'],'quintiles':r['selected_risk_quintiles'],'bootstrap':r['selected_bootstrap_95']}
(D/'meta.json').write_text(json.dumps(meta,separators=(',',':')))
# Real examples: one observed event and one control vehicle, selected only for illustration.
ids=[next(x[0] for x in entries if x[-1]==4), next(x[0] for x in entries if x[-1]==0)]
df[df.vehicle_id.isin(ids)].to_csv(P/'samples/operational_readouts.csv',index=False)
sc0[sc0.vehicle_id.isin(ids)].to_csv(P/'samples/specifications.csv',index=False)
print('Done',len(entries),len(df),len(chunk_meta),flush=True)
