export const priorities=['Без попередження','Спостереження','Перевірити','Високий пріоритет','Термінова перевірка'];
export const labels=['Ремонт у заданому періоді не зафіксовано','24–48 умовних од. часу','12–24 умовних од. часу','6–12 умовних од. часу','0–6 умовних од. часу'];
export const colors=['#8ca0ad','#3b82b3','#b68b30','#db7944','#c94b56'];
export const risk=(p,k=1)=>p.slice(k).reduce((a,b)=>a+b,0);
const f=Math.fround;
export function features(data,spec,meta,i=data.length/(meta.parameters.length+1)-1){
 const n=meta.parameters.length,w=n+1,o=i*w,prev=Math.max(0,i-3)*w,last=Math.max(0,i-1)*w,t=data[o],ds=f(t-data[prev]),dl=f(t-data[0]);
 const raw=Array.from(data.subarray(o+1,o+w)), short=raw.map((v,j)=>ds>0?f(f(v-data[prev+j+1])/ds):NaN),long=raw.map((v,j)=>dl>0?f(f(v-data[j+1])/dl):NaN);
 const out=[t,...spec,...raw,i+1,dl,ds,f(t-data[last]),...short,...long];
 for(const g of meta.groups){const indices=meta.parameters.map((x,j)=>x.split('_')[0]===g?j:-1).filter(j=>j>=0); for(const arr of [raw,short]){
 const values=indices.map(j=>arr[j]); const sum=f(values.reduce((a,b)=>a+b,0));out.push(...values.map(v=>sum>0&&values.every(x=>x>=0&&Number.isFinite(x))?f(v/sum):NaN));
 }}
 return out;
}
export function predict(x,m){
 const a=[...m.categories.map((c,i)=>{const ix=c.indexOf(x[i+1]);return ix<0?NaN:ix}),x[0],...x.slice(9)];const score=[...m.baseline];
 for(const trees of m.trees) for(let k=0;k<trees.length;k++){let nodes=trees[k],n=nodes[0];while(n.length>1){const [j,l,r,miss,split]=n,v=a[j];let left=Number.isNaN(v)?miss:Array.isArray(split)?split.includes(v):v<=split;n=nodes[left?l:r]}score[k]+=n[0]}
 const max=Math.max(...score),p=score.map(s=>Math.exp(s-max)),sum=p.reduce((a,b)=>a+b,0);return p.map(s=>s/sum)
}
export function action(p,meta){const costs=Array.from({length:5},(_,j)=>p.reduce((s,v,i)=>s+v*meta.costMatrix[i][j]*(i>j?meta.costScale:1),0));return costs.indexOf(Math.min(...costs))}
export function score(data,spec,meta,model,i){const p=predict(features(data,spec,meta,i),model);return {p,priority:action(p,meta),risk:risk(p)}}
export async function history(entry,meta,cache,base='./data/'){
 const chunk=entry[1];if(!cache.has(chunk)){const promise=(async()=>{const r=await fetch(base+'chunks/'+meta.chunks[chunk].file);if(!r.ok)throw Error('Не вдалося завантажити історію.');const stream=r.body.pipeThrough(new DecompressionStream('gzip'));return new Float32Array(await new Response(stream).arrayBuffer())})();cache.set(chunk,promise);promise.catch(()=>cache.delete(chunk))}const mat=await cache.get(chunk),w=meta.parameters.length+1;return mat.subarray(entry[2]*w,(entry[2]+entry[3])*w)
}
export function parseCSV(text){const out=[];let row=[],v='',q=false;for(let i=0;i<text.length;i++){const c=text[i];if(q){if(c==='"'&&text[i+1]==='"'){v+='"';i++}else if(c==='"')q=false;else v+=c}else if(c==='"')q=true;else if(c===','){row.push(v);v=''}else if(c==='\n'){row.push(v.replace(/\r$/,''));if(row.some(x=>x!==''))out.push(row);row=[];v=''}else v+=c}if(q)throw Error('Незакриті лапки у CSV.');if(row.length||v){row.push(v.replace(/\r$/,''));out.push(row)}if(out.length)out[0][0]=out[0][0].replace(/^\uFEFF/,'');return out}
function schema(rows,required,name){if(rows.length<2)throw Error(name+' — файл порожній.');const header=rows[0].map(s=>s.trim());if(new Set(header).size!==header.length)throw Error(name+' — дублікати стовпців.');const indices=required.map(k=>header.indexOf(k));if(indices.some(i=>i<0))throw Error(name+' — відсутні стовпці: '+required.filter((_,j)=>indices[j]<0).join(', '));return rows.slice(1).map((r,i)=>{if(r.length!==header.length)throw Error(name+' — рядок '+(i+2)+' має неправильну кількість комірок.');return indices.map(j=>r[j].trim())})}
export function parseUpload(readouts,specs,meta,model){const rr=schema(parseCSV(readouts),['vehicle_id','time_step',...meta.parameters],'Вимірювання'),ss=schema(parseCSV(specs),['vehicle_id',...meta.specifications],'Характеристики');if(rr.length>20000||ss.length>2000)throw Error('Ліміт: 20 000 вимірювань і 2 000 авто за один аналіз.');const sp=new Map(),groups=new Map();for(const [id,...a] of ss){if(!id||sp.has(id))throw Error('Повторюваний або порожній ID характеристик.');const vals=a.map((v,i)=>{if(!v)return NaN;const m=v.match(/^Cat(\d+)$/i);const n=m?Number(m[1]):Number(v);if(!Number.isInteger(n)||!model.categories[i].includes(n))throw Error('Невідома характеристика '+v+' для '+id);return n});sp.set(id,vals)}
 const asNum=(v)=>v===''||/^(nan|na|null)$/i.test(v)?NaN:(Number.isFinite(Number(v))?Number(v):NaN);
 for(const [id,ts,...a] of rr){if(!sp.has(id))throw Error('Відсутні характеристики для '+id);let t=asNum(ts);if(!Number.isFinite(t)||t<0)throw Error('Некоректний час для '+id);const vals=a.map(v=>{const n=asNum(v);if(Number.isNaN(n)&&v!==''&&!/^(nan|na|null)$/i.test(v))throw Error('Некоректне числове вимірювання для '+id);if(Number.isFinite(n)&&!Number.isFinite(f(n)))throw Error('Значення вимірювання поза діапазоном.');return n});if(!groups.has(id))groups.set(id,[]);groups.get(id).push([t,...vals])}
 return [...groups].map(([id,rows])=>{rows.sort((a,b)=>a[0]-b[0]);if(rows.some((r,i)=>i&&f(r[0])<=f(rows[i-1][0])))throw Error('Повторюваний час вимірювання: '+id);return {id,data:new Float32Array(rows.flat()),spec:sp.get(id),count:rows.length}})
}
