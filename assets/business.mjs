// Scenario arithmetic, not a prediction for an external fleet.
export function fleetScenario(fleet,checks,cost,prefix){
 const N=prefix.length-1, total=prefix[N];
 if(!Number.isInteger(fleet)||fleet<1||fleet>100000||!Number.isInteger(checks)||checks<1||checks>fleet||!Number.isFinite(cost)||cost<0||cost>100000)return null;
 const n=Math.max(1,Math.min(N,Math.round(N*checks/fleet))),hit=prefix[n];
 const modelYield=checks*hit/n,randomYield=checks*total/N,spend=checks*cost;
 return {fleet,checks,cost,N,total,n,hit,share:checks/fleet,historicalShare:n/N,modelYield,randomYield,spend,
  modelPer100:100*hit/n,randomPer100:100*total/N,lift:total?hit/n/(total/N):null,
  modelCost:modelYield>0?spend/modelYield:null,randomCost:randomYield>0?spend/randomYield:null};
}
