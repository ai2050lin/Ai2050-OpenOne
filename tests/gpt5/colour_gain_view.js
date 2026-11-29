const selections=/*UNITS*/, coefficients=/*COEFF*/;
const mode=el('gainField'),budget=el('budget'),gainText=el('gainValues'),membership=el('membership');
function forecastValues(j){
 const field=mode.value,c=coefficients[field];
 const delta=k=>field==='residual'?residual(k,j):arr[k+1][j]-arr[k][j];
 const t=delta(0),o=c.own*(delta(2)+delta(4))/2,p=c.peer*(delta(6)+delta(8))/2;
 return [t,o,p,(t-p)**2-(t-o)**2]
}
const baseDraw=draw;
draw=function(){
 baseDraw();
 gainText.textContent=membership.textContent='无';
 if(!current?.is_held||!arr)return;
 const group=selections[mode.value].slice(0,Number(budget.value)),chosen=new Set(group);
 const j=unit.valueAsNumber;
 if(Number.isInteger(j)&&j>=0&&j<17408){
   gainText.textContent=forecastValues(j).join(' / ');
   membership.textContent=chosen.has(j)?'入选，发现排名 '+(group.indexOf(j)+1):'在本预算的其余单元中';
 }
 el('axes').textContent='单元编号 × 同物对预测误差（预测减实测） × 逐单元平方误差收益。后两轴分别按本题 asinh 缩放。橙紫为负收益，青色为正收益，金圈标出冻结名单。';
 ctx.clearRect(0,0,980,340);points=[];
 const ys=new Float64Array(17408),zs=new Float64Array(17408);let ymax=1e-12,zmax=1e-12;
 for(let i=0;i<17408;i++){const [t,o,p,b]=forecastValues(i);ys[i]=Math.asinh(o-t);zs[i]=Math.asinh(b);
   ymax=Math.max(ymax,Math.abs(ys[i]));zmax=Math.max(zmax,Math.abs(zs[i]))}
 for(let i=0;i<17408;i++){const x=i/8703.5-1,y=ys[i]/ymax,z=zs[i]/zmax;
   const px=490+330*(x*Math.cos(angle)+z*Math.sin(angle)),py=170-130*(y*Math.cos(tilt)-(-x*Math.sin(angle)+z*Math.cos(angle))*Math.sin(tilt));
   points.push([px,py]);ctx.fillStyle=z<0?'#bd8e96':'#77c3c4';ctx.fillRect(px,py,1.4,1.4)}
 ctx.strokeStyle='#e9b56b';for(const i of chosen){ctx.beginPath();ctx.arc(...points[i],2.8,0,2*Math.PI);ctx.stroke()}
 if(points[j]){ctx.strokeStyle='#fff';ctx.beginPath();ctx.arc(...points[j],6,0,2*Math.PI);ctx.stroke()}
};
mode.onchange=budget.onchange=method.onchange=unit.oninput=draw;
