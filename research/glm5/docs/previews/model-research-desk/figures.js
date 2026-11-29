(() => {
  'use strict';
  const F=window.explorerSystemField,E=window.studyExcerpts,C=window.NativeReviewB23,H=window.historyReviewData;
  const cache=new Map();
  function decode(key,encoded,n){
    if(!cache.has(key)){
      const bytes=atob(encoded);
      if(bytes.length!==n*2)throw Error('BF16 长度不符 '+key);
      const values=new Float32Array(n),bits=new Uint32Array(values.buffer);
      for(let i=0;i<n;i++)bits[i]=(bytes.charCodeAt(2*i)+256*bytes.charCodeAt(2*i+1))<<16;
      cache.set(key,values);
    }
    return cache.get(key);
  }
  function hidden(layer,site){
    const [,sites,width]=F.hiddenShape,offset=(layer*sites+site)*width;
    return decode('hidden',F.hidden,F.hiddenShape.reduce((a,b)=>a*b)).subarray(offset,offset+width);
  }
  function vector(s){
    const {g,site,b,k,i}=s;
    if(g==='path'&&k==='S')return hidden(b+1,site);
    if(g==='path'&&b===36&&k==='U'){
      const [sites,width]=F.mlpShape;return decode('path-mlp',F.mlp,sites*width).subarray(site*width,(site+1)*width);
    }
    if(g==='head'&&b===26&&k==='H'&&i===36){
      const r=E.channels.find(r=>r.caseId===H.head.cases[site].id&&r.head===36);
      return decode(r.caseId,r.bits,128);
    }
    if(g==='corpus'&&b===23&&k==='U')return decode('corpus'+site,C.rows[site].bits,C.width);
    if(g==='q4'&&b===0&&k==='U')return decode('warehouse',E.q4.bits,E.models[1].width);
    return null;
  }
  const rms=v=>Math.sqrt(v.reduce((a,b)=>a+b*b,0)/v.length);
  const curves=new Map();
  function curve(site){
    if(!curves.has(site))curves.set(site,Array.from({length:41},(_,i)=>rms(hidden(i,site))));
    return curves.get(site);
  }
  function stats(v){
    let lo=Infinity,hi=-Infinity,positive=0,squares=0;
    for (const x of v){lo=Math.min(lo,x);hi=Math.max(hi,x);positive+=Number(x>0);squares+=x*x;}
    return {lo,hi,rms:Math.sqrt(squares/v.length),positive};
  }
  function coordinates(e,c){const r=c.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top];}
  function context(c){
    const {width:w,height:h}=c.getBoundingClientRect();if(w<1||h<1)return null;
    const d=Math.min(window.devicePixelRatio||1,2);
    c.width=Math.round(w*d);c.height=Math.round(h*d);const ctx=c.getContext('2d');
    ctx.setTransform(d,0,0,d,0,0);return {ctx,w,h};
  }
  function linePlot(c,arrays,at,options){
    const canvas=context(c);if(!canvas)return;
    const {ctx,w,h}=canvas,L=54,R=22,T=23,B=30,cw=w-L-R,ch=h-T-B;
    const min=Math.min(0,...arrays.flat()),max=Math.max(...arrays.flat(),.001);
    const raw=(max-min)/4,power=Math.pow(10,Math.floor(Math.log10(raw)));
    const step=[1,2,2.5,5,10].map(x=>x*power).find(x=>x>=raw);
    const low=Math.floor(min/step)*step,high=Math.ceil(max/step)*step;
    const n=arrays[0].length,x=i=>L+cw*i/(n-1),y=v=>T+ch*(high-v)/(high-low);
    ctx.font='12px Consolas, monospace';ctx.textAlign='right';ctx.textBaseline='middle';
    for(let v=low;v<=high+step/10;v+=step){
      ctx.fillStyle='#52677c';ctx.fillText(String(+v.toPrecision(3)),L-9,y(v));
      if(options.grid){ctx.strokeStyle='#dce4e8';ctx.beginPath();ctx.moveTo(L,y(v));ctx.lineTo(w-R,y(v));ctx.stroke();}
    }
    ctx.textBaseline='top';ctx.textAlign='center';ctx.fillStyle='#52677c';
    for(const j of [0,Math.round((n-1)/4),Math.round((n-1)/2),Math.round((n-1)*.75),n-1])ctx.fillText(String(j),x(j),h-B+9);
    const trace=a=>{ctx.beginPath();a.forEach((v,i)=>i?ctx.lineTo(x(i),y(v)):ctx.moveTo(x(i),y(v)));};
    trace(arrays[0]);ctx.lineTo(x(n-1),h-B);ctx.lineTo(L,h-B);ctx.closePath();
    const gradient=ctx.createLinearGradient(0,T,0,h-B);gradient.addColorStop(0,'rgba(64,91,212,.23)');gradient.addColorStop(1,'rgba(64,91,212,.015)');
    ctx.fillStyle=gradient;ctx.fill();
    if(arrays[1]){ctx.strokeStyle='#158078';ctx.lineWidth=2;ctx.setLineDash([6,4]);trace(arrays[1]);ctx.stroke();}
    ctx.setLineDash([]);ctx.strokeStyle='#3c54c0';ctx.lineWidth=2.8;ctx.lineJoin='round';trace(arrays[0]);ctx.stroke();
    ctx.setLineDash([2,4]);ctx.strokeStyle='#8497ab';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x(at),T);ctx.lineTo(x(at),h-B);ctx.stroke();
    ctx.setLineDash([]);ctx.beginPath();ctx.arc(x(at),y(arrays[0][at]),4.5,0,2*Math.PI);ctx.fillStyle='#4056ce';ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.stroke();
    c._pick=e=>Math.max(0,Math.min(n-1,Math.round((coordinates(e,c)[0]-L)/cw*(n-1))));
  }
  function heat(c,v,index,enhance){
    const canvas=context(c);if(!canvas)return;
    const {ctx,w,h}=canvas;
    const cols=v.length===128?16:v.length>10000?256:128,rows=Math.ceil(v.length/cols);
    const image=document.createElement('canvas');image.width=cols;image.height=rows;
    const raster=image.getContext('2d'),data=raster.createImageData(cols,rows),statsV=stats(v);
    const limit=Math.max(-statsV.lo,statsV.hi)||1;
    v.forEach((a,i)=>{
      const t=enhance?Math.asinh(Math.abs(a)/limit*30)/Math.asinh(30):Math.abs(a)/limit;
      const end=a<0?[194,87,49]:[54,67,162],base=[246,247,249];
      for(let j=0;j<3;j++)data.data[4*i+j]=Math.round(base[j]+(end[j]-base[j])*t);
      data.data[4*i+3]=255;
    });
    raster.putImageData(data,0,0);ctx.imageSmoothingEnabled=false;ctx.drawImage(image,0,0,w,h);
    const x=index%cols*w/cols,y=Math.floor(index/cols)*h/rows;
    ctx.strokeStyle='#142238';ctx.lineWidth=2;ctx.strokeRect(x,y,Math.max(2,w/cols),Math.max(2,h/rows));
    c._pick=e=>{const [x,y]=coordinates(e,c);return Math.min(v.length-1,Math.floor(y/h*rows)*cols+Math.floor(x/w*cols));};
  }
  window.deskFigures={hidden,vector,curve,stats,linePlot,heat};
})();
