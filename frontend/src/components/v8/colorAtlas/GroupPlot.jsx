import {useEffect,useMemo,useRef,useState} from 'react'
import {useScenePointer,SCENE_MOUSE_HINT} from '../../scenePointer.js'
import {contains,paint} from './surface.js'
import {num,pct,pp} from './cohort.js'

const initial={yaw:-.16,pitch:1.15,x:0,y:0,zoom:1}
const ramp=(t,positive)=>'hsl('+(positive?202:26)+' 72% '+(96-60*t)+'%)'
const bound=x=>Math.min(1,Math.max(0,x))
function palette(rows,scale,log,prefix){
  const all=rows.flatMap(r=>r.groups).filter(x=>x.v!=null)
  const sorted=all.map(x=>Math.abs(x.d)).sort((a,b)=>a-b)
  const max=sorted.at(-1)||0
  const top=scale==='trim'?sorted[Math.floor(sorted.length*.98)]||max:max
  const low=scale==='trim'?sorted[Math.floor(sorted.length*.02)]||0:0
  const peaks=new Map()
  for(const x of all)peaks.set(x.start,Math.max(peaks.get(x.start)||0,Math.abs(x.d)))
  const maxAB=Math.max(0,...all.flatMap(x=>[x.a,x.b]))
  const transfer=x=>log?Math.log1p(60*bound(x))/Math.log(61):bound(x)
  const height=x=>transfer(x/(maxAB||1))
  const color=(cell,k='d')=>{
    if(cell.v==null)return '#aab4c1'
    if(k!=='d')return ramp(height(cell[k]),true)
    const limit=scale==='layer'?peaks.get(cell.start):top
    const floor=limit>low?low:0
    return ramp(transfer((Math.abs(cell.d)-floor)/((limit||1)-floor)),cell.d>=0)
  }
  const counts=Array(29).fill(0)
  for(const {d} of all)counts[Math.round(14+14*d/(max||1))]++
  return {color,height,prefix,maxAB,counts,max,low,top,peaks,clipped:sorted.filter(x=>x>top||x<low).length}
}
function Trio({rows,chart,selection,choose}){
  const cols=rows[0].groups.length,n=rows.length
  return <div className="cg-trio">{['a','b','d'].map((k,i)=><div key={k}>
    <div className="ca-bar"><b>{['A','B','A − B'][i]}</b><small>{i===2?'与主图同色阶':'0 – '+pct(chart.maxAB)}</small></div>
    <svg viewBox={'0 0 '+cols*10+' '+n*10} preserveAspectRatio="none" role="img" aria-label={k+' 群体对照图'} onClick={e=>{
      const r=e.currentTarget.getBoundingClientRect()
      const x=Math.floor(cols*(e.clientX-r.left)/r.width),y=Math.floor(n*(e.clientY-r.top)/r.height)
      if(rows[y]?.groups[x])choose(rows[y].groups[x])
    }}>
      {rows.map((r,y)=><g key={y}>{r.groups.map((c,x)=><rect key={x} x={10*x} y={10*y} width="9.8" height="9.8" fill={chart.color(c,k)}>
        <title>{r.title} · {chart.prefix}{c.start} · {k==='d'?pp(c.d):pct(c[k])}</title>
      </rect>)}</g>)}
      <rect x={10*rows[0].groups.findIndex(c=>selection.unit>=c.start&&selection.unit<c.start+c.width)} y={10*selection.l} width="10" height="10" fill="none" stroke="#552a86" strokeWidth="2" vectorEffect="non-scaling-stroke"/>
    </svg>
  </div>)}</div>
}
export default function GroupPlot({rows,selection,choose,flat,prefix,scale,log}){
  const ref=useRef(null),hits=useRef([]),[view,set]=useState(initial),[tip,hover]=useState(null)
  const chart=useMemo(()=>palette(rows,scale,log,prefix),[rows,scale,log,prefix])
  const hit=e=>{
    const r=ref.current.getBoundingClientRect()
    return hits.current.find(({faces})=>faces.some(poly=>contains(poly,e.clientX-r.left,e.clientY-r.top)))?.cell
  }
  const pointer=useScenePointer({
    onPan:(x,y)=>set(v=>({...v,x:v.x+x,y:v.y+y})),
    onRotate:(x,y)=>!flat&&set(v=>({...v,yaw:v.yaw+x*.01,pitch:Math.max(.3,Math.min(1.54,v.pitch+y*.01))})),
    onHover:e=>hover(hit(e)),onLeave:()=>hover(null),
    onPick:e=>{const x=hit(e);if(x)choose(x)}
  })
  useEffect(()=>{
    const cv=ref.current
    function render(){hits.current=paint(cv,rows,selection,view,flat,c=>c.v,1,false,chart)}
    const obs=new ResizeObserver(render);obs.observe(cv);render()
    function zoom(e){e.preventDefault();hover(null);set(v=>({...v,zoom:Math.max(.5,Math.min(9,v.zoom*Math.exp(-e.deltaY*.001)))}))}
    cv.addEventListener('wheel',zoom,{passive:false})
    return ()=>{obs.disconnect();cv.removeEventListener('wheel',zoom)}
  },[rows,selection,view,flat,chart])
  const current=rows[selection.l].groups.find(c=>selection.unit>=c.start&&selection.unit<c.start+c.width)
  const shown=tip&&rows[tip.l]?.groups.includes(tip)?tip:current
  const limit=scale==='layer'?chart.peaks.get(shown.start):chart.top
  return <div className="ca-figure">
    <div className="ca-bar cg-legend">
      <span>B 多</span><i/><span>A 多</span><b>±{num(limit==null?null:100*limit)} pp</b>
      <span className="cg-hist" title={'Δ 线性分布，范围 ±'+num(100*chart.max)+' pp。纵轴对数计数。'}>{chart.counts.map((v,i)=><i key={i} style={{height:100*Math.log1p(v)/Math.log1p(Math.max(...chart.counts,1))+'%',background:i<14?'#c46d29':'#246ba2'}}/>)}</span>
      <span>{scale==='layer'?'逐层色限':scale==='trim'?'|Δ| 下限 '+num(100*chart.low)+' pp · 裁剪 '+chart.clipped+' 格':'全图色限'} · 灰色缺测</span>
      <button className="ca-end" onClick={()=>set(initial)}>复位视角</button>
    </div>
    <div className="cg-stage"><canvas ref={ref} {...pointer} aria-label={flat?'群体二维热力图':'群体三维热力图'} role="img"/></div>
    <div className="ca-caption"><span>{flat?'俯视 · 左键平移 · 滚轮缩放':SCENE_MOUSE_HINT}</span><b>{shown.l+1} {rows[shown.l].title} · {prefix}{shown.start}{shown.width>1?'–'+(shown.start+shown.width-1):''} {pp(shown.d)}</b></div>
    <Trio {...{rows,selection,chart,choose}}/>
  </div>
}
export function Trace({series,layer,pick,prefix}){
  if(series.length<2||!series[0]?.[0])return null
  const x=i=>200*i/(series.length-1)
  return <div className="cg-trace">
    <div className="ca-bar"><b style={{color:'#176caa'}}>A</b><b style={{color:'#bc651e'}}>B</b> 整层重叠 · 0–100%</div>
    <svg viewBox="-3 -4 206 63" role="img" aria-label="全层剖面" onClick={e=>{
      const r=e.currentTarget.getBoundingClientRect()
      pick(Math.round(bound(((e.clientX-r.left)*206/r.width-3)/200)*(series.length-1)))
    }}>
      {[0,30,55].map(y=><path key={y} stroke="#dce5ee" d={'M0 '+y+'h200'}/>)}
      <path stroke="#6c4e9b" strokeDasharray="3 2" d={'M'+x(layer)+' 0v55'}/>
      {[2,3].map(i=><g key={i} stroke={i===2?'#176caa':'#bc651e'}>
        <polyline fill="none" strokeWidth="1.7" points={series.map((s,j)=>x(j)+','+55*(1-s[i])).join(' ')}/>
        <circle fill="#fff" cx={x(layer)} cy={55*(1-series[layer][i])} r="2.5"/>
      </g>)}
    </svg>
    <div className="ca-bar"><span>{prefix}0</span><span>{prefix}{layer}</span><span>{prefix}{series.length-1}</span></div>
  </div>
}
export function NativeStrip({arms,unit,width,pick}){
  if(!arms)return null
  const start=Math.floor(unit/width)*width
  const cells=Array.from({length:width},(_,i)=>{const k=start+i;return {k,d:arms[0][k]-arms[1][k]}})
  const peak=cells.reduce((a,b)=>Math.abs(a.d)>=Math.abs(b.d)?a:b)
  return <div className="cg-native">
    <div className="ca-bar">编号 {start}–{start+width-1} · A − B
      <button onClick={()=>pick(peak.k)}>最大绝对差 {peak.k}</button></div>
    <svg viewBox={'0 -1 '+width+' 2'} preserveAspectRatio="none" role="img" aria-label="原生单元差异" onClick={e=>{
      const r=e.currentTarget.getBoundingClientRect()
      pick(start+Math.min(width-1,Math.floor(width*bound((e.clientX-r.left)/r.width))))
    }}>
      <path d={'M0 0h'+width} stroke="#95afc9" strokeWidth=".015"/>
      {cells.map(({k,d},i)=>{
        const h=Math.abs(d)/(Math.abs(peak.d)||1)
        return <rect key={k} x={i} width=".96" height={h} y={d>0?-h:0} fill={d>0?'#176caa':'#ca7622'}><title>{k} · {num(d)}</title></rect>
      })}
      <rect x={unit-start} y="-1" width="1" height="2" fill="#7322ad66" stroke="#693494" strokeWidth="1" vectorEffect="non-scaling-stroke"/>
    </svg>
  </div>
}
