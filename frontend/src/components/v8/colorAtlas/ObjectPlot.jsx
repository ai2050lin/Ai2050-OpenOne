import {useEffect,useMemo,useRef,useState} from 'react'
import {useScenePointer,SCENE_MOUSE_HINT} from '../../scenePointer.js'
import {contains,paint} from './surface.js'
import {pct,num} from './cohort.js'

const ink={a:'#087c7c',b:'#cc671f',d:'#6852ad'}
const names={a:'共同调用',b:'当前物体更强',d:'参考物体更强'}
const start={yaw:-.13,pitch:1.13,x:0,y:0,zoom:1}
function palette(rows,log,prefix,profile,enhance){
  const sorted=rows.flatMap(r=>r.groups.map(c=>c.v)).filter(v=>v>0).sort((a,b)=>a-b)
  const max=enhance?sorted[Math.floor((sorted.length-1)*.96)]||0:sorted.at(-1)||0
  const clipped=sorted.filter(v=>v>max).length
  const height=v=>log?Math.log1p(55*Math.min(v,max)/(max||1))/Math.log(56):Math.min(v,max)/(max||1)
  function color(c,part){
    if(c.v===null)return '#a3adb8'
    if(part)return ink[part]+Math.floor(255*height(c[part])).toString(16).padStart(2,'0')
    if(profile)return 'hsl(184 72% '+(96-66*c.v)+'%)'
    const base=[242,247,250],t=height(c.v)
    const mix=base.map((x,i)=>{
      let acc=0
      for(const k of ['a','b','d'])acc+=parseInt(ink[k].slice(i*2+1,2*i+3),16)*c[k]
      return Math.round(x*(1-t)+acc*t/(c.v||1))
    })
    return 'rgb('+mix.join(',')+')'
  }
  return {color,height,prefix,max,clipped,margin:130}
}
function Split({chart,rows,choose,focus}){
  const m=rows[0].groups.length,n=rows.length
  return <div className="cg-trio co-split">
    {Object.entries(names).map(([k,title])=><div key={k}>
      <b style={{color:ink[k]}}>{title}</b>
      <svg viewBox={'0 0 '+10*m+' '+10*n} preserveAspectRatio="none" role="img" aria-label={title} onClick={e=>{
        const r=e.currentTarget.getBoundingClientRect()
        const c=rows[Math.floor((e.clientY-r.top)*n/r.height)]?.groups[Math.floor((e.clientX-r.left)*m/r.width)]
        if(c)choose(c)
      }}>
        {rows.map(({groups,title},j)=><g key={j}>{groups.map((c,i)=><rect key={i} x={i*10} y={j*10} width="9.8" height="9.8" fill={chart.color(c,k)}>
          <title>{title} · {c.start} · {num(c[k])}</title>
        </rect>)}</g>)}
        <rect x={10*rows[focus.l].groups.indexOf(focus)} y={10*focus.l} width="10" height="10" fill="none" stroke="#142e4a" strokeWidth="2" vectorEffect="non-scaling-stroke"/>
      </svg></div>)}
  </div>
}
export default function ObjectPlot({rows,selection,choose,flat,prefix,profile,log}){
  const ref=useRef(null),hits=useRef([]),[view,set]=useState(start),[tip,hover]=useState(null)
  const [boost,setBoost]=useState(false)
  const enhance=boost&&!profile
  const chart=useMemo(()=>palette(rows,log,prefix,profile,enhance),[rows,log,prefix,profile,enhance])
  const hit=e=>{
    const r=ref.current.getBoundingClientRect()
    return hits.current.find(({faces})=>faces.some(poly=>contains(poly,e.clientX-r.left,e.clientY-r.top)))?.cell
  }
  const pointer=useScenePointer({
    onPan:(x,y)=>set(v=>({...v,x:v.x+x,y:v.y+y})),
    onRotate:(x,y)=>!flat&&set(v=>({...v,yaw:v.yaw+x*.01,pitch:Math.max(.35,Math.min(1.54,v.pitch+y*.01))})),
    onHover:e=>hover(hit(e)),onLeave:()=>hover(null),onPick:e=>{const c=hit(e);if(c)choose(c)}
  })
  useEffect(()=>{
    const cv=ref.current
    function render(){hits.current=paint(cv,rows,selection,view,flat,c=>c.v,1,false,chart)}
    const obs=new ResizeObserver(render);obs.observe(cv);render()
    function zoom(e){e.preventDefault();hover(null);set(v=>({...v,zoom:Math.max(.5,Math.min(8,v.zoom*Math.exp(-e.deltaY*.001)))}))}
    cv.addEventListener('wheel',zoom,{passive:false})
    return ()=>{obs.disconnect();cv.removeEventListener('wheel',zoom)}
  },[rows,selection,view,flat,chart])
  const focus=rows[selection.l].groups.find(c=>selection.unit>=c.start&&selection.unit<c.start+c.width)
  const c=tip&&rows[tip.l]?.groups.includes(tip)?tip:focus
  return <div className="ca-figure co-figure">
    <div className="ca-bar cg-legend">
      {profile?<b>颜色与高度 · 该层与参考的重叠</b>:Object.keys(names).map(k=><b key={k} style={{color:ink[k]}}>● {names[k]}</b>)}
      <span>{profile?'重叠上限':'每格并集上限'} {pct(chart.max)} · 灰色缺测</span>
      {!profile&&<button aria-pressed={enhance} onClick={()=>setBoost(!enhance)}>增强弱响应</button>}
      {enhance&&<span>非零 P96 · {chart.clipped} 格封顶</span>}
      <button className="ca-end" onClick={()=>set(start)}>复位视角</button>
    </div>
    <div className="cg-stage"><canvas ref={ref} {...pointer} aria-label={'逐物体'+(flat?'二维':'三维')+'复用图'} role="img"/></div>
    <div className="ca-caption"><span>{flat?'俯视 · 左键平移 · 滚轮缩放':SCENE_MOUSE_HINT}</span>
      <b>{rows[c.l].title} · {prefix}{c.start}{c.width>1?'–'+(c.start+c.width-1):''} · 共同 {pct(c.a)}{!profile&&' / 当前多 '+pct(c.b)+' / 参考多 '+pct(c.d)}</b>
    </div>
    {profile?<div className="co-note">按行比较同一层的原生分布。点击层格进入该层的编号分布。不同层的同号单元各自独立。</div>:<>
      <Split {...{chart,rows,choose,focus}}/>
      <div className="co-note">柱高为逐项取大的份额之和。颜色按三项占比混合，三幅分图共用强度上限。先逐编号取小求共同份额，再按格合并。</div>
    </>}
  </div>
}
