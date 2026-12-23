// Orthographic projection, back-to-front drawing and ray picking use the same vertices.
export const colors=['#edf3fb','#c8e8f5','#79c7da','#3096b5','#2869ab','#22448c','#38236d']
export function contains(poly,x,y){
  let hit=false
  for(let i=0,j=poly.length-1;i<poly.length;j=i++){
    const a=poly[i],b=poly[j]
    if((a[1]>y)!==(b[1]>y)&&x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]) hit=!hit
  }
  return hit
}
export function paint(canvas,mat,selection,view,flat,values,scale,hidden,chart){
  const W=canvas.clientWidth,H=canvas.clientHeight,dpr=Math.min(2,window.devicePixelRatio||1)
  if (!W||!H) return []
  canvas.width=Math.round(W*dpr);canvas.height=Math.round(H*dpr)
  const g=canvas.getContext('2d')
  if(!g)return []
  g.scale(dpr,dpr)
  const n=mat.length,m=mat[0].groups.length
  const yaw=flat?0:view.yaw,pitch=flat?Math.PI/2:view.pitch
  const c=Math.cos(yaw),s=Math.sin(yaw),p=Math.sin(pitch),q=Math.cos(pitch)
  const width=1.62,depth=1
  const pad=chart&&W>=540?(chart.margin||84):0
  const kx=(W-76-pad)/(Math.abs(c)*width+Math.abs(s)*depth)*view.zoom
  const ky=(H-66)/((Math.abs(c)*depth+Math.abs(s)*width)*p+.26*q)*view.zoom
  function proj(i,j,h=0){
    const x=(i/m-.5)*width,z=(j/n-.5)*depth
    return [(W+pad)*.5+view.x+kx*(x*c-z*s), H*.5+view.y+ky*((x*s+z*c)*p+(.13-h)*q)]
  }
  function face(points,color,line) {
    g.beginPath()
    points.forEach(([x,y],i)=>i?g.lineTo(x,y):g.moveTo(x,y))
    g.closePath()
    if(color){g.fillStyle=color;g.fill()}
    if(line){g.strokeStyle=line;g.lineWidth=2;g.stroke()}
  }
  const list=mat.flatMap((row,j)=>row.groups.map((cell,i)=>({cell,i,j,d:i/m*width*s+j/n*depth*c})))
  list.sort((a,b)=>a.d-b.d)
  const hits=[]
  let focus=null
  for(const {cell,i,j} of list){
    const v=values(cell)
    const a=v===null?0:chart?chart.height(v):Math.log1p(60*v/scale)/Math.log(61)
    const top=.26*a
    const corners=[[i,j],[i+.97,j],[i+.97,j+.97],[i,j+.97]]
    const surface=corners.map(([i,j])=>proj(i,j,top))
    const floor=corners.map(([i,j])=>proj(i,j))
    const color=v===null?'#aab4c1':chart?chart.color(cell):colors[Math.min(6,Math.floor(a*7))]
    const faces=[surface]
    if(!flat&&a>0){
      for(const [u,w,dark] of [[c>0?2:0,c>0?3:1,.12],[s>0?1:3,s>0?2:0,.24]]){
        const side=[floor[u],floor[w],surface[w],surface[u]]
        face(side,color);face(side,'rgba(12,48,85,'+dark+')')
        faces.push(side)
      }
    }
    face(surface,color)
    hits.push({faces,cell})
    if(cell.l===selection.l&&selection.unit>=cell.start&&selection.unit<cell.start+cell.width)focus=surface
  }
  if(focus)face(focus,null,chart?'#482b76':'#f08028')
  g.font='11px system-ui';g.textAlign='center';g.textBaseline='middle';g.fillStyle='#415976'
  const left=c>=0?0:m,front=c>=0?n:0
  const step=chart?Math.max(1,Math.ceil(14*n/(ky*p*Math.max(.01,Math.abs(c))))):n<15?2:W<540?10:5
  for(let b=0;b<n;b+=step){
    const [x,y]=proj(left,b+.5)
    if(chart){
      const top=.26*chart.height(mat[b].groups[c>=0?0:m-1].v)
      const yy=proj(left,b+.5,top)[1],mid=proj(left,b+.5,.13)[1]
      const labelX=Math.max(pad?pad+4:18,x-(pad?27:12))
      if(pad){
        g.strokeStyle=selection.l===b?'#582597':'#9db7cf'
        g.lineWidth=.8;g.beginPath();g.moveTo(labelX+4,mid);g.lineTo(x-2,yy);g.stroke()
      }
      g.textAlign='right'
      g.fillStyle=selection.l===b?'#582597':'#405770'
      g.fillText(chart.rowLabel?chart.rowLabel(b,mat[b].title,!!pad):(b+1)+(pad?'  '+mat[b].title:''),labelX,mid,pad||18)
    }else g.fillText((hidden?'L':'B')+mat[b].groups[0].l,x-19,y)
  }
  g.textAlign='center'
  const stride=W<540?Math.ceil(m/4):Math.ceil(m/8)
  for(let i=0;i<m;i+=stride){
    const [x,y]=proj(i+.5,front)
    g.fillText((chart?.prefix||'')+mat[0].groups[i].start,x,y+15)
  }
  return hits.reverse()
}
