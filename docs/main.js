'use strict';
const $ = selector => document.querySelector(selector);
const $$ = selector => Array.from(document.querySelectorAll(selector));
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const menu = $('#menu');
const navToggle = $('.hamburger');
function openMenu(open) {
  menu.classList.toggle('open',open);
  navToggle.setAttribute('aria-expanded',open);
}
navToggle.onclick = () => openMenu(!menu.classList.contains('open'));
document.addEventListener('click', e => {
  if (!navToggle.contains(e.target)) openMenu(false);
});
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && menu.classList.contains('open')) {
    openMenu(false);
    navToggle.focus();
  }
});
const links = $$('#menu a');
const sections = links.map(link => $(link.hash));
function followScroll() {
  const y = window.scrollY + Math.min(innerHeight * .4, 300);
  const active = innerHeight + scrollY >= document.body.scrollHeight - 3 ? links.length - 1 :
    sections.reduce((idx, el, i) => el.offsetTop <= y ? i : idx, 0);
  links.forEach((link, i) => {
    if (i === active) link.setAttribute('aria-current','location');
    else link.removeAttribute('aria-current');
  });
}
addEventListener('scroll',followScroll,{passive:true});
followScroll();

// Only the visible scene animates. Keep the still image on low-motion devices.
const motion = $('#motion');
const molecule = $('#complex');
let running = !reduced.matches;
let phase = 0;
let previous = 0;
let tick = 0;
let stage = 0;
const field = $('#field');
const diagram = $('#mechanism');
const visible = new Set();
const observer = new IntersectionObserver(entries => {
  for (const entry of entries) {
    if (entry.isIntersecting) visible.add(entry.target);
    else visible.delete(entry.target);
  }
  updateMotion();
});
observer.observe(field);
observer.observe(diagram);
function updateMotion() {
  const canRun = running && !document.hidden;
  if (canRun && visible.has(field)) {
    if (!molecule.hasAttribute('src')) molecule.src = 'media/orbit.mp4?v=3';
    molecule.play().catch(() => {});
  } else molecule.pause();
  const label = running ? 'Pause animation' : 'Play animation';
  motion.title = label;
  motion.setAttribute('aria-label', label);
  motion.querySelector('use').setAttribute('href', running ? '#pause' : '#play');
  cancelAnimationFrame(tick);
  previous = 0;
  if (canRun && visible.size) tick = requestAnimationFrame(drawFrame);
  else renderScenes();
}
motion.onclick = () => { running = !running; updateMotion(); };
reduced.addEventListener('change', () => {running = !reduced.matches;updateMotion();});
document.addEventListener('visibilitychange', updateMotion);
const steps = $$('.step');
steps.forEach((btn, index) => btn.onclick = () => {
  stage = index;
  steps.forEach((b,i) => b.setAttribute('aria-pressed',i===stage));
  drawMethod();
});
function drawFrame(now) {
  if (!previous || now - previous >= 1000/30 - 1) {
    if (previous) phase += Math.min(now-previous,75)/1000;
    previous = now;
    renderScenes();
  }
  tick = requestAnimationFrame(drawFrame);
}
function renderScenes() {
  if (visible.has(field)) drawField();
  if (visible.has(diagram)) drawMethod();
}
function prepare(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const ratio = Math.min(2,devicePixelRatio);
  const ctx = canvas.getContext('2d');
  if (canvas.width !== Math.round(w*ratio) || canvas.height !== Math.round(h*ratio)) {
    canvas.width = Math.round(w*ratio);
    canvas.height = Math.round(h*ratio);
  }
  ctx.setTransform(ratio,0,0,ratio,0,0);
  ctx.clearRect(0,0,w,h);
  return [ctx,w,h];
}
function dot(ctx,x,y,r,c) {
  ctx.fillStyle = c;
  ctx.beginPath();
  ctx.arc(x,y,r,0,Math.PI*2);
  ctx.fill();
}
let seed=132;
const rand = () => (seed=seed*16807%2147483647)/2147483647;
const stars = Array.from({length:460},()=>[rand(),rand(),rand(),rand()*7]);
function drawField() {
  const [ctx,w,h]=prepare(field);
  const box=molecule.getBoundingClientRect();
  const bounds=field.getBoundingClientRect();
  const cx=box.left-bounds.left+box.width/2,cy=box.top-bounds.top+box.height/2;
  const r=box.width*.443;
  for (const [x,y,z,p] of stars) {
    ctx.globalAlpha=(.28+.2*Math.sin(p+phase*.53))*z*(w>760 && x<.49?.29:1);
    dot(ctx,w*x+Math.sin(p+phase*.25)*7,h*y+Math.cos(p+phase*.34)*5,.3+z**3*1.25,'#c5d6ff');
  }
  ctx.globalAlpha=1;
  ctx.save();
  ctx.translate(cx,cy);
  for(let i=0;i<3;i++){
    ctx.save();
    ctx.rotate(-.45+i*1.08+.055*Math.sin(phase*.2));
    const a=r*(1.13-i*.058),b=r*(.5+i*.142);
    ctx.strokeStyle=['#b0bdff34','#91c6ff22','#b0bdff32'][i];
    ctx.lineWidth=.85;
    if (i===1) ctx.setLineDash([2,5]);
    ctx.beginPath();
    ctx.ellipse(0,0,a,b,0,0,Math.PI*2);
    ctx.stroke();
    const angle=phase*.118+3.1+i*2.14;
    const color=i===2?'#ffc97d':'#adcdff';
    ctx.shadowColor=color;
    ctx.shadowBlur=12;
    dot(ctx,a*Math.cos(angle),b*Math.sin(angle),2.5,color);
    ctx.restore();
  }
  ctx.restore();
}
function drawMethod() {
  const [ctx,w,h]=prepare(diagram);
  const inks=['#83d7ff','#ffc67e'];
  const ys=[h*.226,h*.703], mid=h*.465;
  const X=i=>w*(.095+i*.081);
  for(let j=0;j<2;j++){
    for(let i=0;i<11;i++){
      const x=X(i),y=ys[j];
      const focus = j ? [3,7,8].includes(i) : [1,2,6,9].includes(i);
      const tx=stage?w/2:X((i*7+5)%11),ty=stage?mid:ys[1-j];
      const active = stage?focus:i%2===j;
      ctx.beginPath();ctx.moveTo(x,y);
      ctx.bezierCurveTo(x,mid,tx,mid,tx,ty);
      ctx.strokeStyle=inks[j]+(active?'6b':'1d');
      ctx.lineWidth=1;ctx.stroke();
      if(active){
        const f=(phase*.32+i*.21+j*.37)%1;
        const k=f*f*(3-2*f);
        ctx.shadowColor=inks[j];ctx.shadowBlur=9;
        dot(ctx,x+(tx-x)*k,y*(1-f)**3+3*f*(1-f)*mid+ty*f**3,2.7,inks[j]);
        ctx.shadowBlur=0;
      }
    }
  }
  for(let j=0;j<2;j++){
    for(let i=0;i<11;i++){
      const focus = j ? [3,7,8].includes(i) : [1,2,6,9].includes(i);
      const t=stage?(focus?1:.1):.6+.4*Math.sin(phase*1.32+.92*i+2*j);
      const r=w*.013*(1+t*1.05);
      ctx.shadowColor=inks[j];ctx.shadowBlur=t*12;
      dot(ctx,X(i),ys[j],r,inks[j]+Math.floor(65+190*t).toString(16));
      ctx.shadowBlur=0;
    }
  }
  if(stage){
    ctx.fillStyle='#20233d';
    ctx.fillRect(w*.31,mid-21,w*.38,42);
    ctx.strokeStyle='#7e7fb2';
    ctx.strokeRect(w*.31,mid-21,w*.38,42);
    ctx.fillStyle='#f3f4ff';
    ctx.font='500 '+Math.min(18,w*.041)+'px "DM Sans", sans-serif';
    ctx.textAlign='center';ctx.textBaseline='middle';
    ctx.fillText('Joint context',w/2,mid);
  }
}
const sizing=new ResizeObserver(renderScenes);
sizing.observe(field);sizing.observe(diagram);

const demo=$('#demo');
const language=$('#language');
language.onchange=()=>{
  for(const track of demo.textTracks){
    if(['captions','subtitles'].includes(track.kind)) track.mode='disabled';
  }
  const track=Array.from(demo.querySelectorAll('track')).find(t=>t.srclang===language.value);
  if(track) track.track.mode='showing';
};
demo.textTracks.addEventListener('change',()=>{
  const active=Array.from(demo.textTracks).find(t=>t.mode==='showing');
  const code=active?.language || '';
  language.value=code.startsWith('zh')?'zh':code.startsWith('en')?'en':'';
});
const chapters=$$('.playlist button');
function playFilm(start) {
  if (start !== undefined) demo.currentTime=start;
  demo.play().catch(() => demo.focus());
}
$('#watch').addEventListener('click',()=>playFilm(demo.ended ? 0 : undefined));
chapters.forEach(button => button.onclick=()=>{
  playFilm(+button.dataset.seek);
  if(innerWidth<1150) demo.scrollIntoView({block:'center'});
});
function markChapter(){
  const index=chapters.reduce((idx,b,i)=>+b.dataset.seek<=demo.currentTime?i:idx,-1);
  chapters.forEach((b,i)=>{
    if(i===index) b.setAttribute('aria-current','true');
    else b.removeAttribute('aria-current');
  });
}
demo.addEventListener('timeupdate',markChapter);
markChapter();

const groups=$('.categories');
let task=0;
const targets=$('#target');
const metric=$('#metric');
const split=$('#split');
const taskIndices=[0,3,4,5,6];
for(const idx of taskIndices){
  const button=document.createElement('button');
  button.textContent=benchmarks[idx].group;
  groups.append(button);
  button.onclick=()=>selectTask(idx);
}
function selectTask(index){
  task=index;
  const d=benchmarks[task];
  Array.from(groups.children).forEach(b=>b.setAttribute('aria-pressed',b.textContent===d.group));
  $('#target-wrap').hidden=task>2;
  if(task<=2) targets.value=task;
  $('#split-wrap').hidden=d.splits.length===1;
  $('#split-label').textContent=d.splitLabel || 'Test set';
  metric.replaceChildren(...d.metrics.map((name,i)=>new Option(name,i)));
  split.replaceChildren(...d.splits.map((name,i)=>new Option(name,i)));
  const src=$('#source');
  src.href='https://arxiv.org/pdf/2506.17963#page='+d.page;
  src.firstChild.textContent=(d.table.includes('–')?'Tables ':'Table ')+d.table;
  updateChart();
}
function updateChart(){
  const d=benchmarks[task];
  drawTrend(d,Number(metric.value));
  const key=d.metrics[+metric.value],lower=key==='MAE';
  const col=+split.value*d.metrics.length + +metric.value;
  const values=Object.entries(d.rows).map(([name,arr])=>[name,arr[col]]);
  const comparator=task===6?'Baseline':Object.keys(d.rows)[1];
  const limit=lower?Math.ceil(Math.max(...values.map(r=>r[1]))*10)/10:1;
  $('#chart-title').textContent=d.name+' · '+key;
  $('#dataset').textContent=d.dataset+'  /  '+(lower?'Lower':'Higher')+' is better';
  const bars=$('.bars');
  bars.replaceChildren();
  for(const [name,value] of values){
    const row=document.createElement('div');
    row.className=name===comparator?'row comparison':'row';
    const track=document.createElement('span');
    track.className='rail';
    const bar=document.createElement('i');
    bar.style.width=100*value/limit+'%';
    track.append(bar);
    const number=document.createElement('b');
    number.textContent=value.toFixed(3);
    row.append(name,track,number);
    bars.append(row);
  }
  const [other,score]=values.find(([name])=>name===comparator);
  const diff=values[0][1]-score;
  const magnitude=Math.abs(diff).toFixed(3);
  const ref=task===6?'the baseline':other;
  const gap=key==='Accuracy'?(Math.abs(diff)*100).toFixed(1)+' percentage points':magnitude;
  const direction=diff>0?' higher':' lower';
  $('#score-delta').textContent=diff===0?'OmniESI and '+ref+' tie on '+key+'.':
    key+' is '+gap+direction+' for OmniESI than for '+ref+'.';
  const cue=[25,25,36,48,59,67.5,92.5][task];
  const chapter=chapters.find(button=>+button.dataset.seek===cue);
  $('#watch-result span').textContent=chapter.querySelector('span').textContent;
  $('#watch-result').onclick=()=>playFilm(cue);
  let note='Sequence identity refers to the closest training enzyme. The 100% cutoff includes the full test set.';
  if(task===3||task===4) note='Test enzymes share at most 80% sequence identity with any training enzyme.';
  if(task===5) note='The single-point test set contains equal numbers of examples from each class.';
  if(task===6) note+=' BCFM and CCFM are the first and second conditioning stages.';
  $('#qualifier').textContent=note;
}
targets.onchange=()=>{
  const m=metric.value,s=split.value;
  selectTask(+targets.value);
  metric.value=m;split.value=s;updateChart();
};
split.onchange=metric.onchange=updateChart;
selectTask(0);

const copy=$('#copy-cite');
copy.onclick=async()=>{
  try {
    await navigator.clipboard.writeText($('#bib').textContent);
    copy.firstElementChild.textContent='Copied';
    setTimeout(()=>copy.firstElementChild.textContent='Copy BibTeX',2000);
  } catch {
    $('.citation').open=true;
    getSelection().selectAllChildren($('#bib'));
    $('#bib').scrollIntoView({block:'center'});
  }
};
// The "Overall" value summarizes all intervals, so it stays out of the trend.
function drawTrend(d, metricIndex) {
  const panel=$('.trend');
  panel.hidden=d.splits.length===1;
  if (panel.hidden) return;
  const start=d.splits[0]==='Overall'?1:0;
  const labels=d.splits.slice(start);
  const names=['OmniESI',task===6?'Baseline':Object.keys(d.rows)[1]];
  const values=names.map(name=>labels.map((_,i)=>d.rows[name][(i+start)*d.metrics.length+metricIndex]));
  const lo=Math.floor(20*Math.min(...values.flat()))/20;
  const hi=Math.ceil(20*Math.max(...values.flat()))/20;
  const x=i=>460*(i+.5)/labels.length;
  const y=n=>12+(hi-n)/(hi-lo)*143;
  const selected=Number(split.value)-start;
  const lines=[];
  for(const n of [hi,(hi+lo)/2,lo]){
    lines.push('<path d="M0 '+y(n)+'h460" class="gridline"/>');
  }
  if(selected>=0) lines.push('<path d="M'+x(selected)+' 4v162" class="cursor"/>');
  names.forEach((name,k)=>{
    const coords=values[k].map((v,i)=>x(i)+','+y(v));
    lines.push('<polyline class="series s'+k+'" points="'+coords.join(' ')+'"/>');
    coords.forEach((point,i)=>{
      const [cx,cy]=point.split(',');
      lines.push('<circle class="marker s'+k+'" cx="'+cx+'" cy="'+cy+'" r="'+(i===selected?6:4)+'"/>');
    });
  });
  $('.legend').replaceChildren(...names.map(name=>{
    const el=document.createElement('span');
    el.textContent=name;
    return el;
  }));
  $('.curve').innerHTML='<svg aria-hidden="true" viewBox="0 0 460 172" preserveAspectRatio="none">'+lines.join('')+'</svg>';
  for (const v of [hi,(hi+lo)/2,lo]) {
    const tick=document.createElement('span');
    tick.textContent=Number(v.toFixed(3));
    tick.style.top=y(v)/172*100+'%';
    $('.curve').append(tick);
  }
  $('.curve svg').setAttribute('role','presentation');
  const axis=$('.axis');
  axis.textContent=d.splitLabel;
  for(const [i,label] of labels.entries()){
    const btn=document.createElement('button');
    const title=names.map((n,k)=>n+' '+values[k][i].toFixed(3)).join(', ');
    btn.style.left=(100*i/labels.length)+'%';
    btn.style.width=(100/labels.length)+'%';
    btn.title=title;
    btn.setAttribute('aria-label',label+' · '+title);
    btn.setAttribute('aria-pressed',i===selected);
    btn.innerHTML='<span>'+label+'</span>';
    btn.onclick=()=>{
      split.value=String(i+start);
      updateChart();
      $('.curve button[aria-pressed=true]').focus({preventScroll:true});
    };
    $('.curve').append(btn);
  }
}
