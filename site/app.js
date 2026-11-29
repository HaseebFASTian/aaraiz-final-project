"use strict";
const el = id => document.getElementById(id);
const models = ["MLP","Clean CNN","Masked CNN"];
const colors = ["#7761cb","#2879ba","#bd5b42"];
const levels = [0,10,20,30,40];
const pct = n => (100*n).toFixed(2)+"%";
const escapeText = text => String(text).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
let training = null;
let release = {files:[],figures:[]};
const icons = {overview:"<rect x='3' y='3' width='7' height='7' rx='2'/><rect x='14' y='3' width='7' height='7' rx='2'/><rect x='3' y='14' width='7' height='7' rx='2'/><rect x='14' y='14' width='7' height='7' rx='2'/>",training:"<path d='M2 13h4l3-8 5 15 3-9 2 2h3'/>",results:"<path d='M3 4v16h18M7 15l4-5 4 2 5-7'/>",files:"<path d='M4 5h6l2 3h8v12H4z'/>"};
for(const link of document.querySelectorAll("nav a"))link.insertAdjacentHTML("afterbegin","<svg aria-hidden='true' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'>"+icons[link.dataset.icon]+"</svg>");
function route(){
  const id=location.hash.slice(1);
  const active=["training","results","files"].includes(id)?id:"overview";
  document.querySelectorAll(".page").forEach(p=>p.hidden=p.id!==active);
  document.querySelectorAll("nav a").forEach(a=>{const selected=a.hash==="#"+active;a.classList.toggle("active",selected);if(selected)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current")});
  if(id!=="content")window.scrollTo(0,0);
}
window.addEventListener("hashchange",route);route();
const shirt=new Image();shirt.src="assets/shirt.png";
function drawShirt(){
  if(!shirt.complete || !shirt.naturalWidth)return;
  const ctx=el("sample").getContext("2d");
  ctx.drawImage(shirt,0,0);const pos=Number(el("coverage").value);
  const [w,h]=[[0,0],[7,11],[10,16],[13,18],[15,21]][pos];
  ctx.fillStyle="#977cfd";ctx.fillRect(2,2,w,h);el("coverageOut").textContent=levels[pos]+"%";
}
shirt.addEventListener("load",drawShirt);el("coverage").addEventListener("input",drawShirt);drawShirt();
function empty(text){return "<p class='empty'>"+escapeText(text)+"</p>"}
function table(headers,rows){
  return "<table><thead><tr>"+headers.map(x=>"<th scope='col'>"+escapeText(x)+"</th>").join("")+"</tr></thead><tbody>"+rows.map(row=>"<tr>"+row.map((x,i)=>i?"<td>"+escapeText(x)+"</td>":"<th scope='row'>"+escapeText(x)+"</th>").join("")+"</tr>").join("")+"</tbody></table>";
}
function chart(series,xmax,xticks,xlabel){
  const points=series.flatMap(s=>s.values);if(!points.length)return empty("Measured values will appear here when they are available.");
  const ymin=Math.max(0,Math.floor((Math.min(...points.map(v=>v[1]))-.03)*10)/10);
  const left=55,right=848,top=22,bottom=202;
  const x=n=>left+(n/xmax)*(right-left),y=n=>bottom-(bottom-top)*(n-ymin)/(1-ymin||1);
  let svg="<svg class='chart' role='img' aria-label='"+escapeText(xlabel+" against accuracy. Exact values are in the accompanying table.")+"' viewBox='0 0 880 255' xmlns='http://www.w3.org/2000/svg'><g font-family='Arial' font-size='13' fill='#575d70'>";
  for(let i=0;i<=4;i++){const v=ymin+(1-ymin)*i/4;svg+="<path stroke='#e4e5ed' d='M55 "+y(v)+"H848'/><text x='47' y='"+(y(v)+4)+"' text-anchor='end'>"+Math.round(v*100)+"%</text>"}
  for(const v of xticks)svg+="<text x='"+x(v)+"' y='226' text-anchor='middle'>"+v+"</text>";
  svg+="<text x='450' y='249' text-anchor='middle'>"+escapeText(xlabel)+"</text>";
  for(const s of series){if(!s.values.length)continue;svg+="<polyline fill='none' stroke='"+s.color+"' stroke-width='3' points='"+s.values.map(v=>x(v[0])+","+y(v[1])).join(" ")+"'/>";for(const v of s.values)svg+="<circle cx='"+x(v[0])+"' cy='"+y(v[1])+"' r='4.4' fill='"+s.color+"'><title>"+escapeText(s.name+" · "+v[0]+" · "+pct(v[1]))+"</title></circle>"}
  return "<div class='plotwrap'>"+svg+"</g></svg></div>";
}
function renderHistory(){
  const model=el("modelSelect").value;
  const hist=(training?.history||[]).filter(r=>r.model===model);
  el("historyChart").innerHTML=chart([{name:model,color:colors[models.indexOf(model)],values:hist.map(r=>[r.epoch,r.val_accuracy])}],10,[1,2,3,4,5,6,7,8,9,10],"Epoch · validation accuracy");
  el("historyTable").innerHTML=hist.length?table(["Epoch","Training loss","Validation loss","Validation accuracy"],hist.map(r=>[r.epoch,r.train_loss.toFixed(4),r.val_loss.toFixed(4),pct(r.val_accuracy)])):"";
}
el("modelSelect").addEventListener("change",renderHistory);
function render(){
  if(!training)return;
  const t=training,h=t.history||[],rows=t.test_results||[],final=release.final===true;
  const delivered=(release.files||[]).length;
  const stale=!Number.isFinite(Date.parse(t.updated_at))|| Date.now()-Date.parse(t.updated_at)>180000;
  const label=final?"Project complete":t.status==="complete"?"Training complete":t.status==="error"?"Run interrupted":stale?"Saved snapshot":t.status==="training"?"Training live":t.status==="evaluating"?"Evaluating":"Preparing";
  el("feed").textContent=label;el("feed").className="feed "+(final||t.status==="complete"?"current":stale?"":"busy");
  el("epochNumber").textContent=(t.completed_epochs??0)+" / 30";
  el("updated").textContent="Run snapshot · "+new Date(t.updated_at).toLocaleString(undefined,{dateStyle:"medium",timeStyle:"short"});
  el("runMessage").textContent=(models.includes(t.model)?t.model+" · ":"")+(t.message || label);
  el("runList").innerHTML=models.map(m=>{const n=h.filter(r=>r.model===m).length;return "<div class='run'><div class='row'><b>"+m+"</b><span>"+n+" / 10 epochs</span></div><div class='bar'><i style='width:"+n*10+"%'></i></div></div>"}).join("");
  const steps=[["Dataset integrity","Verified"],["Model training",h.length===30?"Complete":t.status==="error"?"Interrupted":h.length||t.status==="training"?"In progress":"Preparing"],["Held-out evaluations",rows.length===15?"15 / 15 complete":rows.length+" / 15"],["Report and presentation",final?"Available":delivered?"In review":"In preparation"]];
  el("milestones").innerHTML=steps.map(([name,status])=>"<li>"+name+"<span class='pill "+(/Verified|Complete|complete|Available/.test(status)?"done":"working")+"'>"+status+"</span></li>").join("");
  renderHistory();
  const sorted=models.map((m,i)=>({name:m,color:colors[i],values:rows.filter(r=>r.model===m).sort((a,b)=>a.coverage-b.coverage).map(r=>[r.coverage,r.accuracy])}));
  el("testChart").innerHTML=chart(sorted,40,levels,"Image area covered (%)");
  const at=(m,l)=>rows.find(r=>r.model===m && r.coverage===l);
  const signed=n=>(n>0?"+":"")+n.toFixed(2)+" pp";
  el("testTable").innerHTML=rows.length?table(["Coverage","MLP","Clean CNN","Masked CNN","Masked − clean CNN"],levels.map(l=>{const vals=models.map(m=>at(m,l));return [l+"%",...vals.map(v=>v?pct(v.accuracy)+" · "+v.correct.toLocaleString():"Pending"),vals[1]&&vals[2]?signed(100*(vals[2].accuracy-vals[1].accuracy)):"Pending"]})):empty("Held-out results will appear after final checkpoint selection. Validation accuracy is available in Training.");
  el("insights").innerHTML=rows.length===15?"<article class='card'><h2>What changed?</h2><p>At 40% coverage the masked CNN scored <b>"+pct(at(models[2],40).accuracy)+"</b> and the clean CNN scored <b>"+pct(at(models[1],40).accuracy)+"</b>, a difference of <b>"+signed(100*(at(models[2],40).accuracy-at(models[1],40).accuracy))+"</b>. On clean images the difference was <b>"+signed(100*(at(models[2],0).accuracy-at(models[1],0).accuracy))+"</b>.</p><small>One matched training seed and one mask per test image at each covered level.</small></article>":"";
  el("figures").innerHTML=(release.figures||[]).map(f=>"<article class='card evidence'><h2>"+escapeText(f.title)+"</h2><a href='"+encodeURI(f.path)+"'><img loading='lazy' alt='"+escapeText(f.title)+"' src='"+encodeURI(f.path)+"'></a></article>").join("");
  el("downloads").innerHTML=delivered?release.files.map(f=>"<div class='file'><div><b>"+escapeText(f.name)+"</b><small>"+escapeText(f.detail)+"</small></div><a download href='"+encodeURI(f.path)+"'>Download ↓</a></div>").join(""):empty("The final downloads will appear here as they are reviewed. Training history is available in the Training tab.");
  renderClasses();
}
const classNames=["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"];
let classCoverage=40;
function renderClasses(){
  if(!release.classRecall)return;
  let area=el("classPanel");
  if(!area){
    area=document.createElement("article");area.id="classPanel";area.className="card";
    area.innerHTML="<div class='cardhead'><h2>Which items stayed recognizable?</h2><label>Coverage <select id='recallCoverage'>"+levels.map(l=>"<option value='"+l+"'>"+l+"%</option>").join("")+"</select></label></div><p>Correct predictions within each class, out of 1,000 test images.</p><div class='scroll' id='recallTable'></div>";
    el("figures").before(area);el("recallCoverage").value=classCoverage;
    el("recallCoverage").addEventListener("change",e=>{classCoverage=Number(e.target.value);renderClasses()});
  }
  const entries=release.classRecall[String(classCoverage)];
  if(!entries)return;
  el("recallTable").innerHTML=table(["Class",...models],classNames.map((label,index)=>[label,...models.map(model=>entries[model][index].toLocaleString())]));
}
let fetching=false;
async function load(){
  if(fetching)return;fetching=true;
  try{
    const opts={cache:"no-store",signal:AbortSignal.timeout(10000)};
    const sources=["training.json","release.json"];
    if(location.hostname.endsWith(".pages.dev")&&!release.final)sources.push("https://raw.githubusercontent.com/HaseebFASTian/aaraiz-final-project/experiment-progress/site/training.json?t="+Math.floor(Date.now()/15000));
    const fetched=await Promise.allSettled(sources.map(async p=>{const r=await fetch(p,{...opts});if(!r.ok)throw Error();return r.json()}));
    for(const item of [fetched[0],fetched[2]])if(item?.status==="fulfilled"&&(!training||Date.parse(item.value.updated_at)>=Date.parse(training.updated_at)))training=item.value;
    if(fetched[1].status==="fulfilled")release=fetched[1].value;
    render();
    if(fetched[0].status==="rejected"&&fetched[2]?.status!=="fulfilled"){el("feed").textContent=training?"Offline · saved snapshot":"Feed unavailable";el("feed").className="feed"}
  }finally{fetching=false}
}
load();setInterval(load,15000);window.addEventListener("focus",load);
