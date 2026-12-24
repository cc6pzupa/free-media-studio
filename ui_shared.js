// Shared by every page: theme, navigation, the running-task pill, notifications,
// dialogs, file drops and Markdown. Pages use it through window.CC.
(function(root){
'use strict';
const TEXT={zh:{image:'图片',video:'视频',chat:'聊天',workshop:'工坊',gallery:'画廊',account:'账号与连接',settings:'设置',close:'关闭',ok:'确定',cancel:'取消',save:'保存',
  theme:'外观',themes:{auto:'跟随系统',light:'浅色',dark:'深色'},language:'语言',notify:'完成后通知',notifyHint:'图片或视频完成时提醒你',notifyBlocked:'系统或浏览器没有允许通知',accountHint:'Kaggle 账号、Key 与空闲保活',open:'打开',
  version:'版本',shortcuts:'快捷键',shortcutsHint:'Ctrl / ⌘ + Enter 生成 · Enter 发送 · Esc 关闭',imageTask:'正在生成图片',videoTask:'正在生成视频',workshopTask:{abliterate:'正在破甲',lora:'正在微调'},workshopDone:'模型做好了',workshopFailed:'模型工坊没有完成',queued:n=>`排队中 ${n} 个`,waiting:'等待开始',
  doneOne:{image:'图片已生成',video:'视频已生成'},doneMany:n=>`${n} 个任务已完成`,failed:n=>`${n} 个任务没有成功`,view:'查看',askNotify:'要在完成时通知你吗？',enable:'开启',copy:'复制',copied:'已复制',dropHere:'松开即可添加'},
 en:{image:'Images',video:'Video',chat:'Chat',workshop:'Workshop',gallery:'Gallery',account:'Account',settings:'Settings',close:'Close',ok:'OK',cancel:'Cancel',save:'Save',
  theme:'Appearance',themes:{auto:'System',light:'Light',dark:'Dark'},language:'Language',notify:'Notify when done',notifyHint:'When an image or video is ready',notifyBlocked:'Notifications are blocked by the system or browser',accountHint:'Kaggle account, key and idle release',open:'Open',
  version:'Version',shortcuts:'Shortcuts',shortcutsHint:'Ctrl / ⌘ + Enter generates · Enter sends · Esc closes',imageTask:'Generating an image',videoTask:'Generating a video',workshopTask:{abliterate:'Abliterating a model',lora:'Fine-tuning a model'},workshopDone:'Your model is ready',workshopFailed:'The workshop run did not finish',queued:n=>`${n} queued`,waiting:'Waiting to start',
  doneOne:{image:'Your image is ready',video:'Your video is ready'},doneMany:n=>`${n} tasks finished`,failed:n=>`${n} tasks did not succeed`,view:'View',askNotify:'Notify you when it is done?',enable:'Turn on',copy:'Copy',copied:'Copied',dropHere:'Drop to add'}};
const ICONS={workshop:'M9 3h6M10 3v6L4.8 18a2 2 0 0 0 1.8 3h10.8a2 2 0 0 0 1.8-3L14 9V3M7.5 14.5h9',image:'M4 5h16v14H4zM4 16l5-5 4 4 2.5-2.5L20 17M15.5 9h.01',video:'M4 6h11v12H4zM15 10.5l5-3v9l-5-3',chat:'M4 5h16v11H10l-5 4v-4H4z',gallery:'M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z',
 settings:'M4 7h9M17 7h3M4 17h3M11 17h9M13 7a2 2 0 1 0 4 0 2 2 0 1 0-4 0M7 17a2 2 0 1 0 4 0 2 2 0 1 0-4 0',account:'M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8zM4.5 20a7.5 7.5 0 0 1 15 0',
 close:'M6 6l12 12M18 6L6 18',plus:'M12 5v14M5 12h14',send:'M12 19V5M6 11l6-6 6 6',stop:'M7 7h10v10H7z',copy:'M9 9h11v11H9zM5 15H4V4h11v1',retry:'M20 11a8 8 0 1 0-2.3 6.3M20 5v6h-6',edit:'M4 20l1-4L16 5l3 3L8 19zM14 7l3 3',
 trash:'M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13',download:'M12 4v11M7 11l5 5 5-5M5 20h14',file:'M6 3h8l4 4v14H6zM14 3v4h4',search:'M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14zM20 20l-4-4',menu:'M4 7h16M4 12h16M4 17h16',more:'M6 12h.01M12 12h.01M18 12h.01',down:'M6 9l6 6 6-6',
 upload:'M12 16V5M7 9l5-5 5 5M5 20h14',spark:'M12 3l2.2 6.8L21 12l-6.8 2.2L12 21l-2.2-6.8L3 12l6.8-2.2z',pin:'M9 4h6l-1 6 3 3H7l3-3zM12 13v7'};

// ---- Markdown: text -> blocks -> DOM. No HTML from the text is ever parsed. ----
function inline(text){
 const out=[];let rest=text;
 const push=value=>{if(!value)return;const last=out[out.length-1];if(last&&last.type==='text')last.text+=value;else out.push({type:'text',text:value})};
 const pattern=/(`+)([\s\S]*?[^`])\1(?!`)|\*\*(?=\S)([\s\S]*?\S)\*\*|~~(?=\S)([\s\S]*?\S)~~|\*(?=[^\s*])([^*\n]*?[^\s*])\*(?!\*)|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)|(https?:\/\/[^\s<>()"'，。；、）】]+)/;
 for(let guard=0;rest&&guard<20000;guard++){
  const m=pattern.exec(rest);if(!m){push(rest);break}
  push(rest.slice(0,m.index));
  if(m[1])out.push({type:'code',text:m[2].replace(/^ (.*) $/,'$1')});
  else if(m[3]!==undefined)out.push({type:'strong',children:inline(m[3])});
  else if(m[4]!==undefined)out.push({type:'del',children:inline(m[4])});
  else if(m[5]!==undefined)out.push({type:'em',children:inline(m[5])});
  else if(m[7])out.push({type:'link',href:m[7],children:[{type:'text',text:m[6]}]});
  else{const url=m[8].replace(/[.,;:!?]+$/,'');out.push({type:'link',href:url,children:[{type:'text',text:url}]});rest=rest.slice(m.index+url.length);continue}
  rest=rest.slice(m.index+m[0].length);
 }
 return out;
}
// Escaped pipes are set aside; a lookbehind would stop older WebKit from loading this file.
const splitRow=line=>line.trim().replace(/\\\|/g,'\u0001').replace(/^\||\|$/g,'').split('|').map(cell=>cell.trim().replace(/\u0001/g,'|'));
const LIST=/^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;
function parseMarkdown(text){
 const lines=String(text).replace(/\r\n?/g,'\n').split('\n'),blocks=[];let i=0;
 while(i<lines.length){
  const line=lines[i];let m;
  if(!line.trim()){i++;continue}
  if(m=/^(\s*)(`{3,}|~{3,})\s*([^`\s]*)[^`]*$/.exec(line)){
   const body=[],end=new RegExp('^\\s*'+m[2][0]+'{'+m[2].length+',}\\s*$');i++;
   while(i<lines.length&&!end.test(lines[i]))body.push(lines[i++].replace(new RegExp('^\\s{0,'+m[1].length+'}'),''));
   i++;blocks.push({type:'code',lang:m[3],text:body.join('\n')});continue;
  }
  if(m=/^\s{0,3}(#{1,6})\s+(.*?)\s*#*$/.exec(line)){blocks.push({type:'heading',level:m[1].length,children:inline(m[2])});i++;continue}
  if(/^\s{0,3}([-*_])(\s*\1){2,}\s*$/.test(line)){blocks.push({type:'rule'});i++;continue}
  if(/^\s*>/.test(line)){const body=[];while(i<lines.length&&/^\s*>/.test(lines[i]))body.push(lines[i++].replace(/^\s*>\s?/,''));blocks.push({type:'quote',blocks:parseMarkdown(body.join('\n'))});continue}
  if(line.includes('|')&&i+1<lines.length&&/^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/.test(lines[i+1])&&lines[i+1].includes('-')&&splitRow(line).length===splitRow(lines[i+1]).length){
   const head=splitRow(line).map(inline),rows=[];i+=2;
   while(i<lines.length&&lines[i].includes('|')&&lines[i].trim())rows.push(splitRow(lines[i++]).slice(0,head.length).map(inline));
   blocks.push({type:'table',head,rows});continue;
  }
  if(m=LIST.exec(line)){
   const indent=m[1].length,ordered=/\d/.test(m[2]),items=[],start=ordered?parseInt(m[2],10):1;
   while(i<lines.length){
    const n=LIST.exec(lines[i]);
    if(!n||n[1].length>indent+1||n[1].length<indent||/\d/.test(n[2])!==ordered)break;
    const body=[n[3]];i++;
    // Deeper or continued lines belong to this item.
    while(i<lines.length){
     const next=LIST.exec(lines[i]);
     if(next&&next[1].length<=indent+1)break;
     if(!lines[i].trim()){const after=lines[i+1]||'';if(!/^\s{2,}\S/.test(after)||(/^\s*/.exec(after)[0].length<=indent))break}
     else if(!next&&!/^\s/.test(lines[i])&&(!body[body.length-1].trim()||/^(#{1,6}\s|`{3}|>|\|)/.test(lines[i])))break;
     body.push(lines[i].replace(new RegExp('^\\s{0,'+(indent+(ordered?3:2))+'}'),''));i++;
    }
    items.push(parseMarkdown(body.join('\n')));
    let blank=i;while(blank<lines.length&&!lines[blank].trim())blank++;
    const again=blank>i&&LIST.exec(lines[blank]||'');if(again&&again[1].length>=indent&&again[1].length<=indent+1&&/\d/.test(again[2])===ordered)i=blank;
   }
   blocks.push({type:'list',ordered,start,items});continue;
  }
  const body=[line];i++;
  while(i<lines.length&&lines[i].trim()&&!/^\s*(`{3,}|~{3,}|#{1,6}\s|>)/.test(lines[i])&&!LIST.test(lines[i]))body.push(lines[i++]);
  blocks.push({type:'paragraph',children:inline(body.join('\n').trim())});
 }
 return blocks;
}
function node(tag,attributes,...children){
 const element=document.createElement(tag);
 for(const [key,value] of Object.entries(attributes||{})){
  if(value===undefined||value===null||value===false)continue;
  if(key==='class')element.className=value;else if(key.startsWith('on'))element[key]=value;else element.setAttribute(key,value===true?'':value);
 }
 element.append(...children.flat().filter(child=>child!==null&&child!==undefined&&child!==false));
 return element;
}
const inlineNodes=parts=>parts.map(part=>part.type==='text'?document.createTextNode(part.text):part.type==='code'?node('code',null,part.text):
 part.type==='link'?node('a',{href:part.href,target:'_blank',rel:'noopener noreferrer'},inlineNodes(part.children)):node(part.type,null,inlineNodes(part.children)));
function blockNodes(blocks){
 return blocks.map(block=>{
  switch(block.type){
   case 'code':{
    const button=node('button',{type:'button'},t().copy);button.onclick=()=>copy(block.text,button);
    return node('div',{class:'code'},node('header',null,node('span',null,block.lang||'text'),button),node('pre',null,node('code',null,block.text)));}
   case 'heading':return node(block.level<=2?'h3':block.level===3?'h4':'h5',null,inlineNodes(block.children));
   case 'rule':return node('hr');
   case 'quote':return node('blockquote',null,blockNodes(block.blocks));
   case 'table':return node('div',{class:'table'},node('table',null,node('thead',null,node('tr',null,block.head.map(cell=>node('th',null,inlineNodes(cell))))),
     node('tbody',null,block.rows.map(row=>node('tr',null,row.map(cell=>node('td',null,inlineNodes(cell))))))));
   case 'list':return node(block.ordered?'ol':'ul',block.ordered&&block.start!==1?{start:block.start}:null,block.items.map(item=>
     node('li',null,item.length&&item[0].type==='paragraph'?[...inlineNodes(item[0].children),...blockNodes(item.slice(1))]:blockNodes(item))));
   default:{const p=node('p');block.children.length&&p.append(...inlineNodes(block.children).flatMap(child=>child.nodeType===3&&child.nodeValue.includes('\n')?child.nodeValue.split('\n').flatMap((part,k)=>k?[document.createElement('br'),part]:[part]):[child]));return p}
  }
 });
}
function markdown(text){return node('div',{class:'md'},blockNodes(parseMarkdown(text)))}

// ---- Preferences ----
function read(key){try{return localStorage.getItem(key)}catch{return null}}
function write(key,value){try{value===null?localStorage.removeItem(key):localStorage.setItem(key,value)}catch{}}
const lang=()=>read('cc-media-language')==='en'?'en':'zh';
const t=()=>TEXT[lang()];
const CC={parseMarkdown,read,write,lang};
root.CC=CC;
if(typeof document==='undefined'||!document.documentElement||!document.addEventListener)return;

const android=/CCMediaStudioAndroid/.test(navigator.userAgent);
const systemDark=root.matchMedia('(prefers-color-scheme: dark)');
function applyTheme(){
 const choice=read('cc-media-theme'),dark=choice==='dark'||(choice!=='light'&&(root.CCAndroid&&root.CCAndroid.systemDark?root.CCAndroid.systemDark():systemDark.matches));
 document.documentElement.dataset.theme=dark?'dark':'light';
 try{root.CCAndroid&&root.CCAndroid.theme&&root.CCAndroid.theme(dark)}catch{}
}
applyTheme();systemDark.addEventListener('change',applyTheme);root.addEventListener('cc-system-theme',applyTheme);
root.addEventListener('storage',event=>{if(event.key==='cc-media-theme')applyTheme()});

function icon(name){
 const svg=document.createElementNS('http://www.w3.org/2000/svg','svg'),path=document.createElementNS('http://www.w3.org/2000/svg','path');
 svg.setAttribute('viewBox','0 0 24 24');svg.setAttribute('class','icon');svg.setAttribute('aria-hidden','true');path.setAttribute('d',ICONS[name]||'');svg.append(path);return svg;
}
async function copy(text,button){
 let done=false;
 try{await navigator.clipboard.writeText(text);done=true}
 catch{const area=node('textarea',{style:'position:fixed;opacity:0'});area.value=text;(document.querySelector('dialog[open]')||document.body).append(area);area.select();try{done=document.execCommand('copy')}catch{}area.remove()}
 if(done&&button){const old=[...button.childNodes];button.replaceChildren(t().copied);setTimeout(()=>button.replaceChildren(...old),1400)}
 return done;
}
let toasts;
function toast(message,{kind='',label,onclick,href,seconds=5}={}){
 if(!toasts){toasts=node('div',{class:'cc-toasts',role:'status','aria-live':'polite','data-cc':true});document.body.append(toasts)}
 const item=node('div',{class:'cc-toast '+kind},node('span',null,message)),close=()=>item.remove();
 if(label)item.append(href?node('a',{class:'button',href},label):node('button',{type:'button',onclick:()=>{close();onclick()}},label));
 item.append(node('button',{type:'button',class:'quiet','aria-label':t().close,onclick:close},'×'));
 toasts.append(item);while(toasts.children.length>4)toasts.firstChild.remove();
 if(seconds)setTimeout(close,seconds*1000);
 return close;
}
function dialog(title,content,buttons=[]){
 const box=node('dialog',{'data-cc':true,'aria-label':title},node('div',{class:'dialog-head'},node('h2',null,title),node('button',{type:'button',class:'quiet icon-button','aria-label':t().close,onclick:()=>box.close()},icon('close'))),content,
  buttons.length?node('div',{class:'dialog-foot'},buttons):null);
 box.addEventListener('click',event=>{if(event.target===box)box.close()});box.addEventListener('close',()=>box.remove());
 document.body.append(box);box.showModal();return box;
}
function ask(title,content,{ok,danger,focus,value}={}){
 return new Promise(resolve=>{
  let answer=null;
  const accept=node('button',{type:'button',class:danger?'danger':'primary',onclick:()=>{answer=value?value():true;box.close()}},ok||t().ok);
  const box=dialog(title,content,[node('button',{type:'button',onclick:()=>box.close()},t().cancel),accept]);
  box.addEventListener('close',()=>resolve(answer));(focus||accept).focus();
  if(focus)focus.onkeydown=event=>{if(event.key==='Enter'&&!event.isComposing){event.preventDefault();accept.click()}};
 });
}
const confirmBox=(title,message,options)=>ask(title,node('p',{style:'margin:0;white-space:pre-wrap'},message),options).then(Boolean);
function promptBox(title,value){const input=node('input',{maxlength:80,'aria-label':title});input.value=value||'';return ask(title,input,{ok:t().save,focus:input,value:()=>input.value.trim()})}
function lightbox(src){
 const box=node('dialog',{class:'cc-lightbox','data-cc':true},node('img',{src,alt:''}));box.onclick=()=>box.close();box.addEventListener('close',()=>box.remove());document.body.append(box);box.showModal();
}
// Android's back button: close the topmost dialog or panel; false when there is none.
function back(){
 const open=[...document.querySelectorAll('dialog[open]')].pop();if(open){open.close();return true}
 for(const panel of document.querySelectorAll('[data-back]'))if(panel.offsetParent!==null||getComputedStyle(panel).position==='fixed'&&getComputedStyle(panel).display!=='none'&&!panel.hidden){panel.dispatchEvent(new Event('cc-back'));return true}
 return false;
}
// Files dropped anywhere on the page, or pasted.
function files(handler){
 let depth=0;const has=event=>event.dataTransfer&&[...event.dataTransfer.types].includes('Files');
 const over=value=>{document.body.classList.toggle('cc-over',value);document.body.dataset.drop=t().dropHere};
 addEventListener('dragenter',event=>{if(has(event)){event.preventDefault();depth++;over(true)}});
 addEventListener('dragover',event=>{if(has(event))event.preventDefault()});
 addEventListener('dragleave',event=>{if(has(event)&&--depth<=0){depth=0;over(false)}});
 addEventListener('drop',event=>{if(!has(event))return;event.preventDefault();depth=0;over(false);if(event.dataTransfer.files.length)handler([...event.dataTransfer.files],event)});
 addEventListener('paste',event=>{const list=[...(event.clipboardData?.files||[])];if(list.length){event.preventDefault();handler(list,event)}});
}

// ---- Notifications ----
const canNotify=()=>!!(root.CCAndroid&&root.CCAndroid.notify)||'Notification' in root;
const notifyOn=()=>read('cc-media-notify')==='on'&&(!!(root.CCAndroid&&root.CCAndroid.notify)||('Notification' in root&&Notification.permission==='granted'));
async function enableNotify(){
 if(!(root.CCAndroid&&root.CCAndroid.notify)){
  if(!('Notification' in root)||(await Notification.requestPermission())!=='granted'){toast(t().notifyBlocked,{kind:'error'});return false}
 }
 write('cc-media-notify','on');return true;
}
function notify(message,href){
 if(!notifyOn())return;
 try{
  if(root.CCAndroid&&root.CCAndroid.notify){root.CCAndroid.notify('CC Media Studio',message);return}
  const item=new Notification('CC Media Studio',{body:message});item.onclick=()=>{root.focus();if(href)location.href=href;item.close()};
 }catch{}
}
// Offered once, when the first long job starts.
function offerNotify(){
 if(!canNotify()||read('cc-media-notify')!==null)return;
 write('cc-media-notify','off');toast(t().askNotify,{label:t().enable,onclick:enableNotify,seconds:15});
}

// ---- Running task, on every page ----
let pollTimer,pills=[],title='';
const session=()=>(document.querySelector('meta[name=cc-session]')||{}).content||'';
const watched=()=>{try{const value=JSON.parse(read('cc.media.watched')||'[]');return Array.isArray(value)?value:[]}catch{return []}};
const ended={complete:0,failed:0,kind:null};
function percentOf(job){return job.phase==='generating'&&job.steps>0?100*job.step/job.steps:typeof job.percent==='number'?job.percent:null}
function showTask(data){
 const model=data&&data.workshop&&['starting','running','stopping'].includes(data.workshop.state)?data.workshop:null;
 const job=data&&data.active||model&&{media_type:'workshop',kind:model.kind,state:'running',message:model.message,percent:model.percent};
 for(const pill of pills)pill.hidden=!job;
 if(title===''&&document.title)title=document.title;
 if(!job){if(title)document.title=title;return}
 const name=job.media_type==='workshop'?t().workshopTask[job.kind]:job.media_type==='video'?t().videoTask:t().imageTask,percent=percentOf(job);
 const detail=[job.state==='queued'?t().waiting:lang()==='zh'?job.message:null,percent!==null?Math.round(percent)+'%':null,data.pending>1?t().queued(data.pending-1):null].filter(Boolean).join(' · ');
 for(const pill of pills){
  pill.href=job.media_type==='workshop'?'/train':job.media_type==='video'?'/video':'/';
  const bar=node('div',percent===null?{class:'indeterminate'}:null);if(percent!==null)bar.style.width=Math.min(100,percent)+'%';
  pill.replaceChildren(node('b',null,percent!==null&&pill.dataset.short?Math.round(percent)+'%':name),node('span',null,detail||'…'),node('div',{class:'track'},bar));
 }
 document.title=(percent!==null?Math.round(percent)+'% · ':'● ')+title;
}
function announce(pending){
 if(pending||!(ended.complete+ended.failed))return;
 const count=ended.complete,kind=ended.kind,href=count===1?'/gallery':'/gallery';
 const message=count?(count===1?t().doneOne[kind]||t().doneOne.image:t().doneMany(count)):t().failed(ended.failed);
 // The page that started the job already shows its result.
 const here=document.visibilityState==='visible'&&location.pathname===(kind==='video'?'/video':'/');
 if(document.visibilityState!=='visible')notify(message,href);
 if(!here)toast(message,{kind:count?'ok':'error',label:t().view,href:count?href:(kind==='video'?'/video':'/'),seconds:12});
 ended.complete=ended.failed=0;ended.kind=null;root.dispatchEvent(new Event('cc-task-done'));
}
async function poll(){
 clearTimeout(pollTimer);let wait=20000;
 if(session())try{
  const ids=watched(),response=await fetch('/activity'+(ids.length?'?watch='+ids.join(','):''),{headers:{'X-Local-Session':session()}});
  if(response.ok){
   const data=await response.json(),left=new Set(watched());
   if(data.active){left.add(data.active.job_id);wait=3000}
   for(const [id,job] of Object.entries(data.watched)){
    if(job.state==='queued'||job.state==='running'){wait=3000;continue}
    // Another open window may have reported this one already.
    if(!left.delete(id))continue;
    if(job.state==='complete')ended.complete++;else if(job.state==='error'||job.state==='interrupted')ended.failed++;else continue;
    ended.kind=job.media_type;
   }
   write('cc.media.watched',left.size?JSON.stringify([...left].slice(-32)):null);
   const model=data.workshop;
   if(model&&['starting','running','stopping'].includes(model.state))wait=3000;
   // Another open window may have reported this run already.
   else if(model&&read('cc.media.workshop')===model.id){
    write('cc.media.workshop',null);
    if(model.state!=='cancelled'){
     const good=model.state==='complete',message=good?t().workshopDone:t().workshopFailed;
     if(document.visibilityState!=='visible')notify(message,'/train');
     if(!(document.visibilityState==='visible'&&location.pathname==='/train'))toast(message,{kind:good?'ok':'error',label:t().view,href:'/train',seconds:12});
    }
   }
   showTask(data);announce(data.pending);
  }
 }catch{}
 pollTimer=setTimeout(poll,wait);
}
function watch(id){const ids=new Set(watched());ids.add(id);write('cc.media.watched',JSON.stringify([...ids].slice(-32)));offerNotify();clearTimeout(pollTimer);pollTimer=setTimeout(poll,800)}

function watchWorkshop(id){write('cc.media.workshop',id);offerNotify();clearTimeout(pollTimer);pollTimer=setTimeout(poll,800)}

// ---- Navigation and settings ----
function setLanguage(value){
 write('cc-media-language',value);
 // Every page keeps its own (hidden) language select; tell it.
 for(const select of document.querySelectorAll('select[data-language]')){select.value=value;select.dispatchEvent(new Event('change'))}
 build();poll();
}
function settings(){
 const row=(label,hint,control)=>node('div',{class:'cc-setting'},node('div',null,label,hint?node('small',null,hint):null),control);
 const choose=(options,value,onchange)=>{const select=node('select',null,Object.entries(options).map(([key,name])=>node('option',{value:key},name)));select.value=value;select.onchange=()=>onchange(select.value);return select};
 const toggle=node('input',{type:'checkbox','aria-label':t().notify});toggle.checked=notifyOn();toggle.disabled=!canNotify();
 toggle.onchange=async()=>{if(toggle.checked)toggle.checked=await enableNotify();else write('cc-media-notify','off')};
 const version=node('span',{class:'muted'},'…');fetch('/health').then(r=>r.json()).then(d=>{version.textContent=d.version}).catch(()=>{});
 const box=dialog(t().settings,node('div',null,
  row(t().account,t().accountHint,node('a',{class:'button',href:'/?account=1&back='+encodeURIComponent(location.pathname)},t().open)),
  row(t().theme,'',choose(t().themes,read('cc-media-theme')||'auto',value=>{write('cc-media-theme',value);applyTheme()})),
  row(t().language,'',choose({zh:'简体中文',en:'English'},lang(),value=>{box.close();setLanguage(value)})),
  row(t().notify,canNotify()?t().notifyHint:t().notifyBlocked,toggle),
  android?null:row(t().shortcuts,t().shortcutsHint,''),row(t().version,'',version)));
}
function build(){
 for(const old of document.querySelectorAll('.cc-side,.cc-top'))old.remove();
 const brand=()=>node('a',{class:'cc-brand',href:'/'},node('span',{class:'cc-mark'},node('i'),node('i'),node('i'),node('i')),'CC Media Studio');
 const links=[['image','/'],['video','/video'],['chat','/chat'],['workshop','/train'],['gallery','/gallery']].map(([name,href])=>node('a',{class:'cc-link',href,'aria-current':location.pathname===href?'page':null},icon(name),t()[name]));
 const pill=short=>node('a',{class:'cc-task',hidden:true,href:'/','data-short':short});
 const side=pill(null),top=pill('1');pills=[side,top];
 document.body.prepend(node('header',{class:'cc-top','data-cc':true},brand(),top,node('button',{type:'button',class:'quiet icon-button','aria-label':t().settings,onclick:settings},icon('settings'))),
  node('nav',{class:'cc-side','data-cc':true,'aria-label':'CC Media Studio'},brand(),links,node('div',{class:'cc-foot'},side,node('button',{type:'button',class:'cc-link',onclick:settings},icon('settings'),t().settings))));
}
function start(){
 for(const slot of document.querySelectorAll('[data-icon]'))slot.prepend(icon(slot.dataset.icon));
 build();
 for(const select of document.querySelectorAll('select[data-language]'))if(select.value!==lang()){select.value=lang();select.dispatchEvent(new Event('change'))}
 poll();document.addEventListener('visibilitychange',()=>{if(document.visibilityState==='visible')poll()});
}
Object.assign(CC,{android,icon,node,copy,toast,dialog,back,confirm:confirmBox,prompt:promptBox,lightbox,files,watch,watchWorkshop,markdown,settings,headers:()=>({'X-Local-Session':session()})});
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',start);else start();
})(typeof window!=='undefined'?window:globalThis);
