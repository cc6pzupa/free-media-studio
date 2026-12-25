// Model workshop page: both languages are complete, and the form sends what the server expects.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),test=require('node:test'),vm=require('node:vm');
const html=fs.readFileSync(path.join(__dirname,'..','train_ui.html'),'utf8'),script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
function page(checked={}){
 const elements={};
 const element=id=>elements[id]||(elements[id]={id,value:'',textContent:'',hidden:false,checked:false,style:{},clientWidth:700,setAttribute(){},replaceChildren(){},append(){},querySelectorAll:()=>[],addEventListener(){}});
 const document={readyState:'loading',addEventListener(){},getElementById:element,querySelectorAll:()=>[],querySelector:s=>{const m=/name=(\w+)/.exec(s);return m?{value:checked[m[1]]}:null},documentElement:{}};
 const context=vm.createContext({document,CC:{},setTimeout,clearTimeout,fetch:async()=>({ok:true,json:async()=>({})}),addEventListener(){},innerWidth:1200});
 vm.runInContext(script,context);return {element,run:code=>vm.runInContext(code,context)};
}
test('both languages have the same texts, and every label in the page has one',()=>{
 const {run}=page(),keys=lang=>run(`JSON.stringify([Object.keys(TEXT.${lang}),Object.keys(TEXT.${lang}.phases),Object.keys(TEXT.${lang}.levels)])`);
 const sorted=text=>JSON.parse(text).map(list=>list.sort());
 assert.deepEqual(sorted(keys('zh')),sorted(keys('en')));
 const names=new Set(JSON.parse(keys('zh'))[0]);
 for(const [,name] of html.matchAll(/data-t="(\w+)"/g))assert.ok(names.has(name),name);
 for(const [,name] of script.matchAll(/\bt\(\)\.(\w+)/g))assert.ok(names.has(name),name);
});
test('every phase the Kaggle side reports has a place in the steps',()=>{
 const remote=fs.readFileSync(path.join(__dirname,'..','remote_workshop.py'),'utf8'),{run}=page();
 const flow=new Set(JSON.parse(run('JSON.stringify(Object.values(FLOW).flat())')));
 for(const [,phase] of remote.matchAll(/self\.phase\('(\w+)'/g))assert.ok(flow.has(phase)||['baseline','load'].includes(phase),phase);
});
test('abliteration form',()=>{
 const {element,run}=page({mode:'all'});
 element('model').value=' Qwen/Qwen3-8B ';element('quant').value='Q4_K_M';element('strength').value='0.8';element('math').checked=true;element('hard').value='a\n\n b ';
 assert.deepEqual(JSON.parse(run('JSON.stringify(payload())')),{kind:'abliterate',model:'Qwen/Qwen3-8B',quant:'Q4_K_M',where:'kaggle',mode:'all',strength:.8,test_math:true,extra_refused:['a','b'],extra_normal:[]});
});
test('fine-tuning form',()=>{
 const {element,run}=page({level:'strong'});
 element('model').value='m';element('quant').value='Q8_0';element('epochs').value='4';element('maxLength').value='1024';element('name').value='bot';
 assert.deepEqual(JSON.parse(run("tab='lora';data='x';JSON.stringify(payload())")),{kind:'lora',model:'m',quant:'Q8_0',where:'kaggle',name:'bot',data:'x',epochs:4,max_length:1024,test_questions:[],rank:32,rate:3e-4});
});
test('search results leave out models that no longer refuse, except for fine-tuning',()=>{
 const {element,run}=page();
 run("CC.node=(tag,attributes,...children)=>({attributes,children});found={query:'q',models:[{id:'a/b',parameters:8.2e9,bytes:16.4e9,downloads:1200000,uncensored:false},{id:'a/b-abliterated',parameters:8.2e9,bytes:16.4e9,downloads:5,uncensored:true}]}");
 let rows;element('found').replaceChildren=(...list)=>{rows=list};
 run("tab='abliterate';showFound()");assert.equal(rows.length,1);
 rows[0].attributes.onclick();assert.equal(element('model').value,'a/b');assert.equal(rows[0].attributes['aria-pressed'],'true');
 run("tab='lora';showFound()");assert.equal(rows.length,2);
 run("found={query:'q',error:'offline'};showFound()");assert.equal(element('foundTitle').textContent,'offline');assert.equal(element('found').hidden,true);
});
test('a folder on this computer goes to Kaggle unless it should run here',()=>{
 const {element,run}=page({mode:'search',level:'normal'});element('path').value=' /models/a ';element('strength').value='1';element('model').value='m';
 const body=()=>JSON.parse(run('JSON.stringify(payload())'));
 run("source='computer'");assert.equal(body().where,'kaggle');assert.equal(body().path,'/models/a');assert.equal('model' in body(),false);
 run("where='local'");assert.equal(body().where,'local');
 run("tab='lora'");assert.equal(body().where,'kaggle');assert.equal(body().path,'/models/a');
 run("CC.android=true");assert.equal(body().where,'kaggle');assert.equal(body().model,'m');assert.equal('path' in body(),false);
});
