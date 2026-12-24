'use strict';
const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const read=name=>fs.readFileSync(path.join(__dirname,'..',name),'utf8');
const context=vm.createContext({});vm.runInContext(read('ui_shared.js'),context);
const parse=text=>JSON.parse(JSON.stringify(context.CC.parseMarkdown(text)));
const flat=parts=>parts.map(p=>p.text??flat(p.children)).join('');

test('blocks: headings, code, lists, tables and quotes',()=>{
 const blocks=parse('# 标题\n\n段落 **粗** `a*b*`\n\n```py\nx = 1\n# not a heading\n```\n\n| a | b |\n|---|:-:|\n| 1 | x \\| y |\n\n> 引用\n\n3. 三\n4. 四');
 assert.deepEqual(blocks.map(b=>b.type),['heading','paragraph','code','table','quote','list']);
 assert.equal(blocks[2].text,'x = 1\n# not a heading');assert.equal(blocks[2].lang,'py');
 assert.equal(flat(blocks[3].rows[0][1]),'x | y');
 assert.equal(blocks[5].start,3);assert.equal(blocks[5].items.length,2);
 assert.deepEqual(blocks[1].children.map(c=>c.type),['text','strong','text','code']);
});
test('nested lists stay nested and loose lists stay one list',()=>{
 const nested=parse('- a\n  - b\n  - c\n- d');
 assert.equal(nested.length,1);assert.equal(nested[0].items.length,2);assert.equal(nested[0].items[0][1].items.length,2);
 assert.equal(parse('1. a\n\n2. b\n\n3. c')[0].items.length,3);
});
test('an unfinished reply still renders: open fence, open emphasis, half a table',()=>{
 assert.deepEqual(parse('```js\nlet a')[0],{type:'code',lang:'js',text:'let a'});
 assert.equal(flat(parse('**half')[0].children),'**half');
 assert.equal(parse('| a | b |')[0].type,'paragraph');
});
test('only http links become links, and HTML stays text',()=>{
 const links=text=>JSON.stringify(parse(text)).match(/"href":"[^"]*"/g)||[];
 assert.deepEqual(links('[x](javascript:alert(1)) [y](data:text/html,a)'),[]);
 assert.deepEqual(links('见 https://example.com/a。[z](https://b.c/)'),['"href":"https://example.com/a"','"href":"https://b.c/"']);
 assert.equal(flat(parse('<img src=x onerror=alert(1)>')[0].children),'<img src=x onerror=alert(1)>');
 assert.doesNotMatch(read('ui_shared.js'),/innerHTML|insertAdjacentHTML|document\.write/);
});
test('long input is parsed quickly',()=>{
 const started=Date.now();
 for(const text of ['*'.repeat(20000),'['.repeat(20000),'`'.repeat(20001),'a **b '.repeat(5000),'- x\n'.repeat(5000),'|'.repeat(20000)+'\n|-|'])parse(text);
 assert.ok(Date.now()-started<4000,`${Date.now()-started} ms`);
});
test('every page loads the shared shell, and its language select is wired to it',()=>{
 for(const name of ['easy_ui.html','video_ui.html','gallery_ui.html','chat_ui.html']){
  const html=read(name);
  assert.match(html,/<script src="\/assets\/ui_shared\.js"><\/script>/);assert.match(html,/href="\/assets\/ui_shared\.css"/);
  assert.match(html,/<meta name="cc-session" content="__NONCE__">/);assert.match(html,/<select id="\w+" data-language hidden/);
 }
});
