// Event and persistence smoke test using a tiny DOM double, not a layout test.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
class Element {
  constructor(){this.style={};this.value='';this.dataset={};this.childNodes=[];this.classList={add(){},remove(){},toggle(){},contains(){return false;}};}
  prepend(x){this.childNodes.unshift(x);}
  append(...args){this.childNodes.push(...args);}
  appendChild(x){this.append(x);return x;}
  get firstChild(){return this.childNodes[0];}
  replaceChildren(...args){this.childNodes=args;}
  setAttribute(){}
  addEventListener(){}
  querySelector(){return new Element();}
}
const html=fs.readFileSync('web/index.html','utf8');
const all=new Map([...html.matchAll(/ id="([^"]+)"/g)].map(m=>['#'+m[1],new Element()]));
const storage=new Map();
global.document={body:new Element(),createElement:tag=>Object.assign(new Element(),{tag}),createTextNode:String,
  createDocumentFragment:()=>new Element(),querySelector:key=>all.get(key)||null,querySelectorAll:()=>[],addEventListener(){}};
global.window=global;global.requestAnimationFrame=f=>f();
global.localStorage={getItem:k=>storage.get(k)||null,setItem:(k,v)=>storage.set(k,v)};
let count=0;
global.fetch=async(url,opts)=>{
  if(url==='/health')return Response.json({ai_configured:true,documents:1,chunks:4,voice:{stt:{ready:true}}});
  assert.equal(url,'/chat/stream');
  if(count++)assert.equal(JSON.parse(opts.body).history.length,2);
  const stream=[{type:'stage',seconds:0,label:'start'},{type:'delta',text:'سلام'},
    {type:'done',seconds:1,result:{answer:'سلام **دوست**',sources:[],via:'direct'}}].map(x=>JSON.stringify(x)+'\n').join('');
  const bytes=new TextEncoder().encode(stream);
  return new Response(new ReadableStream({start(c){for(const b of bytes)c.enqueue(Uint8Array.of(b));c.close();}}));
};
all.get('#scope').value='auto';
for(const script of ['vendor/marked','markdown','live','app'])vm.runInThisContext(fs.readFileSync('web/'+script+'.js','utf8'));
(async()=>{
  await sendText('اول');await sendText('دوم');
  const items=JSON.parse(storage.get('sandyar.chat.sessions'))[0].messages;
  assert.equal(items.length,4);assert.equal(items[3].steps[0].label,'start');
  assert.equal(items[3].text,'سلام **دوست**');
  console.log('PASS JS mock DOM, byte-split UTF-8, streaming, history, trace, persistence');
})().catch(e=>{console.error(e);process.exitCode=1;});
const box=new Element();
renderAnswer(box,'# hi\n\n- **bold**\n- *italics*\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n~~~py\nx=1\n~~~\n\n<img onerror=bad> [x](javascript:alert) [S1]',[{document:'a.pdf',page:1}]);
function tags(x){return x.childNodes?[x.tag,...x.childNodes.flatMap(tags)]:[];}
const seen=tags(box);
for(const tag of ['table','em','li','strong','code','h2','button'])assert(seen.includes(tag),tag);
assert(!seen.includes('img')&&!seen.includes('a'));
console.log('PASS Markdown table, emphasis, list, heading, code, blocked raw HTML and unsafe link');
