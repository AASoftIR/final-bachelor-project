const $ = (s) => document.querySelector(s);
const chat = $('#chat');
const question = $('#question');
const sendBtn = $('#sendBtn');
const micBtn = $('#micBtn');
const voiceDock = $('#voiceDock');
const voiceState = $('#voiceState');
const meterBars = [...document.querySelectorAll('#meter i')];
const stopAudioBtn = $('#stopAudioBtn');
const ragStatus = $('#ragStatus');
const voiceStatus = $('#voiceStatus');
const docInfo = $('#docInfo');
const activeChatLabel = $('#activeChatLabel');
const settingsPanel = $('#settingsPanel');
const documentsPanel = $('#documentsPanel');
const chatsPanel = $('#chatsPanel');
const chatList = $('#chatList');
const chatSearch = $('#chatSearch');
const scrim = $('#scrim');
const toast = $('#toast');
const autoSpeakEl = $('#autoSpeak');
const handsFreeEl = $('#handsFree');
const voiceSelect = $('#voiceSelect');
const paceEl = $('#pace');
const paceLabel = $('#paceLabel');
const startWaitEl = $('#startWait');
const startWaitLabel = $('#startWaitLabel');
const endPauseEl = $('#endPause');
const endPauseLabel = $('#endPauseLabel');
const modelGuide = $('#modelGuide');
const documentList = $('#documentList');
const docSummary = $('#docSummary');
const uploadZone = $('#uploadZone');
const pdfInput = $('#pdfInput');

// Browser-local conversations and preferences.
const CHAT_STORE_KEY = 'sandyar.chat.sessions';
const ACTIVE_CHAT_KEY = 'sandyar.chat.active';
const SETTINGS_KEY = 'sandyar.preferences';
const MAX_SAVED_MESSAGES = 80;
const MAX_SAVED_CHATS = 30;
const MAX_RENDERED_MESSAGES = 64;

let conversations = [];
let activeChatId = null;
let messages = [];
let recording = false;
let processing = false;
let recorder = null;
let mediaStream = null;
let audioContext = null;
let analyser = null;
let analyserBuffer = null;
let analyseFrame = 0;
let recordChunks = [];
let recordStartedAt = 0;
let lastSpeechAt = 0;
let speechSeen = false;
let speechCandidateAt = 0;
let stopReason = 'manual';
let currentAudio = null;
let handsFreeTimer = null;
let voiceHealth = null;
let docsBusy = false;

const settings = Object.assign({
  autoSpeak: false,
  handsFree: false,
  voice: '',
  voicePicked: false,
  pace: 1.0,
  startWait: 15,
  endPause: 1.8,
}, loadJSON(SETTINGS_KEY, {}));
// Keep user preferences; fresh profiles opt in to automatic speech.

function loadJSON(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
}
function saveSettings(){ localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings)); }
function esc(s=''){ return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[c])); }
function faDigits(value=''){
  return String(value).replace(/[0-9]/g,d=>'۰۱۲۳۴۵۶۷۸۹'[Number(d)]).replace(/\./g,'٫');
}
function faInt(value){ return faDigits(Math.round(Number(value)||0)); }
function faDecimal(value, digits=1){
  const n=Number(value);
  if(!Number.isFinite(n)) return '—';
  return faDigits(n.toFixed(digits));
}
function humanSize(bytes){
  const n=Number(bytes);
  if(!Number.isFinite(n)) return '—';
  if(n < 1024) return `${faInt(n)} بایت`;
  if(n < 1024*1024) return `${faDecimal(n/1024,1)} کیلوبایت`;
  return `${faDecimal(n/(1024*1024),1)} مگابایت`;
}
function cleanAssistantText(text=''){return String(text).trimEnd();}
function cleanForSpeech(text=''){
  return cleanAssistantText(text)
    .replace(/\[S\d+\]/gi,"").replace(/[*#`]/g,"")
    .replace(/^\s*•\s*/gm,'')
    .replace(/^\s*[۰-۹]+[.)-]\s*/gm,'')
    .replace(/\n+/g,'، ')
    .trim();
}
function conciseSources(sources=[]){
  const out=[];
  for(const s of sources){

    out.push({
      source_no:out.length+1, document:s.document,page:s.page,score:s.score,
      excerpt:(s.excerpt || s.text || '').slice(0,520)
    });

  }
  return out;
}
function uid(){
  if(globalThis.crypto?.randomUUID) return crypto.randomUUID();
  return `chat-${Date.now()}-${Math.random().toString(36).slice(2,10)}`;
}
function chatTitleFromText(text=''){
  const one=String(text).replace(/\s+/g,' ').trim();
  if(!one) return 'گفت‌وگوی تازه';
  return one.length>46 ? `${one.slice(0,46).trim()}…` : one;
}
function currentConversation(){ return conversations.find(c=>c.id===activeChatId) || null; }
function normalizeMessage(m={}){
  return {
    role:m.role==='assistant'?'assistant':'user',
    text:m.role==='assistant'?cleanAssistantText(m.text):String(m.text||'').trim(),
    ts:Number(m.ts)||Date.now(),
    confidence:m.confidence, elapsed:m.elapsed,
    sources:conciseSources(m.sources), audio_url:m.audio_url||null,
    steps:m.steps||[], via:m.via||null, answer_kind:m.answer_kind||null, feedback:m.feedback||null,
  };
}
function normalizeConversation(c={}){
  const msgs=Array.isArray(c.messages)?c.messages.map(normalizeMessage).slice(-MAX_SAVED_MESSAGES):[];
  return {
    id:String(c.id||uid()),
    title:String(c.title||chatTitleFromText(msgs.find(m=>m.role==='user')?.text||'')),
    createdAt:Number(c.createdAt)||Date.now(),
    updatedAt:Number(c.updatedAt)||Date.now(),
    pinned:!!c.pinned,
    messages:msgs,
  };
}
function saveConversations(){
  const sorted=[...conversations].sort((a,b)=>(b.pinned-a.pinned)||(b.updatedAt-a.updatedAt));
  const kept=[];
  for(const c of sorted){
    if(kept.length<MAX_SAVED_CHATS || c.pinned || c.id===activeChatId) kept.push(normalizeConversation(c));
  }
  conversations=kept;
  try{
    localStorage.setItem(CHAT_STORE_KEY,JSON.stringify(conversations));
  }catch(err){
    console.warn('Sandyar chat storage was full; compacting history.',err);
    conversations=conversations.slice(0,12).map(c=>({...c,messages:c.messages.slice(-40).map(m=>({...m,sources:conciseSources(m.sources).map(x=>({...x,excerpt:(x.excerpt||'').slice(0,220)}))}))}));
    try{localStorage.setItem(CHAT_STORE_KEY,JSON.stringify(conversations));}catch(e){console.error('Could not persist chat history',e);}
  }
  if(activeChatId) localStorage.setItem(ACTIVE_CHAT_KEY,activeChatId);
}
function saveChat(){
  const c=currentConversation();
  if(!c) return;
  c.messages=messages.slice(-MAX_SAVED_MESSAGES).map(normalizeMessage);
  c.updatedAt=Date.now();
  if((!c.title || c.title==='گفت‌وگوی تازه') && c.messages.some(m=>m.role==='user')){
    c.title=chatTitleFromText(c.messages.find(m=>m.role==='user')?.text||'');
  }
  saveConversations();
  updateActiveChatLabel();recentChats();
  if(chatsPanel?.classList.contains('open')) renderChatList();
}
function createConversation({title='گفت‌وگوی تازه',activate=true,messages:seed=[],pinned=false}={}){
  if((processing||recording)&&activate){showToast('اول ضبط یا پاسخ فعلی را تمام کن، بعد گفت‌وگوی تازه بساز.');return null;}
  const now=Date.now();
  const c={id:uid(),title,createdAt:now,updatedAt:now,pinned,messages:seed.map(normalizeMessage)};
  conversations.unshift(c);
  if(activate){$('#fileScope').value='';$('#fileScope').disabled=false;$('#scope').value='auto';activeChatId=c.id;messages=c.messages;localStorage.setItem(ACTIVE_CHAT_KEY,c.id);}
  saveConversations();
  if(activate){renderChat();updateActiveChatLabel();}
  renderChatList();
  return c;
}
function activateConversation(id){
  if(processing||recording){showToast('اول ضبط یا پاسخ فعلی را تمام کن، بعد گفتگو را عوض کن.');return;}
  const c=conversations.find(x=>x.id===id); if(!c) return;
  stopCurrentAudio();
  $('#fileScope').value='';$('#fileScope').disabled=false;$('#scope').value='auto';
  activeChatId=c.id; messages=c.messages.map(normalizeMessage); c.messages=messages;
  localStorage.setItem(ACTIVE_CHAT_KEY,c.id); saveConversations();
  renderChat(); updateActiveChatLabel(); renderChatList(); closePanels();
}
function restoreChat(){
  const stored=loadJSON(CHAT_STORE_KEY,null);
  conversations=Array.isArray(stored)?stored.map(normalizeConversation):[];
  if(!conversations.length) createConversation({activate:true});
  const preferred=localStorage.getItem(ACTIVE_CHAT_KEY);
  const active=conversations.find(c=>c.id===preferred)||[...conversations].sort((a,b)=>b.updatedAt-a.updatedAt)[0];
  activeChatId=active.id; messages=active.messages.map(normalizeMessage); active.messages=messages;
  saveConversations(); renderChat(); updateActiveChatLabel(); renderChatList();
}
function addMessage(role,text,extra={}){
  const safeText=role==='assistant'?cleanAssistantText(text):String(text||'').trim();
  messages.push({role,text:safeText,ts:Date.now(),...extra,sources:conciseSources(extra.sources)});
  saveChat(); renderChat(true); return messages.length-1;
}
function updateMessage(index,patch){
  if(!messages[index]) return;
  if(patch.text&&messages[index].role==='assistant') patch.text=cleanAssistantText(patch.text);
  Object.assign(messages[index],patch); saveChat(); renderChat(true);
}
function deleteMessage(index){
  if(!messages[index]) return;
  messages.splice(index,1); saveChat(); renderChat(); showToast('پیام حذف شد.');
}
function editUserMessage(index){
  const m=messages[index]; if(!m || m.role!=='user') return;
  question.value=m.text; question.style.height='auto'; question.style.height=Math.min(question.scrollHeight,140)+'px'; question.focus();
  showToast('متن برای ویرایش به کادر پیام منتقل شد.');
}
function updateActiveChatLabel(){
  const c=currentConversation();
  if(activeChatLabel) activeChatLabel.textContent=c?.title||'گفت‌وگوی تازه';
}
function formatChatTime(ts){
  const d=new Date(Number(ts)||Date.now()); const now=new Date();
  if(d.toDateString()===now.toDateString()) return d.toLocaleTimeString('fa-IR',{hour:'2-digit',minute:'2-digit'});
  return d.toLocaleDateString('fa-IR',{month:'short',day:'numeric'});
}
function chatPreview(c){
  const m=[...c.messages].reverse().find(x=>x.text); if(!m) return 'هنوز پیامی ندارد';
  const t=String(m.text).replace(/\s+/g,' ').trim(); return t.length>64?`${t.slice(0,64)}…`:t;
}
function recentChats(){
  const target=$('#recent');target.replaceChildren();
  for(const c of conversations.slice(0,30)){
    const button=document.createElement('button');button.textContent=c.title;
    button.className=c.id===activeChatId?'active':'';
    button.onclick=()=>activateConversation(c.id);target.append(button);
  }
}
function renderChatList(){
  recentChats();
  if(!chatList) return;
  const term=String(chatSearch?.value||'').trim().toLowerCase();
  const rows=[...conversations]
    .filter(c=>!term || c.title.toLowerCase().includes(term) || c.messages.some(m=>m.text?.toLowerCase?.().includes(term)))
    .sort((a,b)=>(b.pinned-a.pinned)||(b.updatedAt-a.updatedAt));
  chatList.innerHTML='';
  if(!rows.length){chatList.innerHTML='<div class="chats-empty">گفت‌وگویی پیدا نشد.</div>';return;}
  rows.forEach(c=>{
    const item=document.createElement('div'); item.className=`chat-item${c.id===activeChatId?' active':''}`;
    const main=document.createElement('button'); main.type='button'; main.className='chat-item-main';
    const title=document.createElement('strong'); title.textContent=`${c.pinned?'★ ':''}${c.title}`;
    const preview=document.createElement('span'); preview.textContent=chatPreview(c);
    const meta=document.createElement('small'); meta.textContent=`${formatChatTime(c.updatedAt)} · ${faInt(c.messages.length)} پیام`;
    main.append(title,preview,meta); main.addEventListener('click',()=>activateConversation(c.id));
    const actions=document.createElement('div'); actions.className='chat-item-actions';
    const pin=document.createElement('button'); pin.type='button'; pin.title=c.pinned?'برداشتن سنجاق':'سنجاق کردن'; pin.textContent=c.pinned?'★':'☆';
    pin.addEventListener('click',e=>{e.stopPropagation();c.pinned=!c.pinned;c.updatedAt=Date.now();saveConversations();renderChatList();});
    const rename=document.createElement('button'); rename.type='button'; rename.title='تغییر نام'; rename.textContent='✎';
    rename.addEventListener('click',e=>{e.stopPropagation();renameConversation(c.id);});
    const duplicate=document.createElement('button'); duplicate.type='button'; duplicate.title='ساخت کپی'; duplicate.textContent='⧉';
    duplicate.addEventListener('click',e=>{e.stopPropagation();duplicateConversation(c.id);});
    const del=document.createElement('button'); del.type='button'; del.title='حذف گفتگو'; del.className='danger'; del.textContent='×';
    del.addEventListener('click',e=>{e.stopPropagation();deleteConversation(c.id);});
    actions.append(pin,rename,duplicate,del); item.append(main,actions); chatList.appendChild(item);
  });
}
function renameConversation(id){
  const c=conversations.find(x=>x.id===id); if(!c) return;
  const value=prompt('نام گفتگو:',c.title); if(value===null) return;
  const next=value.trim(); if(!next) return;
  c.title=next.slice(0,80);c.updatedAt=Date.now();saveConversations();renderChatList();updateActiveChatLabel();
}
function duplicateConversation(id){
  const c=conversations.find(x=>x.id===id); if(!c) return;
  createConversation({title:`${c.title} · کپی`,messages:c.messages,pinned:false,activate:true}); showToast('یک کپی از گفتگو ساخته شد.');
}
function deleteConversation(id){
  if((processing||recording)&&id===activeChatId){showToast('گفتگوی فعال هنگام ضبط یا ساخت پاسخ قابل حذف نیست.');return;}
  const c=conversations.find(x=>x.id===id); if(!c) return;
  if(!confirm(`گفتگوی «${c.title}» حذف شود؟`)) return;
  conversations=conversations.filter(x=>x.id!==id);
  if(!conversations.length){createConversation({activate:true});showToast('گفتگو حذف شد.');return;}
  if(activeChatId===id){const next=[...conversations].sort((a,b)=>b.updatedAt-a.updatedAt)[0];activeChatId=next.id;messages=next.messages;}
  saveConversations();renderChat();renderChatList();updateActiveChatLabel();showToast('گفتگو حذف شد.');
}
function clearCurrentConversation(){
  if(processing||recording){showToast('اول ضبط یا پاسخ فعلی را تمام کن.');return;}
  const c=currentConversation(); if(!c) return;
  if(messages.length && !confirm('همه پیام‌های این گفتگو پاک شوند؟')) return;
  messages=[];c.messages=[];c.updatedAt=Date.now();c.title='گفت‌وگوی تازه';saveChat();renderChat();renderChatList();showToast('پیام‌های گفتگو پاک شد.');
}
function exportCurrentConversation(){
  const c=currentConversation(); if(!c) return;
  const payload={app:'Sandyar',version:'0.1.0',exportedAt:new Date().toISOString(),conversation:c};
  const blob=new Blob([JSON.stringify(payload,null,2)],{type:'application/json;charset=utf-8'});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=`sandyar-${c.title.replace(/[^\p{L}\p{N}]+/gu,'-').slice(0,40)||'chat'}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
function openPdf(filename,page=null){
  const url=`/documents/file/${encodeURIComponent(filename)}${page ? `#page=${Number(page)}` : ''}`;
  window.open(url,'_blank','noopener,noreferrer');
}
function renderSourceCards(wrap,m){
  if(!m.sources?.length) return;
  const refs=document.createElement('div'); refs.className='reference-chips';
  const label=document.createElement('span'); label.className='references-label'; label.textContent='منابع'; refs.appendChild(label);
  m.sources.forEach((s,i)=>{
    const b=document.createElement('button'); b.className='reference-chip'; b.type='button';
    b.textContent=`${faInt(s.source_no || i+1)} · ${s.document} · صفحه ${faInt(s.page)}`;
    b.title=s.document || '';
    b.addEventListener('click',()=>openPdf(s.document,s.page)); refs.appendChild(b);
  });
  wrap.appendChild(refs);

  // Detailed excerpts are created only when requested; hidden source DOM used to be
  // built for every historical message and made long chats needlessly heavy.
  const details=document.createElement('button'); details.className='mini-btn sources-toggle'; details.type='button';
  details.textContent='جزئیات منابع';
  let sourceBox=null;
  details.addEventListener('click',()=>{
    if(!sourceBox){
      sourceBox=document.createElement('div'); sourceBox.className='sources';
      m.sources.forEach((s,i)=>{
        const card=document.createElement('div'); card.className='source-card open';
        const head=document.createElement('div'); head.className='source-head';
        const title=document.createElement('strong'); title.textContent=`${s.document}`;
        const page=document.createElement('span'); page.textContent=`صفحه ${faInt(s.page)}`;
        head.append(title,page);
        const excerpt=document.createElement('div'); excerpt.className='source-excerpt'; excerpt.textContent=s.excerpt||'';
        const open=document.createElement('button'); open.className='mini-btn'; open.type='button'; open.textContent='باز کردن';
        open.addEventListener('click',()=>openPdf(s.document,s.page));
        card.append(head,excerpt,open); sourceBox.appendChild(card);
      });
      wrap.appendChild(sourceBox);
    }
    sourceBox.classList.toggle('open');
    details.textContent=sourceBox.classList.contains('open')?'بستن جزئیات':'جزئیات منابع';
  });
  wrap.appendChild(details);
}

function renderChat(scroll=false){
  chat.replaceChildren();
  if(!messages.length){
    chat.innerHTML='<div class="empty-state"><span class="hero-mark">س</span><strong>دانش، از دل اسناد تو.</strong><span>سؤالت را بنویس، صحبت کن یا یک PDF اینجا رها کن.</span><div class="starter-grid"><button type="button" data-starter="این سند را خلاصه کن.">خلاصهٔ سند</button><button type="button" data-starter="اطلاعات اصلی جدول را با شمارهٔ صفحه توضیح بده.">خواندن جدول</button><button type="button" data-starter="مهم‌ترین نکات این سند چیست؟">نکات کلیدی</button></div></div>';
    for(const b of document.querySelectorAll("[data-starter]")) b.onclick=()=>{question.value=b.dataset.starter;question.focus();};
    return;
  }
  const fragment=document.createDocumentFragment();
  const offset=Math.max(0,messages.length-MAX_RENDERED_MESSAGES);
  if(offset){
    const note=document.createElement('div'); note.className='history-note'; note.textContent=`${faInt(offset)} پیام قدیمی‌تر برای سبک ماندن نما نمایش داده نشده است.`; fragment.appendChild(note);
  }
  messages.slice(offset).forEach((m,localIndex)=>{
    const index=offset+localIndex;
    const wrap=document.createElement('article'); wrap.className=`message ${m.role}`; wrap.dataset.index=index;
    const bubble=document.createElement('div'); bubble.className='bubble'; if(m.steps?.length)wrap.append(trace(m.steps));bubble.dir=m.role==="assistant"?"rtl":"auto";if(m.role==="assistant")renderAnswer(bubble,m.text,m.sources);else bubble.textContent=m.text; wrap.appendChild(bubble);
    const meta=document.createElement('div'); meta.className='message-meta';
    if(m.role==='user' && m.confidence!=null){const c=document.createElement('span');c.className='confidence';c.textContent=`تشخیص ${faInt(m.confidence*100)}٪`;meta.appendChild(c);}
    if(m.elapsed!=null){const e=document.createElement('span');e.textContent=`${faDecimal(m.elapsed,1)} ثانیه`;meta.appendChild(e);}
    if(m.role==='assistant' && m.steps?.length){
      const title=document.createElement('div');title.className='author';title.textContent='سندیار';wrap.prepend(title);
    }
    if(m.via==='direct'){
      const route=document.createElement('span');
      route.textContent='پاسخ مستقیم پایتون · بدون n8n';
      meta.appendChild(route);
    }
    if(meta.childNodes.length) wrap.appendChild(meta);
    const actions=document.createElement('div'); actions.className='message-actions';
    const copy=document.createElement('button'); copy.className='mini-btn';copy.type='button';copy.textContent='کپی';copy.addEventListener('click',async()=>{await navigator.clipboard.writeText(m.text);showToast('پیام کپی شد.');});
    if(m.role==='assistant'){
      const play=document.createElement('button');play.className='mini-btn';play.type='button';play.textContent='پخش';play.addEventListener('click',()=>speakMessage(index,true));
      const good=document.createElement('button');good.type='button';good.className='mini-btn feedback-button';good.textContent='مفید';good.title='پاسخ درست یا مفید بود';
      const bad=document.createElement('button');bad.type='button';bad.className='mini-btn feedback-button';bad.textContent='اشتباه';bad.title='این پاسخ نیاز به اصلاح دارد';
      good.classList.toggle('selected',m.feedback==='good');bad.classList.toggle('selected',m.feedback==='bad');
      good.addEventListener('click',()=>rateAnswer(index,'good'));
      bad.addEventListener('click',()=>rateAnswer(index,'bad'));
      actions.append(play,copy,good,bad);
    }else{
      const edit=document.createElement('button');edit.className='mini-btn';edit.type='button';edit.textContent='ویرایش';edit.addEventListener('click',()=>editUserMessage(index));actions.append(edit,copy);
    }
    const del=document.createElement('button');del.className='mini-btn message-delete';del.type='button';del.textContent='حذف';del.addEventListener('click',()=>deleteMessage(index));actions.appendChild(del);wrap.appendChild(actions);
    if(m.role==='assistant'){renderSourceCards(wrap,m);attachContext(wrap,contextByTime.get(m.ts));}
    fragment.appendChild(wrap);
  });
  chat.appendChild(fragment);
  if(scroll) requestAnimationFrame(()=>{chat.scrollTop=chat.scrollHeight;});
}

async function rateAnswer(index,rating){
  const m=messages[index];if(!m || m.role!=='assistant' || processing)return;
  const preceding=messages.slice(0,index).reverse().find(x=>x.role==='user');
  if(!preceding){showToast('سؤال مرتبط پیدا نشد.');return;}
  const note=rating==='bad' ? prompt('مشکل پاسخ چه بود؟ (اختیاری؛ فقط در همین رایانه ذخیره می‌شود)','') : '';
  if(note===null)return;
  try{
    await jsonRequest('/feedback',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({
      rating,question:preceding.text,answer:m.text,note:note||'',sources:m.sources||[]
    })});
    m.feedback=rating;saveChat();renderChat();showToast('بازخورد در همین دستگاه ذخیره شد.');
  }catch(e){showToast(e.message||'ثبت بازخورد ناموفق بود.');}
}

function showToast(text, ms=3000){
  toast.textContent=text; toast.hidden=false; clearTimeout(showToast.t);
  showToast.t=setTimeout(()=>{toast.hidden=true;},ms);
}
function setVoiceState(kind,text){
  voiceDock.classList.remove('listening','processing','speaking');
  if(kind) voiceDock.classList.add(kind);
  voiceState.textContent=text;
}
function humanError(j, fallback='عملیات با خطا مواجه شد.'){
  const d=j?.detail;
  if(typeof d==='string') return d;
  if(d && typeof d==='object'){
    if(d.debug) console.error('Sandyar backend:',d.debug);
    return d.message || fallback;
  }
  return j?.message || fallback;
}
async function jsonRequest(url, options={}){
  const r=await fetch(url,options); let j={};
  try{j=await r.json();}catch{}
  if(!r.ok) throw new Error(humanError(j));
  return j;
}

async function refreshHealth(){
  try{
    const j=await jsonRequest('/health');
    ragStatus.className='status-pill compact ok'; ragStatus.querySelector('b').textContent='اسناد آماده';
    docInfo.textContent=`${faInt(j.documents)} سند · ${faInt(j.chunks)} قطعه`;
    if(!j.ai_configured)$('#notice').textContent='کلید سرویس هوش مصنوعی در فایل runtime/.env تنظیم نشده است. پس از تنظیم، برنامه را دوباره اجرا کن.';
    voiceHealth=j.voice || await jsonRequest('/voice/status');
    if(voiceHealth.ready){voiceStatus.className='status-pill voice compact ok';voiceStatus.querySelector('b').textContent='صدا آماده';}
    else if(voiceHealth.stt?.ready || voiceHealth.tts?.ready){voiceStatus.className='status-pill voice compact partial';voiceStatus.querySelector('b').textContent='صدا ناقص';}
    else{voiceStatus.className='status-pill voice compact bad';voiceStatus.querySelector('b').textContent='صدا آماده نیست';}
    micBtn.disabled=processing||!voiceHealth.stt?.ready; renderVoiceGuide(voiceHealth); populateVoices(voiceHealth.tts?.voices || []);
  }catch(e){
    ragStatus.className='status-pill compact bad';ragStatus.querySelector('b').textContent='قطع';
    voiceStatus.className='status-pill voice compact bad';voiceStatus.querySelector('b').textContent='قطع';micBtn.disabled=true;
  }
}

function renderVoiceGuide(v){
  if(v?.ready){
    modelGuide.className='model-guide good';
    modelGuide.textContent=v.tts?.local?.ready
      ? 'Vosk محلی و صدای فارسی آفلاین آماده‌اند؛ پاسخ‌ها بدون اینترنت خوانده می‌شوند.'
      : 'Vosk محلی آماده است. مدل صدای آفلاین کامل نیست، پس پاسخ با صدای آنلاین خوانده می‌شود (برای آفلاین: ./run models).';
    return;
  }
  const bits=[];
  if(!v?.stt?.model_files) bits.push('فایل‌های مدل Vosk کامل نیست');
  if(!v?.stt?.package) bits.push('بستهٔ پایتون Vosk نصب نیست');
  if(v?.stt && !v.stt.ffmpeg) bits.push('ffmpeg نصب نیست');
  if(v?.tts?.missing?.length) bits.push('صدای فارسی در دسترس نیست (./run models برای مدل آفلاین)');
  else if(v?.tts?.local && !v.tts.local.ready) bits.push('مدل صدای آفلاین کامل نیست، فعلاً صدای آنلاین استفاده می‌شود (./run models)');
  modelGuide.className='model-guide bad'; modelGuide.textContent=bits.join(' · ') || 'راه‌اندازی صدا کامل نیست.';
}
function populateVoices(voices){
  const previous=settings.voice; voiceSelect.innerHTML='';
  voices.forEach(v=>{const o=document.createElement('option');o.value=v.id;o.textContent=v.name;voiceSelect.appendChild(o);});
  const preferred=voiceHealth?.tts?.default_voice;
  if(settings.voicePicked && voices.some(v=>v.id===previous)) voiceSelect.value=previous;
  else if(voices.length){settings.voice=voices.some(v=>v.id===preferred)?preferred:voices[0].id;voiceSelect.value=settings.voice;saveSettings();}
}

function stopCurrentAudio(){
  clearTimeout(handsFreeTimer);
  if(currentAudio){currentAudio.pause();currentAudio.currentTime=0;currentAudio=null;}
  stopAudioBtn.hidden=true;
  if(!recording && !processing) setVoiceState('','');
}
async function speakMessage(index, manual=false){
  const m=messages[index]; if(!m || m.role!=='assistant') return;
  stopCurrentAudio();
  try{
    if(!m.audio_url){
      setVoiceState('processing','در حال ساخت صدای فارسی…');
      const j=await jsonRequest('/voice/speak',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({text:cleanForSpeech(m.text),voice:settings.voice,pace:settings.pace,mode:'pack'})});
      m.audio_url=j.audio_url; saveChat();
    }
    const audio=new Audio(m.audio_url + (m.audio_url.includes('?')?'&':'?') + 'v=2'); currentAudio=audio; stopAudioBtn.hidden=false; setVoiceState('speaking','سندیار در حال صحبت است…');
    audio.onended=()=>{
      currentAudio=null; stopAudioBtn.hidden=true; setVoiceState('','');
      if(settings.handsFree && !manual){handsFreeTimer=setTimeout(()=>{if(!recording&&!processing)startRecording();},550);}
    };
    audio.onerror=()=>{currentAudio=null;stopAudioBtn.hidden=true;showToast('پخش صدا ناموفق بود.');setVoiceState('','');};
    await audio.play();
  }catch(e){stopAudioBtn.hidden=true;showToast(e.message || 'ساخت صدا ناموفق بود.');setVoiceState('','پاسخ متنی آماده است.');}
}

function resetMeter(){ meterBars.forEach(b=>b.style.height='9px'); }
function analyseAudio(){
  if(!recording || !analyser) return;
  const buf=analyserBuffer || (analyserBuffer=new Float32Array(analyser.fftSize)); analyser.getFloatTimeDomainData(buf);
  let sum=0; for(let i=0;i<buf.length;i++){const x=buf[i];sum+=x*x;} const rms=Math.sqrt(sum/buf.length);
  const level=Math.min(1,rms*16); meterBars.forEach((b,i)=>{const shape=1-Math.abs(i-(meterBars.length-1)/2)/((meterBars.length+1)/2);b.style.height=`${8+44*level*(.38+.62*shape)}px`;});

  const now=performance.now();
  const elapsed=now-recordStartedAt;
  const speechThreshold=0.020;
  const keepAliveThreshold=0.011;
  const speechHoldMs=220;
  const minListenMs=3000;
  const endPauseMs=Math.max(800,Number(settings.endPause||1.8)*1000);
  const startWaitMs=Math.max(5000,Number(settings.startWait||15)*1000);

  // A short click, fan noise or microphone AGC spike must not count as speech.
  if(rms>=speechThreshold){
    if(!speechCandidateAt) speechCandidateAt=now;
    if(!speechSeen && now-speechCandidateAt>=speechHoldMs){
      speechSeen=true;
      lastSpeechAt=now;
      setVoiceState('listening','صدات را گرفتم… وقتی جمله تمام شد کمی مکث کن.');
    }
    if(speechSeen) lastSpeechAt=now;
  }else{
    speechCandidateAt=0;
    // Quiet syllables should extend the utterance instead of cutting it off.
    if(speechSeen && rms>=keepAliveThreshold) lastSpeechAt=now;
  }

  if(speechSeen && elapsed>=minListenMs && now-lastSpeechAt>=endPauseMs){
    stopRecording('silence'); return;
  }
  if(!speechSeen && elapsed>=startWaitMs){
    stopRecording('no-speech'); return;
  }
  if(elapsed>=60000){
    stopRecording('max'); return;
  }
  analyseFrame=requestAnimationFrame(analyseAudio);
}
async function startRecording(){
  if(recording || processing || docsBusy) return;
  stopCurrentAudio(); clearTimeout(handsFreeTimer);
  try{
    mediaStream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true},video:false});
    audioContext=new (window.AudioContext||window.webkitAudioContext)(); const src=audioContext.createMediaStreamSource(mediaStream); analyser=audioContext.createAnalyser(); analyser.fftSize=512; analyserBuffer=new Float32Array(analyser.fftSize); src.connect(analyser);
    const options={}; const candidates=['audio/webm;codecs=opus','audio/webm','audio/ogg;codecs=opus'];
    const mime=candidates.find(x=>window.MediaRecorder?.isTypeSupported?.(x)); if(mime) options.mimeType=mime;
    recorder=new MediaRecorder(mediaStream,options); recordChunks=[]; stopReason='manual';
    recorder.ondataavailable=e=>{if(e.data?.size)recordChunks.push(e.data);};
    recorder.onstop=async()=>{
      const reason=stopReason;
      const blob=new Blob(recordChunks,{type:recorder.mimeType||'audio/webm'});
      cleanupRecorder();
      if(reason==='no-speech'){
        setVoiceState('','چیزی نگفتی؛ هر وقت آماده بودی دوباره میکروفن را لمس کن.');
        return;
      }
      await processVoiceBlob(blob);
    };
    recorder.start(200); recording=true;speechSeen=false;speechCandidateAt=0;recordStartedAt=performance.now();lastSpeechAt=recordStartedAt;
    setVoiceState('listening',`گوش می‌دهم… برای شروع تا ${faInt(settings.startWait)} ثانیه وقت داری.`); micBtn.setAttribute('aria-label','پایان ضبط'); analyseAudio();
  }catch(e){cleanupRecorder();showToast('دسترسی میکروفن ممکن نشد.');}
}
function stopRecording(reason='manual'){
  if(!recording)return;
  stopReason=reason;recording=false;cancelAnimationFrame(analyseFrame);
  try{if(recorder?.state!=='inactive')recorder.stop();else cleanupRecorder();}catch{cleanupRecorder();}
}
function cleanupRecorder(){recording=false;cancelAnimationFrame(analyseFrame);resetMeter();if(mediaStream)mediaStream.getTracks().forEach(t=>t.stop());mediaStream=null;analyser=null;analyserBuffer=null;speechCandidateAt=0;if(audioContext){audioContext.close().catch(()=>{});}audioContext=null;micBtn.setAttribute('aria-label','شروع ضبط صدا');}

async function processVoiceBlob(blob){
  if(!blob.size){setVoiceState('','چیزی ضبط نشد.');return;}
  processing=true;sendBtn.disabled=true;micBtn.disabled=true;setVoiceState('processing','در حال تبدیل صدای تو به متن…');
  try{
    const fd=new FormData(); fd.append('audio',blob,'voice.webm');
    const tr=await jsonRequest('/voice/transcribe',{method:'POST',body:fd});
    if(!tr.text){throw new Error('چیزی نشنیدم.');}
    processing=false;sendBtn.disabled=false;
    await sendText(tr.text,tr.confidence);
  }catch(e){showToast(e.message || 'گفت‌وگوی صوتی ناموفق بود.');setVoiceState('',e.message || 'دریافت پاسخ صوتی ناموفق بود.');}
  finally{processing=false;sendBtn.disabled=false;micBtn.disabled=!(voiceHealth?.stt?.ready);}
}

// ---------------------------------------------------------------------------
// Document manager
// ---------------------------------------------------------------------------
function setDocsBusy(value){
  docsBusy=!!value;
  documentList.classList.toggle('busy',docsBusy);
  $('#pickPdfBtn').disabled=docsBusy;
  $('#refreshDocumentsBtn').disabled=docsBusy;
  $('#indexAllFromPanel').disabled=docsBusy;
}
async function loadDocuments(){
  try{
    const j=await jsonRequest('/documents');
    docSummary.textContent=`${faInt(j.files)} فایل پی‌دی‌اف · ${faInt(j.indexed)} سند ایندکس‌شده · ${faInt(j.chunks)} قطعه`;
    const picker=$('#fileScope'),selected=picker.value;
    picker.replaceChildren(new Option('همهٔ اسناد',''));
    for(const d of j.documents||[])if(d.indexed&&d.file_exists)picker.add(new Option(d.filename,d.filename));
    picker.value=selected;if(picker.selectedIndex<0)picker.selectedIndex=0;
    renderDocuments(j.documents||[]);
    return j;
  }catch(e){
    docSummary.textContent='خواندن فهرست اسناد ناموفق بود.';
    documentList.innerHTML=''; showToast(e.message);
  }
}
function documentMeta(doc){
  const parts=[];
  if(doc.page_count!=null) parts.push(`${faInt(doc.page_count)} صفحه`);
  if(doc.chunk_count) parts.push(`${faInt(doc.chunk_count)} قطعه`);
  if(doc.size_bytes!=null) parts.push(humanSize(doc.size_bytes));
  return parts.join(' · ') || 'بدون اطلاعات ایندکس';
}
function addDocAction(parent,label,handler,{danger=false,disabled=false}={}){
  const b=document.createElement('button'); b.type='button'; b.className=`doc-action${danger?' danger':''}`; b.textContent=label; b.disabled=disabled;
  b.addEventListener('click',handler); parent.appendChild(b); return b;
}
function renderDocuments(docs){
  documentList.innerHTML='';
  if(!docs.length){
    documentList.innerHTML='<div class="docs-empty">هنوز پی‌دی‌افی در پوشه اسناد نیست. اولین فایل را از بالا اضافه کن.</div>';
    return;
  }
  docs.forEach(doc=>{
    const card=document.createElement('article'); card.className='document-card';
    const top=document.createElement('div'); top.className='document-card-top';
    const info=document.createElement('div'); info.className='document-main';
    const name=document.createElement('strong'); name.textContent=doc.filename;
    const meta=document.createElement('span'); meta.textContent=documentMeta(doc);
    info.append(name,meta);
    const badges=document.createElement('div'); badges.className='document-badges';
    const badge=document.createElement('span'); badge.className=`doc-badge ${doc.indexed?'ok':'idle'}`; badge.textContent=doc.indexed?'در جست‌وجو':'ایندکس نشده'; badges.appendChild(badge);
    if(!doc.file_exists){const missing=document.createElement('span');missing.className='doc-badge bad';missing.textContent='فایل حذف شده';badges.appendChild(missing);}
    if(doc.indexed && doc.index_current===false){const stale=document.createElement('span');stale.className='doc-badge warn';stale.textContent=doc.index_error?'نمایه‌سازی ناموفق':'نمایهٔ قدیمی · در حال بازسازی';stale.title=doc.index_error||'تا پایان بازسازی، این سند در جست‌وجو نیست. می‌توانی «ایندکس مجدد» را بزنی.';badges.appendChild(stale);}
    top.append(info,badges); card.appendChild(top);

    const actions=document.createElement('div'); actions.className='document-actions';
    if(doc.file_exists) addDocAction(actions,'باز کردن',()=>openPdf(doc.filename));
    if(doc.file_exists) addDocAction(actions,doc.indexed?'ایندکس مجدد':'ایندکس',()=>reindexOne(doc.filename));
    if(doc.indexed) addDocAction(actions,'قطعات جست‌وجو',()=>toggleDocumentChunks(card,doc.filename));
    if(doc.indexed) addDocAction(actions,'حذف از جست‌وجو',()=>unindexOne(doc.filename));
    if(doc.file_exists) addDocAction(actions,'تغییر نام',()=>renameOne(doc.filename));
    addDocAction(actions,'حذف کامل',()=>deleteOne(doc.filename),{danger:true});
    card.appendChild(actions);
    documentList.appendChild(card);
  });
}
async function reindexOne(name){
  if(docsBusy)return; setDocsBusy(true); showToast(`در حال ایندکس «${name}»…`,5000);
  try{const j=await jsonRequest(`/documents/reindex/${encodeURIComponent(name)}`,{method:'POST'});showToast(`ایندکس شد: ${faInt(j.pages)} صفحه · ${faInt(j.chunks)} قطعه`);await loadDocuments();await refreshHealth();}
  catch(e){showToast(e.message,4500);}finally{setDocsBusy(false);}
}
async function unindexOne(name){
  if(docsBusy)return;
  if(!confirm(`«${name}» از جست‌وجوی سندیار خارج شود؟ فایل پی‌دی‌اف حذف نمی‌شود.`))return;
  setDocsBusy(true);
  try{await jsonRequest(`/documents/unindex/${encodeURIComponent(name)}`,{method:'POST'});showToast('فایل باقی ماند و فقط از جست‌وجوی اسناد حذف شد.');await loadDocuments();await refreshHealth();}
  catch(e){showToast(e.message);}finally{setDocsBusy(false);}
}
async function renameOne(name){
  if(docsBusy)return;
  const base=name.replace(/\.pdf$/i,''); const value=prompt('نام جدید پی‌دی‌اف:',base); if(value==null || !value.trim())return;
  setDocsBusy(true);
  try{const j=await jsonRequest(`/documents/rename/${encodeURIComponent(name)}`,{method:'PATCH',headers:{'content-type':'application/json'},body:JSON.stringify({new_name:value.trim()})});showToast(`نام فایل به «${j.filename}» تغییر کرد.`);await loadDocuments();}
  catch(e){showToast(e.message);}finally{setDocsBusy(false);}
}
async function deleteOne(name){
  if(docsBusy)return;
  if(!confirm(`«${name}» کاملاً حذف شود؟ فایل پی‌دی‌اف و ایندکس آن هر دو پاک می‌شوند.`))return;
  setDocsBusy(true);
  try{await jsonRequest(`/documents/delete/${encodeURIComponent(name)}`,{method:'DELETE'});showToast('سند و ایندکس آن حذف شد.');await loadDocuments();await refreshHealth();}
  catch(e){showToast(e.message);}finally{setDocsBusy(false);}
}
async function toggleDocumentChunks(card,name){
  const existing=card.querySelector('.document-chunks');
  if(existing){existing.remove();return;}
  const box=document.createElement('div'); box.className='document-chunks'; box.textContent='در حال خواندن قطعات…'; card.appendChild(box);
  try{
    const j=await jsonRequest(`/documents/chunks/${encodeURIComponent(name)}?limit=24`);
    box.innerHTML='';
    if(!j.chunks?.length){box.textContent='قطعه‌ای برای این سند پیدا نشد.';return;}
    j.chunks.forEach(ch=>{
      const item=document.createElement('div'); item.className='chunk-item';
      const head=document.createElement('div'); head.className='chunk-head';
      const title=document.createElement('strong'); title.textContent=`صفحه ${faInt(ch.page)} · قطعه ${faInt(ch.chunk_no+1)}`;
      const open=document.createElement('button'); open.className='mini-btn'; open.type='button'; open.textContent='باز کردن صفحه'; open.addEventListener('click',()=>openPdf(name,ch.page));
      head.append(title,open);
      const text=document.createElement('p'); text.textContent=ch.text;
      item.append(head,text); box.appendChild(item);
    });
  }catch(e){box.textContent=e.message;}
}
async function indexAll(){
  const buttons=[$('#indexBtn'),$('#indexAllFromPanel')].filter(Boolean); buttons.forEach(b=>b.disabled=true);
  try{const j=await jsonRequest('/index',{method:'POST'});showToast(j.index_summary?.failed?.length ?
      `ایندکس با ${faInt(j.index_summary.failed.length)} خطا تمام شد؛ خروجی سرور را بررسی کن.` :
      `ایندکس کامل شد: ${faInt(j.documents)} سند، ${faInt(j.chunks)} قطعه.`);await refreshHealth();if(documentsPanel.classList.contains('open')) await loadDocuments();}
  catch(e){showToast(e.message);}finally{buttons.forEach(b=>b.disabled=false);}
}

function closePanels(){
  [settingsPanel,documentsPanel,chatsPanel].forEach(panel=>{
    panel?.classList.remove('open'); panel?.setAttribute('aria-hidden','true');
  });
  scrim.hidden=true;
}
function openSettings(){
  closePanels(); settingsPanel.classList.add('open');settingsPanel.setAttribute('aria-hidden','false');scrim.hidden=false;
}
async function openDocuments(){
  closePanels(); documentsPanel.classList.add('open');documentsPanel.setAttribute('aria-hidden','false');scrim.hidden=false;
  await loadDocuments();
}
function openChats(){
  closePanels(); chatsPanel.classList.add('open');chatsPanel.setAttribute('aria-hidden','false');scrim.hidden=false;renderChatList();
}
function syncSettingsUI(){
  autoSpeakEl.checked=!!settings.autoSpeak;handsFreeEl.checked=!!settings.handsFree;
  paceEl.value=String(settings.pace);paceLabel.textContent=`${faDecimal(settings.pace,2)}×`;
  startWaitEl.value=String(settings.startWait);startWaitLabel.textContent=`${faInt(settings.startWait)} ثانیه`;
  endPauseEl.value=String(settings.endPause);endPauseLabel.textContent=`${faDecimal(settings.endPause,1)} ثانیه`;
}

$('#askForm').addEventListener('submit',e=>{e.preventDefault();if(processing||recording||docsBusy){showToast("منتظر پایان عملیات فعلی بمان.");return;}const q=question.value;question.value='';question.style.height='auto';sendText(q);});
question.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();$('#askForm').requestSubmit();}});
question.addEventListener('input',()=>{question.style.height='auto';question.style.height=Math.min(question.scrollHeight,140)+'px';});
micBtn.addEventListener('click',()=>recording?stopRecording():startRecording());
stopAudioBtn.addEventListener('click',stopCurrentAudio);
$('#indexBtn')?.addEventListener('click',indexAll);
$('#indexAllFromPanel').addEventListener('click',indexAll);
$('#newChatBtn').addEventListener('click',()=>{stopCurrentAudio();createConversation({activate:true});showToast('گفت‌وگوی تازه شروع شد.');});
$('#settingsBtn').addEventListener('click',openSettings);
$('#closeSettings').addEventListener('click',closePanels);
$('#chatsBtn').addEventListener('click',openChats);
$('#closeChats').addEventListener('click',closePanels);
$('#newChatFromPanel').addEventListener('click',()=>{stopCurrentAudio();createConversation({activate:true});closePanels();showToast('گفت‌وگوی تازه شروع شد.');});
$('#exportChatBtn').addEventListener('click',exportCurrentConversation);
$('#clearCurrentChatBtn').addEventListener('click',clearCurrentConversation);
chatSearch.addEventListener('input',renderChatList);
$('#documentsBtn').addEventListener('click',openDocuments);
$('#manageDocsBtn')?.addEventListener('click',openDocuments);
$('#closeDocuments').addEventListener('click',closePanels);
$('#refreshDocumentsBtn').addEventListener('click',loadDocuments);
$('#pickPdfBtn').addEventListener('click',e=>{e.stopPropagation();pdfInput.click();});
uploadZone.addEventListener('click',e=>{if(e.target.id!=='pickPdfBtn')pdfInput.click();});
uploadZone.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();pdfInput.click();}});
pdfInput.addEventListener('change',()=>uploadFiles(pdfInput.files));
for(const ev of ['dragenter','dragover']) uploadZone.addEventListener(ev,e=>{e.preventDefault();uploadZone.classList.add('drag');});
for(const ev of ['dragleave','drop']) uploadZone.addEventListener(ev,e=>{e.preventDefault();uploadZone.classList.remove('drag');});
uploadZone.addEventListener('drop',e=>uploadFiles(e.dataTransfer.files));
scrim.addEventListener('click',closePanels);
autoSpeakEl.addEventListener('change',()=>{settings.autoSpeak=autoSpeakEl.checked;saveSettings();});
handsFreeEl.addEventListener('change',()=>{settings.handsFree=handsFreeEl.checked;saveSettings();});
voiceSelect.addEventListener('change',()=>{settings.voice=voiceSelect.value;settings.voicePicked=true;saveSettings();});
paceEl.addEventListener('input',()=>{settings.pace=Number(paceEl.value);paceLabel.textContent=`${faDecimal(settings.pace,2)}×`;saveSettings();});
startWaitEl.addEventListener('input',()=>{settings.startWait=Number(startWaitEl.value);startWaitLabel.textContent=`${faInt(settings.startWait)} ثانیه`;saveSettings();});
endPauseEl.addEventListener('input',()=>{settings.endPause=Number(endPauseEl.value);endPauseLabel.textContent=`${faDecimal(settings.endPause,1)} ثانیه`;saveSettings();});
document.addEventListener('keydown',e=>{
  if(e.ctrlKey&&e.key.toLowerCase()==='m'){e.preventDefault();recording?stopRecording():startRecording();}
  if(processing){if(e.key==='Escape')controller?.abort();return;}
  if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){e.preventDefault();openChats();chatSearch.focus();}
  if((e.ctrlKey||e.metaKey)&&e.shiftKey&&e.key.toLowerCase()==='o'){
    e.preventDefault();stopCurrentAudio();createConversation({activate:true});question.focus();
  }
  if(e.key==='Escape'){stopCurrentAudio();closePanels();}
});

syncSettingsUI();restoreChat();refreshHealth();setVoiceState('','');
