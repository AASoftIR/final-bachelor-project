let controller;
const contextByTime=new Map();
function attachContext(container,data){
  if(!data)return;
  const box=document.createElement('details'),summary=document.createElement('summary');
  box.className='trace';summary.textContent='مشاهدهٔ ورودی واقعی مدل';box.append(summary);
  box.ontoggle=()=>{
    if(!box.open||box.childNodes.length>1)return;
    for(const m of data){
      const label=document.createElement('strong');label.textContent=m.role;
      const content=document.createElement('pre');content.className='context';
      content.textContent=m.content;box.append(label,content);
    }
  };
  container.append(box);
}
function traceTitle(steps,active=false){
  if(!steps.length)return 'در حال آماده‌سازی…';
  const last=steps[steps.length-1];
  return (active?'در حال پردازش':'گزارش پردازش')+' · '+faInt(steps.length)+' مرحله · '+faDecimal(last.seconds,1)+' ثانیه';
}
function stageCategory(label){
  if(/HTTP|ناموفق|قابل خواندن نبود|کامل نشد|سقف طول|پاسخ نداد|پذیرفته نشد|سهمیه|در دسترس نیست/.test(label))return ['هشدار','warning'];
  if(/بررسی دوم|بررسی عدد|ارجاع/.test(label))return ['اعتبارسنجی','verify'];
  if(/NVIDIA|GROQ|OPENROUTER|انتخاب مدل|متن پاسخ/.test(label))return ['مدل','model'];
  if(/FTS5|E5|نمایه|رتبه|قطعه|شواهد/.test(label))return ['بازیابی','retrieval'];
  return ['سامانه','system'];
}
function trace(steps, open=false){
  const view=document.createElement('details');
  view.className='trace pipeline'; view.open=open;
  const summary=document.createElement('summary');
  summary.textContent=traceTitle(steps,open);
  view.append(summary);
  let previous=0;
  for(const step of steps){appendStage(view,step,previous);previous=step.seconds;}
  const copy=document.createElement('button');copy.type='button';copy.className='mini-btn trace-copy';copy.textContent='کپی گزارش مراحل';
  copy.onclick=async()=>{try{await navigator.clipboard.writeText(steps.map(s=>`${faDecimal(s.seconds,2)} ثانیه · ${s.label}`).join('\n'));showToast('گزارش کپی شد.');}catch{showToast('دسترسی به کلیپ‌بورد ممکن نیست.');}};
  view.append(copy);
  return view;
}
function appendStage(view,step,previous=0){
  const line=document.createElement('div');
  const [category,kind]=stageCategory(step.label||'');
  line.className='stage-line '+kind;
  const time=document.createElement('span');time.className='stage-time';time.textContent=faDecimal(step.seconds,2)+' ث';
  const info=document.createElement('span');info.className='stage-info';
  const tag=document.createElement('small');tag.className='stage-tag';tag.textContent=category+' · +'+faDecimal(Math.max(0,Number(step.seconds)-Number(previous)),2)+' ث';
  const label=document.createElement('span');label.className='stage-label';label.textContent=step.label;
  info.append(tag,label);line.append(time,info);view.append(line);
}
async function consume(response,onEvent){
  if(!response.ok){
    const data=await response.json().catch(()=>({}));
    throw Error(data.detail?.message || 'درخواست پذیرفته نشد. طول پیام و اتصال را بررسی کن.');
  }
  const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer='';
  try{
    while(true){
      const {done,value}=await reader.read();
      if(done) break;
      buffer+=value;
      const lines=buffer.split('\n');
      buffer=lines.pop();
      for(const line of lines){
        if(!line.trim()) continue;
        const event=JSON.parse(line);
        if(event.type==='error') throw Error(event.detail.message);
        if(event.type==='done') return event;
        onEvent(event);
      }
    }
    throw Error('ارتباط پیش از کامل شدن پاسخ قطع شد.');
  }finally{await reader.cancel().catch(()=>{});}
}
async function sendText(text,confidence=null,retry=false){
  const q=text.trim();
  if(!q || processing || recording || docsBusy) return;
  const mode=$('#scope').value;
  const history=messages.slice(0,retry?-1:undefined).slice(-6).map(m=>({role:m.role,content:m.text.slice(0,1500)}));
  if(!retry) addMessage('user',q,{confidence});
  else renderChat(true);
  stopCurrentAudio();
  setVoiceState('','');
  controller=new AbortController();
  processing=true;
  sendBtn.hidden=true; $('#halt').hidden=false; micBtn.disabled=true;
  $('#scope').disabled=true;$('#fileScope').disabled=true; $('#attach').disabled=true;
  document.body.classList.add('working');
  const steps=[], view=trace(steps,true), output=document.createElement('div');
  const row=document.createElement('article');
  row.className='message assistant'; output.className='bubble';output.dir='rtl';
  row.append(view,output); chat.append(row);
  let started=false,draft='',timer=null,context=null;
  try{
    const response=await fetch('/chat/stream',{method:'POST',headers:{'content-type':'application/json'},
      body:JSON.stringify({question:q,mode,document:mode==="general"?null:$("#fileScope").value||null,history,top_k:5}),signal:controller.signal});
    const done=await consume(response,event=>{
      const follow=chat.scrollHeight-chat.clientHeight-chat.scrollTop<100;
      if(event.type==='context')context=event.messages;
      if(event.type==='stage'){
        const previous=steps.length?steps[steps.length-1].seconds:0;
        steps.push(event);appendStage(view,event,previous);
        view.firstChild.textContent=traceTitle(steps,true);
      }
      if(event.type==='replace'){draft=event.text;renderAnswer(output,draft);}
      if(event.type==='delta'){
        if(!started){started=true;view.open=false;}
        draft+=event.text;
        if(!timer)timer=setTimeout(()=>{renderAnswer(output,draft);if(follow)chat.scrollTop=chat.scrollHeight;timer=null;},100);
      }
      if(follow)chat.scrollTop=chat.scrollHeight;
    });
    const j=done.result;
    view.firstChild.textContent=traceTitle(steps);
    const idx=addMessage('assistant',j.answer,{steps,elapsed:done.seconds,sources:j.sources,answer_kind:j.answer_kind,via:j.via});
    if(context){
      contextByTime.set(messages[idx].ts,context);
      if(contextByTime.size>6)contextByTime.delete(contextByTime.keys().next().value);
      attachContext(chat.lastElementChild,context);
    }
    if(settings.autoSpeak) await speakMessage(idx,false);
  }catch(err){
    view.open=true;
    view.firstChild.textContent=err.name==='AbortError'?'تولید پاسخ متوقف شد':err.message;
    view.classList.add('failed');
    const again=document.createElement('button');
    again.className='quiet-btn';again.textContent='تلاش دوباره';
    again.onclick=()=>sendText(q,confidence,true);
    attachContext(row,context);row.append(again);chat.scrollTop=chat.scrollHeight;
  }finally{
    clearTimeout(timer);
    if(row.isConnected && draft)renderAnswer(output,draft);
    processing=false;controller=null;
    document.body.classList.remove('working');
    sendBtn.hidden=false;$('#halt').hidden=true;micBtn.disabled=!voiceHealth?.stt?.ready;
    $('#scope').disabled=false;$('#fileScope').disabled=$('#scope').value==='general';$('#attach').disabled=docsBusy;
  }
}
async function uploadOne(file,report){
  const data=new FormData();
  data.append('files',file,file.name);
  report('در حال ارسال…');
  const response=await fetch('/documents/upload/stream',{method:'POST',body:data});
  const done=await consume(response,event=>{if(event.type==='stage')report(event.label);});
  const result=done.result.results[0];
  if(!result?.ok)throw Error(result?.error||'افزودن ناموفق بود');
  return result;
}
async function uploadFiles(files){
  if(docsBusy||processing||recording){showToast('منتظر پایان عملیات فعلی بمان.');return;}
  const pdfs=Array.from(files).filter(f=>/\.pdf$/i.test(f.name));
  if(!pdfs.length){showToast('فایل PDF انتخاب کن.');return;}
  setDocsBusy(true);$('#attach').disabled=true;
  const info=$('#uploadInfo');info.hidden=false;info.replaceChildren();
  try{
    for(const file of pdfs){
      const line=document.createElement('div');info.append(line);
      const report=status=>{line.textContent=file.name+' · '+status;docSummary.textContent=line.textContent;};
      try{
        const result=await uploadOne(file,report);
        report('آماده · '+faInt(result.pages)+' صفحه · '+faInt(result.chunks)+' بخش');
        if($('#scope').value==='general') $('#scope').value='auto';
      }catch(err){line.className='failed';report(err.message);showToast(line.textContent,5500);}
    }
    await loadDocuments();await refreshHealth();
    if(pdfs.length===1 && !info.querySelector('.failed')){
      $('#fileScope').value=pdfs[0].name;
      $('#scope').value='documents';$('#fileScope').disabled=false;
    }
  }finally{
    const close=document.createElement('button');close.textContent='بستن';close.className='mini-btn';
    close.onclick=()=>info.hidden=true;info.append(close);
    setDocsBusy(false);$('#attach').disabled=false;pdfInput.value='';
  }
}
document.addEventListener('DOMContentLoaded',()=>{
  $('#menu').onclick=()=>document.body.classList.toggle('nav-open');
  document.querySelector('.rail').addEventListener('click',()=>document.body.classList.remove('nav-open'));
  $('#scope').onchange=()=>{$('#fileScope').disabled=$('#scope').value==='general';};
  $('#fileScope').onchange=()=>{if($('#fileScope').value)$('#scope').value='documents';};
  loadDocuments();
  $('#attach').onclick=()=>pdfInput.click();
  $('#halt').onclick=()=>controller?.abort();
  document.addEventListener('dragover',e=>{if(e.dataTransfer.types.includes('Files'))e.preventDefault();});
  document.addEventListener('drop',e=>{
    if(!e.dataTransfer.files.length)return;
    e.preventDefault();if(!uploadZone.contains(e.target))uploadFiles(e.dataTransfer.files);
  });
  document.addEventListener('click',e=>{
    if(processing&&e.target.closest('#newChatBtn,#chatsBtn,.message-actions,#newChatFromPanel,.chat-item,#clearCurrentChatBtn')){
      e.stopImmediatePropagation();showToast('ابتدا پاسخ فعلی را متوقف کن.');
    }
  },true);
});

