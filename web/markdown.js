// Build a restricted DOM from tokens. Never inject HTML or load remote images.
function renderAnswer(bubble,text,sources=[]){
  function node(tag,parent,value){
    const el=document.createElement(tag);
    if(value!==undefined)el.textContent=value;
    parent.append(el);return el;
  }
  function write(parent,value){
    for(const part of value.split(/(\[S\d+\])/gi)){
      const match=/^\[S(\d+)\]$/i.exec(part);
      if(!match){parent.append(document.createTextNode(part));continue;}
      const s=sources[Number(match[1])-1];if(!s)continue;
      const b=node('button',parent,faInt(match[1]));b.className='cite';
      b.title=s.document+' · صفحه '+faInt(s.page);b.onclick=()=>openPdf(s.document,s.page);
    }
  }
  function draw(parent,tokens){
    for(const t of tokens){
      switch(t.type){
        case 'space':break;
        case 'br':case 'hr':node(t.type,parent);break;
        case 'paragraph':case 'heading':case 'strong':case 'em':case 'del':case 'blockquote':
          draw(node(t.type==='heading'?'h'+Math.min(5,t.depth+1):t.type==='paragraph'?'p':t.type,parent),t.tokens);break;
        case 'codespan':node('code',parent,t.text);break;
        case 'code':{
          const box=node('div',parent);box.className='snippet';
          const copy=node('button',box,'کپی کد');
          copy.onclick=async()=>{await navigator.clipboard.writeText(t.text);copy.textContent='کپی شد';};
          node('code',node('pre',box),t.text);break;
        }
        case 'list':{
          const list=node(t.ordered?'ol':'ul',parent);
          if(t.ordered)list.start=Number(t.start)||1;
          for(const item of t.items){
            const li=node('li',list);if(item.task)li.append(item.checked?'☑ ':'☐ ');
            draw(li,item.tokens);
          }break;
        }
        case 'table':{
          const scroll=node('div',parent);scroll.className='table-scroll';
          const table=node('table',scroll);
          for(const [i,row] of [t.header,...t.rows].entries()){
            const tr=node('tr',table);
            for(const cell of row)draw(node(i?'td':'th',tr),cell.tokens);
          }break;
        }
        case 'link':{
          if(!/^https?:\/\//i.test(t.href)){draw(parent,t.tokens);break;}
          const a=node('a',parent);a.href=t.href;a.target='_blank';a.rel='noopener noreferrer';
          draw(a,t.tokens);break;
        }
        case 'image':write(parent,t.text);break;
        default:if(t.tokens)draw(parent,t.tokens);else write(parent,t.text||t.raw||'');
      }
    }
  }
  bubble.replaceChildren();
  try{draw(bubble,marked.lexer(text,{gfm:true,breaks:true}));}
  catch{bubble.textContent=text;}
}
