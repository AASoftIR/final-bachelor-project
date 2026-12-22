import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pymupdf
from fastapi import HTTPException
import api
import rag
import os
from core import providers, generation, live, prompts


def sse(*parts, end=True):
    rows = ['data: '+json.dumps({"choices":[{"delta":{"content":p,"reasoning_content":"private-reasoning-sentinel-84"}}]})
            for p in parts]
    if end:
        rows.append("data: [DONE]")
    return httpx.Response(200,text="\n\n".join(rows)+"\n",headers={"content-type":"text/event-stream"})


class LiveBase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api.app),base_url="http://127.0.0.1:8788"))
        self.enterContext(patch.object(api,"DIRECT_MODE",True))
        self.enterContext(patch.dict(os.environ,{"NVIDIA_API_KEY":"offline-test","NVIDIA_MODEL":"test-primary","AI_VERIFY":"0"},clear=True))
        providers.reset()
        self.enterContext(patch.object(rag,"search",return_value=[]))
        self.requests = []
        self.reply = lambda data:sse("result ",data["messages"][-1]["content"])
        def provider(request):
            if request.method=="GET":
                return httpx.Response(200,json={"data":[{"id":"test-primary"},{"id":"test-alt"}]})
            data=json.loads(request.content)
            self.requests.append(data)
            return self.reply(data)
        client=self.enterContext(httpx.Client(transport=httpx.MockTransport(provider)))
        self.enterContext(patch.object(providers,"client",return_value=client))

    async def events(self,q,**options):
        r=await self.client.post("/chat/stream",json={"question":q,**options})
        self.assertEqual(r.status_code,200)
        return [json.loads(x) for x in r.text.splitlines()]


class Streaming(LiveBase):
    async def test_arbitrary_inputs_always_call_model(self):
        for q in ("سلام","سلام","پیش نیاز معماری کامپیوتر چیست؟","λ","x = 2","موضوع جدید"):
            events=await self.events(q)
            self.assertEqual(events[-1]["result"]["answer"],"result "+q)
        self.assertEqual(len(self.requests),6)
        self.assertTrue(all(x["stream"] for x in self.requests))

    async def test_history_and_general(self):
        await self.events("next",mode="general",history=[dict(role="user",content="before")])
        self.assertEqual(self.requests[0]["messages"][1]["content"],"before")
        rag.search.assert_not_called()

    async def test_document_mode_without_hits(self):
        await self.events("example",mode="documents")
        self.assertIn("only this turn's evidence",self.requests[0]["messages"][0]["content"])

    async def test_history_validation(self):
        r=await self.client.post("/chat/stream",json={"question":"x","history":[{"role":"system","content":"!"}]})
        self.assertEqual(r.status_code,422)

    async def test_think_tags_and_code(self):
        self.reply=lambda data:sse("<thi","nk>private</thi","nk>if x:\n","    print(x)")
        events=await self.events("code")
        self.assertNotIn("private",str(events))
        self.assertNotIn("private-reasoning-sentinel-84",str(events))
        self.assertEqual("".join(x["text"] for x in events if x["type"]=="delta"),"if x:\n    print(x)")
        self.assertEqual(events[0]["type"],"stage")
        self.assertEqual(events[-1]["type"],"done")

    async def test_partial_no_replay(self):
        self.reply=lambda data:sse("partial",end=False)
        events=await self.events("question")
        self.assertEqual(events[-1]["type"],"error")
        self.assertEqual(len(self.requests),1)

    async def test_no_key(self):
        with patch.dict(os.environ,{},clear=True):
            events=await self.events("سلام")
        self.assertEqual(events[-1]["detail"]["code"],"AI_KEY")
        self.assertFalse(self.requests)

    async def test_unauthorized(self):
        self.reply=lambda data:httpx.Response(401,text="secret")
        events=await self.events("hi")
        self.assertEqual(events[-1]["detail"]["code"],"AI_HTTP_401")
        self.assertNotIn("secret",str(events))
        self.assertEqual(len(self.requests),1)

    async def test_model_failover_json(self):
        self.reply=lambda data:httpx.Response(404) if data["model"]=="test-primary" else httpx.Response(200,json={"choices":[{"message":{"content":"ok"}}]})
        events=await self.events("hi")
        self.assertEqual(events[-1]["result"]["answer"],"ok")
        self.assertEqual(len(self.requests),2)

    async def test_parallel_callbacks_and_expiry(self):
        keys=[]
        def workflow(key,k):
            keys.append(key)
            return api.answer(api.Question(question=key))
        with patch.object(api,"DIRECT_MODE",False),patch.object(api,"_call_n8n",side_effect=workflow):
            results=await asyncio.gather(*(self.events(str(i)) for i in range(8)))
        self.assertEqual(len(set(keys)),8)
        for i,events in enumerate(results):
            self.assertEqual(events[-1]["result"]["answer"],"result "+str(i))
            self.assertEqual(events[-1]["result"]["via"],"n8n")
        self.assertFalse(live.pending)
        with self.assertRaises(HTTPException):
            api.answer(api.Question(question=keys[0]))

    async def test_cancellation(self):
        turn=live.Turn(api.Question(question="hi"))
        turn.stop.set()
        with self.assertRaises(live.Cancelled):
            turn.emit("delta",text="unused")

    async def test_forged_webhook_answer(self):
        with patch.object(api,"DIRECT_MODE",False),patch.object(api,"_call_n8n",return_value={"answer":"cached"}):
            events=await self.events("hi")
        self.assertEqual(events[-1]["detail"]["code"],"N8N_RESPONSE")

    async def test_upload_and_duplicate(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)
            with (patch.object(api,"PDF_DIR",path),patch.object(rag,"DB_PATH",path/"test.db"),
                  patch.object(rag,"embed_passages",side_effect=lambda rows:np.ones((len(rows),3),dtype=np.float32))):
                with pymupdf.open() as doc:
                    doc.new_page().insert_text((50,50),"This is a test document about architecture and science. "*3)
                    data=doc.tobytes()
                for success in [True,False]:
                    r=await self.client.post("/documents/upload/stream",files={"files":("test.pdf",data,"application/pdf")})
                    events=[json.loads(x) for x in r.text.splitlines()]
                    self.assertEqual(events[-1]["result"]["results"][0]["ok"],success,events)
                    if success:self.assertGreaterEqual(len(events),5)
                self.assertEqual((path/"test.pdf").read_bytes(),data)
            rag.invalidate_search_cache()

    def test_citations(self):
        self.assertEqual(generation.citations("ok [S2] [S1,S2] [S9]",["a","b"]),("ok [S1] [S2][S1]",["b","a"]))

    async def test_second_key(self):
        with patch.dict(os.environ,{"NVIDIA_API_KEY_2":"offline-2"}):
            self.reply=lambda d:httpx.Response(429) if len(self.requests)==1 else sse("ok")
            result=await self.events("x")
            self.assertEqual(result[-1]["result"]["answer"],"ok")
            self.assertEqual(len(self.requests),2)
            self.assertNotIn("offline-",str(result))

    def test_keys_and_catalog(self):
        with patch.dict(os.environ,{p+"_API_KEY"+s:p+s for p in providers.BASE for s in ("","_2")}):
            self.assertEqual(len(list(providers.accounts())),6)
        for mid in ["audio","whisper-large","llama-guard","embed-1"]:
            self.assertFalse(providers.allowed("GROQ",{"id":mid},0))
        self.assertFalse(providers.allowed("GROQ",{"id":"llama","context_window":2048},6000))
        self.assertFalse(providers.allowed("OPENROUTER",{"id":"paid"},1))
        self.assertTrue(providers.allowed("OPENROUTER",{"id":"example:free"},1))

    async def test_cross_provider(self):
        urls=[]
        def service(req):
            if req.method=="GET":
                return httpx.Response(200,json={"data":[{"id":"example:free"}]})
            urls.append(req.url.host)
            return httpx.Response(503) if len(urls)==1 else sse("ok")
        with patch.dict(os.environ,{"GROQ_API_KEY":"fake","OPENROUTER_API_KEY":"fake"},clear=True),httpx.Client(transport=httpx.MockTransport(service)) as c,patch.object(providers,"client",return_value=c):
            result=await self.events("x")
        self.assertEqual(result[-1]["result"]["answer"],"ok")
        self.assertEqual(set(urls),{"api.groq.com","openrouter.ai"})


class Routing(LiveBase):
    """Failover must be cheap: shrink on 413, never repeat a rejected request on another key."""

    def rows(self, n, size=900):
        return [rag.Hit(i, "plan.pdf", 1, "متن آزمایشی "*size, 0, None, None, 0, 0, 1) for i in range(n)]

    async def test_413_shrinks_and_retries_same_model(self):
        sizes = []
        def reply(data):
            size = prompts.estimate(data["messages"])
            sizes.append(size)
            if size > 4000:
                return httpx.Response(413, json={"error": {"message": f"Request too large: Limit 6000, Requested {size+1800}"}})
            return sse("ok [S1]")
        self.reply = reply
        with patch.object(rag, "evidence", return_value=(self.rows(12), True)):
            events = await self.events("سؤال")
        self.assertEqual(events[-1]["type"], "done", events[-3:])
        self.assertTrue(all(r["model"] == "test-primary" for r in self.requests))
        self.assertLessEqual(len(self.requests), 3)
        self.assertLess(sizes[-1], sizes[0])

    async def test_400_skips_model_on_every_key(self):
        with patch.dict(os.environ, {"NVIDIA_API_KEY_2": "offline-2"}):
            self.reply = lambda d: httpx.Response(400, json={"error": {"message": "bad param"}}) if d["model"] == "test-primary" else sse("ok")
            events = await self.events("x")
        self.assertEqual(events[-1]["result"]["answer"], "ok")
        self.assertEqual([r["model"] for r in self.requests].count("test-primary"), 1)

    async def test_last_winner_goes_first(self):
        self.reply = lambda d: httpx.Response(503) if d["model"] == "test-primary" else sse("ok")
        await self.events("a")
        self.requests.clear()
        providers.cooldown.clear()
        await self.events("b")
        self.assertEqual([r["model"] for r in self.requests], ["test-alt"])

    async def test_attempt_budget(self):
        with patch.dict(os.environ, {"AI_MAX_ATTEMPTS": "1"}):
            self.reply = lambda d: httpx.Response(503)
            events = await self.events("x")
        self.assertEqual(events[-1]["type"], "error")
        self.assertEqual(len(self.requests), 1)


class Checks(unittest.TestCase):
    def test_unsupported_numbers(self):
        hit = rag.Hit(1, "plan.pdf", 2, "کد درس: 1322006 واحد: ۳", 0, None, None, 0, 0, 1)
        self.assertEqual(generation.unsupported_numbers("کد ۱۳۲۲۰۰۶ [S1] و ۳ واحد", [hit]), [])
        self.assertEqual(generation.unsupported_numbers("کد 1322007 [S1]", [hit]), ["1322007"])

    def test_fit_keeps_order_and_question(self):
        hits = [rag.Hit(i, "a.pdf", 1, "واژه "*400, 0, None, None, 0, 0, 1) for i in range(10)]
        msgs = prompts.messages("پرسش", hits, "documents")
        small, dropped = prompts.fit(msgs, 2500)
        self.assertGreater(dropped, 0)
        self.assertLessEqual(prompts.estimate(small), 2500)
        self.assertEqual(small[-1]["content"], "پرسش")
        self.assertIn('"S1"', small[-2]["content"])


class SecondCheck(LiveBase):
    def hits(self):
        return [rag.Hit(1, "plan.pdf", 1, "نوع رکورد: جدول\nبخش: ترم اول\n• نام درس: فیزیک 1 | واحد: 3", 0, None, None, 0, 0, 1)]

    async def run_check(self, verdict):
        def reply(data):
            if "strict fact checker" in data["messages"][0]["content"]:
                return sse(verdict)
            return sse("فیزیک ۱ چهار واحد است [S1]")
        self.reply = reply
        with patch.dict(os.environ, {"AI_VERIFY": "1"}), patch.object(rag, "evidence", return_value=(self.hits(), True)):
            return await self.events("فیزیک چند واحد است؟")

    async def test_checker_fixes_wrong_number(self):
        events = await self.run_check(json.dumps({"verdict": "fix", "problems": ["واحد فیزیک ۳ است نه ۴"],
                                                  "answer": "فیزیک ۱ سه واحد است [S1]"}, ensure_ascii=False))
        answer = events[-1]["result"]["answer"]
        self.assertTrue(answer.startswith("فیزیک ۱ سه واحد است [S1]"), answer)
        self.assertIn("بررسی دوم اصلاح کرد", answer)
        self.assertTrue(any(e["type"] == "replace" for e in events))
        self.assertEqual(len(self.requests), 2)

    async def test_checker_ok_keeps_draft(self):
        events = await self.run_check('{"verdict":"ok"}')
        self.assertTrue(events[-1]["result"]["answer"].startswith("فیزیک ۱ چهار واحد است"))

    async def test_checker_garbage_never_loses_answer(self):
        events = await self.run_check("not json at all")
        self.assertTrue(events[-1]["result"]["answer"].startswith("فیزیک ۱ چهار واحد است"))

class Release01(LiveBase):
    async def test_410_is_model_wide(self):
        self.reply=lambda d: httpx.Response(410) if d['model']=='test-primary' else sse('ok')
        with patch.dict(os.environ, {'NVIDIA_API_KEY_2':'second'}):
            result=await self.events('سلام')
        self.assertEqual(result[-1]['result']['answer'],'ok')
        self.assertEqual(sum(x['model']=='test-primary' for x in self.requests),1)

    async def test_truncated_answer_warns_and_skips_checker(self):
        hit=rag.Hit(1,'a.pdf',1,'واحد: ۳',0,None,None,0,0,1)
        self.reply=lambda d: httpx.Response(200,json={'choices':[{'message':{'content':'سه واحد [S1]'},'finish_reason':'length'}]})
        with patch.dict(os.environ,{'AI_VERIFY':'1'}),patch.object(rag,'evidence',return_value=([hit],True)):
            result=await self.events('چند واحد؟')
        self.assertIn('پاسخ ناقص',result[-1]['result']['answer'])
        self.assertEqual(len(self.requests),1)

    async def test_dropped_reference_cannot_be_cited(self):
        hits=[rag.Hit(i,'a.pdf',i,'متن آزمایشی '*200,0,None,None,0,0,1) for i in range(1,8)]
        self.reply=lambda d:sse('منبع [S7]')
        with patch.dict(os.environ,{'NVIDIA_MAX_INPUT_TOKENS':'3000'}),patch.object(rag,'evidence',return_value=(hits,True)):
            result=await self.events('پرسش')
        answer=result[-1]['result']
        self.assertEqual(answer['sources'],[])
        self.assertIn('پوشش محدود',answer['answer'])
        self.assertIn('ارجاع معتبر',answer['answer'])

    async def test_truncated_verification_cannot_approve(self):
        hit=rag.Hit(1,'a.pdf',1,'واحد: ۳',0,None,None,0,0,1)
        self.reply=lambda d: httpx.Response(200,json={'choices':[{'message':{'content':'{"verdict":"ok"}'},'finish_reason':'length'}]}) if 'strict fact checker' in d['messages'][0]['content'] else sse('سه واحد [S1]')
        with patch.dict(os.environ,{'AI_VERIFY':'1'}),patch.object(rag,'evidence',return_value=([hit],True)):
            result=await self.events('چند واحد؟')
        self.assertIn('بررسی دوم کامل نشد',result[-1]['result']['answer'])
