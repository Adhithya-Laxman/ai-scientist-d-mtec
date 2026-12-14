"""Invented completions only; no real documents, credentials or HTTP traffic."""
import asyncio
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import httpx

from ai_scientist.runner import Execution, RunOptions, _answer, run_prepared
from ai_scientist.documents import PreparedPaper
from ai_scientist.results import RunStore
from ai_scientist.storage import file_hash,read_json
from ai_scientist.streaming_transport import SSEChatTransport, completion_from_sse


def events(*chunks, done=True):
    return ''.join('data: '+json.dumps(c, ensure_ascii=False)+'\n\n' for c in chunks).encode() + (b'data: [DONE]\n\n' if done else b'')


class StreamingTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_error_body_deadline_closes_response(self):
        closed = []
        class Body(httpx.AsyncByteStream):
            async def __aiter__(self):
                await asyncio.Event().wait()
                yield b''
            async def aclose(self):
                closed.append(True)
        class Respond(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request):
                return httpx.Response(503, stream=Body())
        async with httpx.AsyncClient(transport=SSEChatTransport(Respond(), total_timeout=.02)) as client:
            with self.assertRaises(httpx.ReadTimeout):
                await asyncio.wait_for(client.post('https://synthetic.invalid/chat/completions', json={}), .5)
        self.assertEqual(closed, [True])

    async def test_header_failure_preserves_evidence_from_inner_transport(self):
        def serve(request):
            error = httpx.RemoteProtocolError('Synthetic failure', request=request)
            error.wire_response_body = b'synthetic preserved partial wire'
            error.transport_trace = {'stream_received': True, 'chunks': 1}
            raise error
        async with httpx.AsyncClient(transport=SSEChatTransport(httpx.MockTransport(serve))) as client:
            with self.assertRaises(httpx.RemoteProtocolError) as caught:
                await client.post('https://synthetic.invalid/chat/completions', json={})
        self.assertEqual(caught.exception.wire_response_body, b'synthetic preserved partial wire')
        self.assertTrue(caught.exception.transport_trace['stream_received'])
        self.assertEqual(caught.exception.transport_trace['chunks'], 1)

    async def test_total_deadline_covers_waiting_for_headers(self):
        cancelled = asyncio.Event()
        class Waiting(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request):
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
        async with httpx.AsyncClient(transport=SSEChatTransport(Waiting(), total_timeout=.02)) as client:
            with self.assertRaises(httpx.ReadTimeout) as caught:
                await asyncio.wait_for(client.post('https://synthetic.invalid/chat/completions', json={}), .5)
        self.assertTrue(cancelled.is_set())
        self.assertFalse(caught.exception.transport_trace['stream_received'])
        self.assertTrue(caught.exception.transport_trace['total_deadline_exceeded'])
        self.assertEqual(caught.exception.wire_response_body, b'')

    async def test_active_stream_cannot_extend_total_request_deadline(self):
        class Endless(httpx.AsyncByteStream):
            async def __aiter__(self):
                while True:
                    await asyncio.sleep(.001)
                    yield b'data: {"choices":[]}\n\n'
        class Respond(httpx.AsyncBaseTransport):
            async def handle_async_request(self,request):
                return httpx.Response(200,headers={'content-type':'text/event-stream'},stream=Endless())
        transport=SSEChatTransport(Respond(),total_timeout=.02)
        async with httpx.AsyncClient(transport=transport,timeout=.02) as client:
            with self.assertRaises(httpx.ReadTimeout) as caught:
                await asyncio.wait_for(client.post('https://synthetic.invalid/chat/completions',json={}),.2)
        self.assertTrue(caught.exception.wire_response_body)
        self.assertTrue(caught.exception.transport_trace['total_deadline_exceeded'])

    def test_partial_stream_keeps_exact_evidence_and_spent_attempt_on_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','--quiet',folder],check=True)
            (repo/'.gitignore').write_text('results/\n')
            job='a'*64;body=b'data: synthetic partial token\n\n'*1000
            store=RunStore(repo,'partial-wire',{})
            try:
                store.event(dict(event='request_started',job_id=job,attempt=1))
                store.save_attempt(job,1,dict(wire_response_body=body,transport_error='ReadTimeout'))
            finally:store.close()
            resumed=RunStore(repo,'partial-wire',{},resume=True)
            try:
                self.assertEqual(resumed.started[job],1)
                self.assertFalse(resumed.records)
                wire=resumed.directory/'attempts'/job/'1.stream.sse.gz'
                self.assertEqual(gzip.decompress(wire.read_bytes()),body)
                self.assertLess(wire.stat().st_size,len(body)//10)
                meta=json.loads(wire.with_name('1.metadata.json').read_text())
                self.assertEqual(meta['transport_error'],'ReadTimeout')
                self.assertEqual(meta['wire_response_sha256'],hashlib.sha256(body).hexdigest())
                self.assertEqual(meta['wire_response_stored_sha256'],file_hash(wire))
            finally:resumed.close()

    async def test_transport_does_not_add_a_hidden_100_connection_ceiling(self):
        arrived=0;release=asyncio.Event()
        async def serve(reader,writer):
            nonlocal arrived
            try:
                header=await reader.readuntil(b'\r\n\r\n')
                length=int(next(line.split(b':',1)[1] for line in header.split(b'\r\n') if line.lower().startswith(b'content-length:')))
                await reader.readexactly(length);arrived+=1
                if arrived==128:release.set()
                await release.wait()
                writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}');await writer.drain()
            except (ConnectionError,asyncio.IncompleteReadError):pass
            finally:writer.close()
        server=await asyncio.start_server(serve,'127.0.0.1',0,backlog=256)
        async with server:
            url=f'http://127.0.0.1:{server.sockets[0].getsockname()[1]}/tokenize'
            try:
                async with httpx.AsyncClient(transport=SSEChatTransport(),timeout=httpx.Timeout(3,pool=.5)) as client:
                    responses=await asyncio.gather(*(client.post(url,json={}) for _ in range(128)))
                    self.assertEqual(len(responses),128)
            finally:release.set()
        self.assertEqual(arrived,128)

    async def test_real_http_read_timeout_uses_chunk_progress_without_increasing_timeout(self):
        async def serve(reader,writer):
            try:
                header=await reader.readuntil(b'\r\n\r\n')
                length=int(next(line.split(b':',1)[1] for line in header.split(b'\r\n') if line.lower().startswith(b'content-length:')))
                payload=json.loads(await reader.readexactly(length))
                if not payload.get('stream'):
                    await asyncio.sleep(.12)
                    return
                parts=[events({'choices':[{'index':0,'delta':{'content':str(i)},'finish_reason':None}]},done=False) for i in range(5)]
                parts.append(events({'choices':[{'index':0,'delta':{},'finish_reason':'stop'}]}))
                writer.write(b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: '+str(sum(map(len,parts))).encode()+b'\r\nConnection: close\r\n\r\n')
                for part in parts:
                    writer.write(part);await writer.drain();await asyncio.sleep(.015)
            except (ConnectionError,asyncio.IncompleteReadError):pass
            finally:writer.close()
        server=await asyncio.start_server(serve,'127.0.0.1',0)
        async with server:
            url=f'http://127.0.0.1:{server.sockets[0].getsockname()[1]}/chat/completions'
            timeout=httpx.Timeout(.05,connect=1)
            async with httpx.AsyncClient(timeout=timeout,trust_env=False) as client:
                with self.assertRaises(httpx.ReadTimeout):await client.post(url,json={'model':'synthetic','stream':False})
            async with httpx.AsyncClient(timeout=timeout,trust_env=False,transport=SSEChatTransport()) as client:
                response=await client.post(url,json={'model':'synthetic','stream':False})
            self.assertEqual(response.json()['choices'][0]['message']['content'],'01234')
            self.assertGreater(response.extensions['transport_trace']['received_seconds'],.05)

    async def test_runner_preserves_wire_bytes_hash_trace_and_final_answer(self):
        body=events({'id':'synthetic','choices':[{'index':0,'delta':{'content':'Four.'},'finish_reason':'stop'}],
                     'usage':{'prompt_tokens':3,'completion_tokens':2}})
        async def handler(request):return httpx.Response(200,headers={'content-type':'text/event-stream'},content=body)
        with tempfile.TemporaryDirectory() as folder:
            repo=Path(folder);subprocess.run(['git','init','--quiet',folder],check=True)
            (repo/'.gitignore').write_text('data/\nresults/\n')
            source=repo/'data/synthetic.md';source.parent.mkdir();source.write_text('Invented: 2+2?')
            paper=PreparedPaper('synthetic','markdown','Invented: 2+2?',fingerprint='synthetic')
            async with Execution('invented-secret',transport=SSEChatTransport(httpx.MockTransport(handler))) as execution:
                directory=await run_prepared([(source,paper)],['qwen3-8b'],repo=repo,run_id='synthetic-stream',execution=execution,
                    deployment_limits={'qwen3-8b':{'verified':True,'context_tokens':32768,'max_output_tokens':24000,'source':'synthetic'}},input_counter=lambda *args:10)
            metadata=next((directory/'attempts').glob('*/*.metadata.json'));d=read_json(metadata)
            wire=metadata.with_name(metadata.name.replace('.metadata.json','.stream.sse.gz'))
            self.assertEqual(gzip.decompress(wire.read_bytes()),body)
            self.assertEqual(d['wire_response_sha256'],hashlib.sha256(body).hexdigest())
            self.assertEqual(d['wire_response_stored_sha256'],file_hash(wire))
            self.assertEqual(d['wire_response_compression'],'gzip')
            self.assertFalse(wire.with_suffix('').exists())
            self.assertLess(wire.stat().st_size,len(body))
            self.assertTrue(d['transport_trace']['stream_received'])
            self.assertEqual(json.loads(next((directory/'jobs').glob('*.json')).read_text())['answer_markdown'],'Four.')
            self.assertEqual(json.loads((directory/'config.json').read_text())['transport']['mode'],'sse-chat-v1')
            self.assertNotIn('invented-secret',metadata.read_text())

    async def test_buffered_generation_times_out_but_stream_delivery_preserves_same_completion(self):
        requested=[]
        async def handler(request):
            payload=json.loads(request.content);requested.append(payload)
            if not payload.get('stream'):
                raise httpx.ReadTimeout('Synthetic server waits for complete generation',request=request)
            return httpx.Response(200,headers={'content-type':'text/event-stream'},content=events(
                {'id':'synthetic','model':'invented/model','choices':[{'index':0,'delta':{'role':'assistant','reasoning_content':'Compute. '},'finish_reason':None}]},
                {'id':'synthetic','model':'invented/model','choices':[{'index':0,'delta':{'content':'{"answer":'},'finish_reason':None}]},
                {'id':'synthetic','model':'invented/model','choices':[{'index':0,'delta':{'content':'4}'},'finish_reason':'stop'}], 'usage':{'prompt_tokens':7,'completion_tokens':5}}))
        payload={'model':'invented/model','messages':[{'role':'user','content':'Synthetic: 2+2?'}],
                 'stream':False,'temperature':0.7,'max_tokens':131072}
        options=RunOptions(request_timeout=600)
        async with Execution('invented',transport=httpx.MockTransport(handler),options=options) as execution:
            with self.assertRaises(httpx.ReadTimeout):await execution.post(payload,lambda:None)
        async with Execution('invented',transport=SSEChatTransport(httpx.MockTransport(handler)),options=options) as execution:
            response=await execution.post(payload,lambda:None)
        self.assertEqual(_answer(response.json())['answer_markdown'],'{"answer":4}')
        self.assertEqual(response.json()['choices'][0]['message']['reasoning_content'],'Compute. ')
        self.assertEqual(response.extensions['wire_response_body'][-14:],b'data: [DONE]\n\n')
        changed={k for k in requested[0].keys()|requested[1].keys() if requested[0].get(k)!=requested[1].get(k)}
        self.assertEqual(changed,{'stream','stream_options'})
        self.assertFalse(payload['stream'])
        self.assertEqual(requested[1]['max_tokens'],131072)

    async def test_tokenizer_request_is_never_rewritten(self):
        seen=[]
        async def handler(request):seen.append(json.loads(request.content));return httpx.Response(200,json={'count':5})
        payload={'model':'invented/model','messages':[]}
        async with Execution('invented',transport=SSEChatTransport(httpx.MockTransport(handler))) as execution:
            response=await execution.post(payload,lambda:None,'tokenize')
        self.assertEqual(seen,[payload]);self.assertEqual(response.json(),{'count':5})

    async def test_truncated_stream_is_not_a_successful_response(self):
        body=events({'choices':[{'index':0,'delta':{'content':'partial'},'finish_reason':None}]},done=False)
        async def handler(request):return httpx.Response(200,headers={'content-type':'text/event-stream'},content=body)
        async with Execution('invented',transport=SSEChatTransport(httpx.MockTransport(handler))) as execution:
            with self.assertRaises(httpx.RemoteProtocolError) as caught:
                await execution.post({'model':'invented/model'},lambda:None)
        self.assertEqual(caught.exception.wire_response_body,body)

    async def test_nonstream_json_and_error_responses_are_preserved(self):
        async def handler(request):return httpx.Response(503,json={'error':{'type':'synthetic_unavailable'}})
        async with Execution('invented',transport=SSEChatTransport(httpx.MockTransport(handler))) as execution:
            response=await execution.post({'model':'invented/model'},lambda:None)
        self.assertEqual(response.status_code,503);self.assertEqual(response.json()['error']['type'],'synthetic_unavailable')


class StreamAssemblyTests(unittest.TestCase):
    def test_repeated_tool_type_is_stable_while_name_and_arguments_are_fragments(self):
        def body(second_type):
            return events({'choices':[{'index':0,'delta':{'tool_calls':[{'index':0,'type':'function',
                'function':{'name':'ad','arguments':'{"x":'}}]},'finish_reason':None}]},
                {'choices':[{'index':0,'delta':{'tool_calls':[{'index':0,'type':second_type,
                'function':{'name':'d','arguments':'4}'}}]},'finish_reason':'tool_calls'}]})
        call=completion_from_sse(body('function'))['choices'][0]['message']['tool_calls'][0]
        self.assertEqual(call,{'type':'function','function':{'name':'add','arguments':'{"x":4}'}})
        with self.assertRaisesRegex(ValueError,'Conflicting streamed message field'):
            completion_from_sse(body('custom'))

    def test_tool_fragments_unicode_usage_and_finish_reason_preserved(self):
        body=events({'id':'synthetic','choices':[{'index':0,'delta':{'role':'assistant','content':'é',
            'tool_calls':[{'index':0,'id':'call','type':'function','function':{'name':'add','arguments':'{"x":'}}]},'finish_reason':None}]},
            {'id':'synthetic','choices':[{'index':0,'delta':{'content':'東',
            'tool_calls':[{'index':0,'function':{'arguments':'4}'}}]},'finish_reason':'tool_calls'}]},
            {'id':'synthetic','choices':[],'usage':{'prompt_tokens':4,'completion_tokens':8}})
        d=completion_from_sse(body)
        self.assertEqual(d['choices'][0]['message']['content'],'é東')
        self.assertEqual(d['choices'][0]['message']['tool_calls'][0]['function']['arguments'],'{"x":4}')
        self.assertEqual(d['choices'][0]['finish_reason'],'tool_calls')
        self.assertEqual(d['usage'],{'prompt_tokens':4,'completion_tokens':8})

    def test_missing_finish_reason_rejected_and_length_not_promoted(self):
        with self.assertRaises(ValueError):completion_from_sse(events({'choices':[{'index':0,'delta':{'content':'partial'},'finish_reason':None}]}))
        d=completion_from_sse(events({'choices':[{'index':0,'delta':{'content':'partial'},'finish_reason':'length'}]}))
        self.assertEqual(_answer(d)['status'],'incomplete')


if __name__=='__main__':unittest.main()
