"""Receive chat progress while preserving the final completion and raw SSE.

Only wire delivery changes. Tokenizers and all model generation parameters pass
through unchanged. A partial stream never becomes a successful completion.
"""
import asyncio
import json
import time
import httpx


def _merge(target, delta):
    for key, value in delta.items():
        if value is None:
            continue
        if key == 'tool_calls':
            calls = target.setdefault(key, {})
            for call in value:
                index = call.get('index')
                if type(index) is not int or index < 0:
                    raise ValueError('Invalid streamed tool index')
                _merge(calls.setdefault(index, {}), {k:v for k,v in call.items() if k != 'index'})
        elif isinstance(value, dict):
            _merge(target.setdefault(key, {}), value)
        elif isinstance(value, str) and key not in {'role', 'type'}:
            target[key] = target.get(key, '') + value
        elif key in target and target[key] != value:
            raise ValueError('Conflicting streamed message field')
        else:
            target[key] = value


def completion_from_sse(body):
    choices, result, done = {}, {'object':'chat.completion'}, False
    for event in body.decode('utf-8').replace('\r\n', '\n').split('\n\n'):
        data = '\n'.join(line[5:].lstrip(' ') for line in event.splitlines() if line.startswith('data:'))
        if not data:
            continue
        if done:
            raise ValueError('Data follows stream terminator')
        if data == '[DONE]':
            done = True
            continue
        chunk = json.loads(data)
        if not isinstance(chunk, dict) or 'error' in chunk or not isinstance(chunk.get('choices'), list):
            raise ValueError('Invalid streamed completion event')
        for key in ('id', 'model', 'created', 'system_fingerprint'):
            if key in chunk:
                result.setdefault(key, chunk[key])
        if chunk.get('usage') is not None:
            result['usage'] = chunk['usage']
        for item in chunk['choices']:
            index = item.get('index')
            if type(index) is not int or index < 0 or not isinstance(item.get('delta'), dict):
                raise ValueError('Invalid streamed choice')
            choice = choices.setdefault(index, {'index':index, 'message':{}, 'finish_reason':None})
            _merge(choice['message'], item['delta'])
            finish = item.get('finish_reason')
            if finish is not None:
                if choice['finish_reason'] not in (None, finish):
                    raise ValueError('Conflicting streamed finish reason')
                choice['finish_reason'] = finish
    if not done or not choices or any(v['finish_reason'] is None for v in choices.values()):
        raise ValueError('Incomplete streamed completion')
    for choice in choices.values():
        message = choice['message']
        if 'tool_calls' in message:
            message['tool_calls'] = [v for _,v in sorted(message['tool_calls'].items())]
    result['choices'] = [v for _,v in sorted(choices.items())]
    return result


class SSEChatTransport(httpx.AsyncBaseTransport):
    def __init__(self, transport=None, *, total_timeout=None):
        # Execution owns the global in-flight cap; a second pool cap rejects admitted work.
        self.total_timeout = total_timeout
        self.inner = transport or httpx.AsyncHTTPTransport(limits=httpx.Limits(max_connections=None))
        self.descriptor = {'mode':'sse-chat-v1', 'stream':True, 'include_usage':True, 'preserve_raw_stream':True}
        if total_timeout is not None:self.descriptor['total_timeout_seconds'] = total_timeout

    async def handle_async_request(self, request):
        if request.method != 'POST' or not request.url.path.endswith('/chat/completions'):
            return await self.inner.handle_async_request(request)
        payload = json.loads(await request.aread())
        overrides = {'stream':True, 'stream_options':{**payload.get('stream_options', {}), 'include_usage':True}}
        headers = request.headers.copy()
        headers.pop('content-length', None)
        wire = httpx.Request(request.method, request.url, headers=headers,
            json={**payload, **overrides}, extensions=request.extensions)
        began = time.monotonic()
        trace = {'mode':'sse-chat-v1', 'wire_request_overrides':overrides,
                 'headers_seconds':None, 'stream_received':False}
        response, parts = None, []
        try:
            # The total deadline covers headers and body; HTTP read timeouts measure silence.
            async with asyncio.timeout(self.total_timeout):
                response = await self.inner.handle_async_request(wire)
                trace['headers_seconds'] = time.monotonic()-began
                if not response.is_success or 'text/event-stream' not in response.headers.get('content-type', '').lower():
                    response.extensions['transport_trace'] = trace
                    await response.aread()
                    return response
                trace['stream_received'] = True
                async for part in response.aiter_bytes():
                    if part and not parts:
                        trace['first_chunk_seconds'] = time.monotonic()-began
                    parts.append(part)
            body = b''.join(parts)
            trace.update(chunks=len(parts), bytes=len(body), received_seconds=time.monotonic()-began)
            try:
                completion = completion_from_sse(body)
            except (ValueError, TypeError, KeyError, AttributeError):
                raise httpx.RemoteProtocolError('Invalid or incomplete streamed completion', request=request) from None
        except (httpx.RequestError, TimeoutError) as error:
            if isinstance(error, TimeoutError):
                trace['total_deadline_exceeded'] = True
                error = httpx.ReadTimeout('Stream total request deadline exceeded', request=request)
            body = b''.join(parts)
            if not trace['stream_received']:
                body = getattr(error, 'wire_response_body', body)
                trace.update(getattr(error, 'transport_trace', {}))
            trace.update(chunks=len(parts) if parts else trace.get('chunks', 0),
                         bytes=len(body), received_seconds=time.monotonic()-began)
            error.wire_response_body = body
            error.transport_trace = trace
            raise error
        finally:
            if response is not None:
                await response.aclose()
        headers = response.headers.copy()
        for key in ('content-length', 'content-encoding', 'transfer-encoding'):
            headers.pop(key, None)
        headers['content-type'] = 'application/json'
        return httpx.Response(response.status_code, headers=headers, json=completion, request=request,
            extensions={'wire_response_body':body, 'transport_trace':trace})

    async def aclose(self):
        await self.inner.aclose()
