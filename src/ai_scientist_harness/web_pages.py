"""Bounded public-page retrieval; no scripts, browser execution or model calls."""

import asyncio
from datetime import datetime, timezone
from html.parser import HTMLParser
import ipaddress
import socket

import httpx

MAX_PAGE_BYTES = 1_000_000
MAX_PAGE_CHARACTERS = 6_000
MAX_REDIRECTS = 3


class PageUnavailable(ValueError):
    """A safe category for an unavailable source, never a raw server error."""


class MainTextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.body, self.main = [], [], []

    def append(self, text):
        if self.stack and self.stack[-1][1]:
            return
        self.body.append(text)
        if self.stack and self.stack[-1][2]:
            self.main.append(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        suppressed = bool(self.stack and self.stack[-1][1])
        main = tag in {'main', 'article'} or bool(self.stack and self.stack[-1][2])
        suppressed |= tag in {'head', 'nav', 'footer', 'aside', 'script', 'style', 'noscript',
                              'svg', 'canvas', 'form', 'button', 'template', 'iframe'}
        suppressed |= tag == 'header' and not main
        suppressed |= 'hidden' in attrs or attrs.get('aria-hidden') == 'true'
        suppressed |= attrs.get('role') in {'navigation', 'banner', 'contentinfo'}
        if tag in {'p', 'div', 'section', 'article', 'main', 'li', 'tr', 'h1', 'h2', 'h3', 'h4', 'br'}:
            self.append('\n')
        if tag not in {'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link',
                       'meta', 'param', 'source', 'track', 'wbr'}:
            if len(self.stack) >= 200:
                raise PageUnavailable('extraction_depth_limit')
            self.stack.append((tag, suppressed, main))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if tag in {'td', 'th'}:
            self.append(' | ')
        elif tag in {'p', 'div', 'section', 'article', 'main', 'li', 'tr', 'h1', 'h2', 'h3', 'h4'}:
            self.append('\n')
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                del self.stack[index:]
                break

    def handle_data(self, data):
        self.append(data)


def extract_page_text(markup):
    parser = MainTextParser()
    parser.feed(markup)
    parser.close()
    # Prefer semantic article/main content; older pages still have a body fallback.
    parts = parser.main if ''.join(parser.main).strip() else parser.body
    return '\n'.join(' '.join(line.split()) for line in ''.join(parts).splitlines() if line.strip())


async def public_target(value):
    url = httpx.URL(value)
    port = url.port if url.port is not None else (443 if url.scheme == 'https' else 80)
    if (url.scheme not in {'https', 'http'} or not url.host or '%' in url.host or url.username or url.password
            or port not in {80, 443}):
        raise PageUnavailable('unsafe_url')
    addresses = await asyncio.get_running_loop().getaddrinfo(url.host, port, type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(row[4][0]).is_global
                            or ipaddress.ip_address(row[4][0]).is_multicast for row in addresses):
        raise PageUnavailable('nonpublic_address')
    # Pin the checked address: a second DNS lookup must not reach a private host.
    return url.copy_with(fragment=None), url.copy_with(host=addresses[0][4][0], fragment=None)


async def fetch_page(value, client):
    try:
        async with asyncio.timeout(20):
            for hop in range(MAX_REDIRECTS + 1):
                url, target = await public_target(value)
                headers = {'Host': url.netloc.decode('ascii'), 'Accept': 'text/html,application/xhtml+xml,text/plain',
                           'Accept-Encoding': 'identity', 'Connection': 'close'}
                # Closing each connection also prevents TLS/SNI reuse across hosts sharing an IP.
                async with client.stream('GET', target, headers=headers, follow_redirects=False, timeout=10,
                                         extensions={'sni_hostname': url.raw_host.decode('ascii')}) as response:
                    if response.is_redirect:
                        if hop == MAX_REDIRECTS or not response.headers.get('location'):
                            raise PageUnavailable('redirect_limit')
                        value = str(url.join(response.headers['location']))
                        continue
                    response.raise_for_status()
                    kind = response.headers.get('content-type', '').split(';')[0].strip().lower()
                    if kind not in {'text/html', 'application/xhtml+xml', 'text/plain'}:
                        raise PageUnavailable('unsupported_content_type')
                    # No decompression bombs: compliant servers honour Accept-Encoding: identity.
                    if response.headers.get('content-encoding', 'identity').lower() not in {'', 'identity'}:
                        raise PageUnavailable('unsupported_content_encoding')
                    if int(response.headers.get('content-length', '0')) > MAX_PAGE_BYTES:
                        raise PageUnavailable('page_too_large')
                    body = bytearray()
                    async for chunk in response.aiter_bytes(chunk_size=65_536):
                        body.extend(chunk)
                        if len(body) > MAX_PAGE_BYTES:
                            raise PageUnavailable('page_too_large')
                    text = body.decode(response.encoding or 'utf-8', errors='replace')
                    text = extract_page_text(text) if kind != 'text/plain' else text.strip()
                    if not text:
                        raise PageUnavailable('empty_page_text')
                    return {'page_status': 'fetched', 'page_url': str(url),
                            'passage': text[:MAX_PAGE_CHARACTERS],
                            'page_truncated': len(text) > MAX_PAGE_CHARACTERS,
                            'page_retrieved_date': datetime.now(timezone.utc).strftime('%Y-%m-%d')}
    except PageUnavailable as error:
        category = str(error)
    except httpx.HTTPStatusError as error:
        category = 'http_' + str(error.response.status_code)
    except (httpx.HTTPError, OSError, ValueError, TimeoutError) as error:
        category = type(error).__name__
    return {'page_status': 'unavailable', 'page_error': category}
