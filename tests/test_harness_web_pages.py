"""Synthetic page content, mocked HTTP and mocked DNS only."""

import ipaddress
import unittest
from unittest.mock import patch

import httpx

from ai_scientist_harness.web_pages import extract_page_text, fetch_page


PUBLIC_IP = '93.184.216.34'


def dns(host, port, *args, **kwargs):
    address = '127.0.0.1' if host in {'localhost', 'internal.example'} else PUBLIC_IP
    try:
        ipaddress.ip_address(host)
        address = host
    except ValueError:
        pass
    return [(2, 1, 6, '', (address, port))]


class WebPageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        patcher = patch('socket.getaddrinfo', side_effect=dns)
        self.resolver = patcher.start()
        self.addCleanup(patcher.stop)

    def test_extraction_keeps_main_text_headings_and_tables(self):
        markup = '''<body><header>Site header</header><nav>Navigation</nav>
          <main><header><h1>Article heading</h1></header><p>Cash &amp; credit</p>
          <table><tr><th>Term</th><th>Value</th></tr><tr><td>Rate</td><td>5%</td></tr></table>
          <style>css junk</style><script>script junk</script><aside>Aside junk</aside>
          <p aria-hidden="true">Hidden junk</p></main><footer>Footer junk</footer></body>'''
        text = extract_page_text(markup)
        for value in ['Article heading', 'Cash & credit', 'Term | Value', 'Rate | 5%']:
            self.assertIn(value, text)
        for value in ['Site header', 'Navigation', 'css junk', 'script junk', 'Aside junk', 'Hidden junk', 'Footer junk']:
            self.assertNotIn(value, text)

    def test_extraction_falls_back_to_body_and_handles_fragments(self):
        self.assertEqual(extract_page_text('<div><p>Body evidence</p><p>Second line</p></div>'),
                         'Body evidence\nSecond line')
        self.assertEqual(extract_page_text('<article><script>ignored</script></article><p>Fallback</p>'), 'Fallback')

    async def test_pin_connection_to_validated_address_with_host_and_sni(self):
        seen = []
        def handler(request):
            seen.append(request)
            return httpx.Response(200, headers={'content-type': 'text/html'}, text='<article><p>Evidence</p></article>')
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            value = await fetch_page('https://source.example/article#section', client)
        self.assertEqual(value['page_status'], 'fetched')
        self.assertEqual(value['page_url'], 'https://source.example/article')
        self.assertEqual(seen[0].url.host, PUBLIC_IP)
        self.assertEqual(seen[0].headers['host'], 'source.example')
        self.assertEqual(seen[0].headers['connection'], 'close')
        self.assertEqual(seen[0].extensions['sni_hostname'], 'source.example')
        self.assertEqual(self.resolver.call_count, 1)

    async def test_unsafe_schemes_credentials_ports_and_private_addresses_never_fetched(self):
        requests = []
        transport = httpx.MockTransport(lambda r: requests.append(r) or httpx.Response(200))
        urls = ['file:///etc/passwd', 'https://user:password@source.example/',
                'http://source.example:8080/', 'http://source.example:0/',
                'https://[broken', 'http://127.0.0.1/', 'http://10.0.0.1/',
                'http://169.254.169.254/', 'http://[::1]/', 'http://localhost/',
                'https://internal.example/', 'http://224.0.0.1/', 'https://[::ffff:127.0.0.1]/']
        async with httpx.AsyncClient(transport=transport) as client:
            for url in urls:
                with self.subTest(url=url):
                    self.assertEqual((await fetch_page(url, client))['page_status'], 'unavailable')
        self.assertEqual(requests, [])

    async def test_mixed_public_and_private_dns_results_are_blocked(self):
        self.resolver.side_effect = None
        self.resolver.return_value = [(2, 1, 6, '', (PUBLIC_IP, 443)), (2, 1, 6, '', ('127.0.0.1', 443))]
        seen = []
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: seen.append(r) or httpx.Response(200))) as client:
            result = await fetch_page('https://source.example/', client)
        self.assertEqual(result['page_error'], 'nonpublic_address')
        self.assertEqual(seen, [])

    async def test_redirect_is_checked_even_when_client_auto_redirects(self):
        seen = []
        def handler(request):
            seen.append(request)
            return httpx.Response(302, headers={'location': 'http://127.0.0.1/private'})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True) as client:
            result = await fetch_page('https://source.example/', client)
        self.assertEqual(result['page_error'], 'nonpublic_address')
        self.assertEqual(len(seen), 1)

    async def test_public_redirect_updates_provenance_and_checks_each_host(self):
        seen = []
        def handler(request):
            seen.append(request)
            if len(seen) == 1:
                return httpx.Response(302, headers={'location': 'https://other.example/article'})
            return httpx.Response(200, headers={'content-type': 'text/plain'}, text='Redirected evidence')
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await fetch_page('https://source.example/', client)
        self.assertEqual(result['page_url'], 'https://other.example/article')
        self.assertEqual([r.headers['host'] for r in seen], ['source.example', 'other.example'])
        self.assertEqual([c.args[0] for c in self.resolver.call_args_list], ['source.example', 'other.example'])

    async def test_redirect_loop_is_bounded(self):
        seen = []
        def handler(request):
            seen.append(request)
            return httpx.Response(302, headers={'location': '/again'})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await fetch_page('https://source.example/', client)
        self.assertEqual(result['page_error'], 'redirect_limit')
        self.assertEqual(len(seen), 4)

    async def test_rejects_large_stream_before_consuming_the_whole_response(self):
        class Body(httpx.AsyncByteStream):
            def __init__(self):
                self.reads, self.closed = 0, False
            async def __aiter__(self):
                for _ in range(20):
                    self.reads += 1
                    yield b'x' * 65_536
            async def aclose(self):
                self.closed = True
        body = Body()
        async with httpx.AsyncClient(transport=httpx.MockTransport(
                lambda r: httpx.Response(200, headers={'content-type': 'text/html'}, stream=body))) as client:
            with patch('ai_scientist_harness.web_pages.MAX_PAGE_BYTES', 70_000):
                result = await fetch_page('https://source.example/', client)
        self.assertEqual(result['page_error'], 'page_too_large')
        self.assertEqual(body.reads, 2)
        self.assertTrue(body.closed)

    async def test_unsupported_empty_and_oversized_pages_are_labelled(self):
        cases = [({'content-type': 'application/pdf'}, b'%PDF-1.7', 'unsupported_content_type'),
                 ({'content-type': 'text/html', 'content-encoding': 'br'}, b'compressed', 'unsupported_content_encoding'),
                 ({'content-type': 'text/html', 'content-length': '2000000'}, b'x', 'page_too_large'),
                 ({'content-type': 'text/html'}, b'<script>nothing readable</script>', 'empty_page_text')]
        for headers, body, expected in cases:
            with self.subTest(expected=expected):
                async with httpx.AsyncClient(transport=httpx.MockTransport(
                        lambda r: httpx.Response(200, headers=headers, content=body))) as client:
                    self.assertEqual((await fetch_page('https://source.example/', client))['page_error'], expected)

    async def test_output_text_is_bounded_and_truncation_is_recorded(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(
                200, headers={'content-type': 'text/plain'}, text='x' * 7000))) as client:
            result = await fetch_page('https://source.example/', client)
        self.assertEqual(len(result['passage']), 6000)
        self.assertTrue(result['page_truncated'])

    async def test_network_failures_are_categories_without_raw_errors(self):
        def handler(request):
            raise httpx.ReadTimeout('Do not expose this raw response', request=request)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await fetch_page('https://source.example/', client)
        self.assertEqual(result, {'page_status': 'unavailable', 'page_error': 'ReadTimeout'})

    async def test_pathological_html_depth_is_bounded(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(
                200, headers={'content-type': 'text/html'}, text='<div>' * 300))) as client:
            result = await fetch_page('https://source.example/', client)
        self.assertEqual(result['page_error'], 'extraction_depth_limit')

    async def test_unknown_page_charset_uses_utf8_fallback(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(
                200, headers={'content-type': 'text/html; charset=unknown-encoding'},
                content=b'<p>Readable evidence</p>'))) as client:
            result = await fetch_page('https://source.example/', client)
        self.assertEqual(result['passage'], 'Readable evidence')


if __name__ == '__main__':
    unittest.main()
