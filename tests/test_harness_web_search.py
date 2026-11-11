"""Tests for the harness web search and passage extraction tool."""

import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from ai_scientist_harness.graph import Variant, _unit_graph
from ai_scientist_harness.web_search import (
    DuckDuckGoParser,
    WebSearcher,
    MAX_WEB_CONTEXT_CHARACTERS,
    _clean_url,
    _extract_date,
    extract_blocks,
    format_result,
    parse_duckduckgo_html,
    run_search_blocks,
)

PUBLIC_DNS = [(2, 1, 6, '', ('93.184.216.34', 443))]

SAMPLE_DDG_HTML = """
<!DOCTYPE html>
<html>
<body>
  <div class="result results_links results_links_deep web-result">
    <a class="result__a" href="https://duckduckgo.com/l/?kh=-1&uddg=https%3A%2F%2Fwww.efd.admin.ch%2Ftax-rates">
      Swiss Corporate Tax Rates 2023 - Official Portal
    </a>
    <a class="result__snippet" href="#">
      2023-01-15 The effective corporate income tax rate in Switzerland varies between cantons, generally from 11.9% to 21.6%.
    </a>
  </div>
  <div class="result results_links results_links_deep web-result">
    <a class="result__a" href="https://example.org/article">
      Taxation in Europe Overview
    </a>
    <div class="result__snippet">
      May 10, 2023 Switzerland maintains a competitive federal corporate tax system with cantonal variations.
    </div>
  </div>
</body>
</html>
"""


class WebSearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # All HTTP is mocked; page validation must not resolve real hosts either.
        patcher = patch('socket.getaddrinfo', return_value=PUBLIC_DNS)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_search_fetches_two_pages_and_returns_clean_content(self):
        requests = []
        search_html = SAMPLE_DDG_HTML + '''
          <a class="result__a" href="https://third.example/unused">Third</a>
          <div class="result__snippet">Third search summary</div>'''
        page = '''<html><head><title>Ignore title</title></head><body>
          <nav>MENU JUNK</nav><p>Outside article</p>
          <main><h1>Discounting</h1><p>Actual page evidence absent from the snippet.</p>
          <table><tr><th>Year</th><th>Cash flow</th></tr><tr><td>1</td><td>110</td></tr></table>
          <script>SCRIPT JUNK</script><div hidden>HIDDEN JUNK</div></main>
          <footer>FOOTER JUNK</footer></body></html>'''
        def handler(request):
            requests.append(request)
            return httpx.Response(200, text=search_html if request.method == 'POST' else page,
                                  headers={'content-type': 'text/html'})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            results = await WebSearcher(client=client).search('public discounting definition')
        self.assertEqual(len([r for r in requests if r.method == 'GET']), 2)
        self.assertEqual([r['page_status'] for r in results], ['fetched', 'fetched', 'not_selected'])
        text = await run_search_blocks(['public discounting definition'], AsyncMock(return_value=results))
        self.assertIn('Actual page evidence absent from the snippet.', text)
        self.assertIn('Year | Cash flow', text)
        self.assertIn('1 | 110', text)
        for junk in ['MENU JUNK', 'SCRIPT JUNK', 'HIDDEN JUNK', 'FOOTER JUNK', 'Outside article']:
            self.assertNotIn(junk, text)
        self.assertIn('https://www.efd.admin.ch/tax-rates', text)
        self.assertIn('Fetched webpage', text)
        for request in requests:
            if request.method == 'GET':
                self.assertEqual(request.url.host, '93.184.216.34')
                self.assertIn(request.headers['host'], ['www.efd.admin.ch', 'example.org'])
                self.assertEqual(request.extensions['sni_hostname'], request.headers['host'])

    async def test_page_failure_is_a_snippet_fallback_and_is_retried_from_cached_search(self):
        healthy = False
        requests = []
        def handler(request):
            requests.append(request)
            if request.method == 'POST':
                return httpx.Response(200, text=SAMPLE_DDG_HTML)
            return httpx.Response(200, text='Actual full source evidence', headers={'content-type': 'text/plain'}) if healthy else httpx.Response(503)
        with tempfile.TemporaryDirectory() as folder:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                searcher = WebSearcher(cache_dir=Path(folder), client=client)
                results = await searcher.search('public concept')
                text = await run_search_blocks(['public concept'], AsyncMock(return_value=results))
                self.assertIn('Search snippet only; page http_503', text)
                healthy = True
                results = await searcher.search('public concept')
        self.assertTrue(all(r['page_status'] == 'fetched' for r in results))
        self.assertTrue(all('page_error' not in r for r in results))
        self.assertEqual(sum(r.method == 'POST' for r in requests), 1)
        self.assertEqual(sum(r.method == 'GET' for r in requests), 4)

    async def test_old_snippet_cache_is_preserved_but_not_used_as_page_evidence(self):
        query = 'public definition'
        with tempfile.TemporaryDirectory() as folder:
            old = Path(folder)/(hashlib.sha256(query.encode()).hexdigest() + '.json')
            old.write_text(json.dumps([{'url': 'https://old.example/', 'snippet': 'Old snippet'}]))
            before = old.read_bytes()
            requests = []
            def handler(request):
                requests.append(request)
                return httpx.Response(200, text=SAMPLE_DDG_HTML if request.method == 'POST' else 'Page evidence',
                                      headers={'content-type': 'text/html'})
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                results = await WebSearcher(cache_dir=Path(folder), client=client).search(query)
            self.assertEqual(old.read_bytes(), before)
            self.assertTrue(all(r['page_status'] == 'fetched' for r in results))
            self.assertEqual(len(list(Path(folder).glob('web-pages-v1-*.json'))), 1)
            self.assertEqual(sum(r.method == 'POST' for r in requests), 1)

    async def test_web_evidence_context_has_an_explicit_total_bound(self):
        results = [{'title': 'Source', 'url': 'https://source.example/', 'passage': 'x' * 6000,
                    'page_status': 'fetched'} for _ in range(3)]
        text = await run_search_blocks(['query one', 'query two', 'query three'], AsyncMock(return_value=results))
        self.assertLessEqual(len(text), MAX_WEB_CONTEXT_CHARACTERS)
        self.assertTrue(text.endswith('[Web evidence truncated at context limit.]'))

    def test_extract_blocks(self):
        text = (
            "Let me look up the tax rates.\n"
            "```search\n"
            "Swiss corporate income tax rates 2023\n"
            "```\n"
            "and also inflation:\n"
            "```search\n"
            "query: Switzerland inflation rate 2023\n"
            "```\n"
            "and calculations:\n"
            "```calc\n"
            "x = 10 * 2\n"
            "```"
        )
        queries = extract_blocks(text)
        self.assertEqual(
            queries,
            [
                "Swiss corporate income tax rates 2023",
                "Switzerland inflation rate 2023",
            ],
        )

    def test_extract_blocks_bounds(self):
        text = "\n".join(f"```search\nquery {i}\n```" for i in range(10))
        queries = extract_blocks(text)
        self.assertEqual(len(queries), 3)

    def test_clean_url(self):
        ddg_href = "https://duckduckgo.com/l/?kh=-1&uddg=https%3A%2F%2Fexample.com%2Fdoc%3Fid%3D1"
        self.assertEqual(_clean_url(ddg_href), "https://example.com/doc?id=1")
        self.assertEqual(_clean_url("//example.com/path"), "https://example.com/path")
        self.assertEqual(_clean_url("https://normal.com"), "https://normal.com")

    def test_extract_date(self):
        self.assertEqual(_extract_date("Published 2023-04-15 by Federal Office"), "2023-04-15")
        self.assertEqual(_extract_date("Updated May 12, 2023 in Bern"), "May 12, 2023")
        self.assertEqual(_extract_date("No dates here in this summary"), "")

    def test_parse_duckduckgo_html(self):
        results = parse_duckduckgo_html(SAMPLE_DDG_HTML)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["url"], "https://www.efd.admin.ch/tax-rates")
        self.assertIn("Swiss Corporate Tax Rates 2023", results[0]["title"])
        self.assertIn("11.9% to 21.6%", results[0]["snippet"])
        self.assertEqual(results[1]["url"], "https://example.org/article")

    def test_format_result(self):
        result = {
            "title": "Swiss Tax Rates",
            "url": "https://example.com",
            "snippet": "2023-01-15 Federal and cantonal corporate rates.",
        }
        formatted = format_result(result, retrieved_date="2026-11-03")
        self.assertIn("Title: Swiss Tax Rates", formatted)
        self.assertIn("URL: https://example.com", formatted)
        self.assertIn("Date: 2023-01-15 (Retrieved: 2026-11-03)", formatted)
        self.assertIn("Passage: 2023-01-15 Federal and cantonal corporate rates.", formatted)

    async def test_searcher_cached_and_mocked(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir) / "cache"

            mock_transport = httpx.MockTransport(lambda req: httpx.Response(200, text=SAMPLE_DDG_HTML))
            async with httpx.AsyncClient(transport=mock_transport) as client:
                searcher = WebSearcher(cache_dir=cache_dir, client=client)

                # First call: hits mocked transport and populates cache
                results = await searcher.search("Swiss tax rates")
                self.assertEqual(len(results), 2)
                self.assertEqual(results[0]["url"], "https://www.efd.admin.ch/tax-rates")

                # Verify cache file exists
                cache_files = list(cache_dir.glob("*.json"))
                self.assertEqual(len(cache_files), 1)

                # Second call with failing client: should serve from cache!
                failing_transport = httpx.MockTransport(lambda req: httpx.Response(500))
                async with httpx.AsyncClient(transport=failing_transport) as bad_client:
                    cached_searcher = WebSearcher(cache_dir=cache_dir, client=bad_client)
                    cached_results = await cached_searcher.search("Swiss tax rates")
                    self.assertEqual(len(cached_results), 2)
                    self.assertEqual(cached_results[0]["url"], "https://www.efd.admin.ch/tax-rates")

    async def test_temporary_search_errors_are_retried_instead_of_cached_forever(self):
        healthy = [False]
        def handler(request):
            return httpx.Response(200, text=SAMPLE_DDG_HTML) if healthy[0] else httpx.Response(503)
        with tempfile.TemporaryDirectory() as folder:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                searcher = WebSearcher(cache_dir=Path(folder), client=client)
                error = await searcher.search('invented public concept')
                self.assertEqual(error[0]['title'], 'Search error')
                self.assertEqual(list(Path(folder).glob('*.json')), [])
                # Older versions persisted this operational failure; it is not useful evidence.
                searcher._cache_path('invented public concept').write_text(json.dumps(error))
                healthy[0] = True
                recovered = await searcher.search('invented public concept')
                self.assertEqual(len(recovered), 2)
                self.assertTrue(recovered[0]['url'])

    async def test_searcher_handles_network_error_gracefully(self):
        failing_transport = httpx.MockTransport(lambda req: httpx.Response(500))
        async with httpx.AsyncClient(transport=failing_transport) as client:
            searcher = WebSearcher(client=client)
            results = await searcher.search("Failing query")
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["title"], "Search error")
            self.assertIn("unavailable", results[0]["snippet"])

    async def test_run_search_blocks(self):
        async def fake_search(query):
            return [{
                "title": f"Result for {query}",
                "url": f"https://example.com/{query.replace(' ', '_')}",
                "snippet": f"Information about {query}.",
                "retrieved_date": "2026-11-03",
            }]

        text = await run_search_blocks(["Swiss VAT rate", "Corporate tax"], fake_search)
        self.assertIn('Search query: "Swiss VAT rate"', text)
        self.assertIn("https://example.com/Swiss_VAT_rate", text)
        self.assertIn('Search query: "Corporate tax"', text)

    async def test_combined_draft_runs_search_and_calculator_before_followup(self):
        prompts_seen = []
        class Calls:
            async def text(self, prompt, step):
                prompts_seen.append(prompt)
                text = ('```search\npublic arithmetic concept\n```\n```calc\n2+2\n```'
                        if len(prompts_seen) == 1 else 'The answer is 4.')
                return {'status': 'success', 'text': text, 'error_category': ''}
            async def search(self, queries):
                return 'PUBLIC_SEARCH_FEEDBACK'
            async def final(self, prompt, step):
                return {'answer': {'value': '4'}, 'error_category': ''}

        state = await _unit_graph(Calls(), Variant('combined-test', True, False, websearch=True)).ainvoke(
            {'job': {'qid': 'Q1', 'qtype': 'numeric'}, 'calc_rounds': 0, 'search_rounds': 0,
             'calc_results': [], 'search_results': [], 'steps': []})
        self.assertEqual(state['calc_rounds'], 1)
        self.assertEqual(state['search_rounds'], 1)
        self.assertEqual(len(prompts_seen), 2)
        self.assertIn('PUBLIC_SEARCH_FEEDBACK', prompts_seen[1])
        self.assertIn('2 + 2 = 4', prompts_seen[1])

    async def test_unit_graph_executes_search_and_finalizes(self):
        """Verify that _unit_graph transitions solve -> search -> solve -> finalize."""
        variant = Variant("harness-v2", calculator=False, check=True, websearch=True)

        class MockCalls:
            def __init__(self):
                self.call_count = 0

            async def text(self, prompt, step):
                self.call_count += 1
                if self.call_count == 1:
                    # Initial solve: emit search block
                    return {
                        "status": "success",
                        "text": "I need to check the statutory tax rate.\n```search\nSwiss corporate tax\n```",
                        "error_category": "",
                    }
                # Second solve (after search results returned): emit draft solution
                return {
                    "status": "success",
                    "text": (
                        "Based on the search results from https://www.efd.admin.ch/tax-rates, "
                        "the rate is 15%.\nFinal answer: 15%"
                    ),
                    "error_category": "",
                }

            async def search(self, queries):
                return (
                    'Search query: "Swiss corporate tax"\n'
                    "- Title: Swiss Taxes\n"
                    "  URL: https://www.efd.admin.ch/tax-rates\n"
                    "  Date: 2023-01-15 (Retrieved: 2026-11-03)\n"
                    "  Passage: The baseline rate is 15%."
                )

            async def final(self, prompt, step):
                # Final check/format call
                return {
                    "answer": {
                        "question_id": "Q1",
                        "final_answer": "15%",
                        "unit": "",
                        "worked_solution": "Cited: [https://www.efd.admin.ch/tax-rates]",
                        "answerable": True,
                        "limitation": "",
                    },
                    "error_category": "",
                }

        calls = MockCalls()
        graph = _unit_graph(calls, variant)
        state = await graph.ainvoke({
            "job": {"qid": "Q1", "qtype": "numeric"},
            "calc_rounds": 0,
            "calc_results": [],
            "search_rounds": 0,
            "search_results": [],
            "steps": [],
        })

        self.assertEqual(state["search_rounds"], 1)
        self.assertEqual(len(state["search_results"]), 1)
        self.assertIn("Q1", state["answer"]["question_id"])
        self.assertEqual(state["answer"]["final_answer"], "15%")


if __name__ == "__main__":
    unittest.main()
