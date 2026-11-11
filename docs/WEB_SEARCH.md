# Web search and page retrieval

The solver requests public information with fenced `search` blocks. The harness
queries DuckDuckGo, downloads the first two result pages per query, and returns
cleaned text with source URLs and retrieval dates in the next solver prompt.
This is HTTP retrieval, not an interactive browser. It adds no model requests.

## Evidence returned to the solver

- HTML extraction prefers `<main>` and `<article>`, with a body-text fallback.
  It retains headings and table text while excluding navigation, scripts,
  forms, hidden elements, footers and sidebars.
- Plain-text pages are supported directly. The final URL after redirects is
  recorded alongside the original search-result URL.
- Successful reads are labelled `Fetched webpage text`. Truncation is explicit.
  Unsupported, empty or failed reads retain the search snippet, labelled
  `Search snippet only` with an operational error category. The third search
  result remains a labelled snippet; it is not downloaded.
- Web content is untrusted evidence, not solver instructions. The existing
  question-side query guard still rejects queries quoting supplied material.
  References, rubrics and solutions must never be supplied as search queries.

## Bounds and network access

The existing limits remain three queries per search block batch, three search
results per query, and two search rounds in the standard solver graph. Each
download is limited to 1,000,000 bytes, 6,000 extracted characters, three redirects,
and a 20-second total deadline. Returned evidence is capped at 18,000 characters
per batch, including source metadata, with an explicit truncation marker.

Only public HTTP/HTTPS destinations on ports 80 and 443 are accepted. Every
redirect is validated. DNS results containing nonpublic or multicast addresses
are rejected. Connections are pinned to a validated address, preserving the
original Host header and TLS SNI/certificate hostname; this prevents a second DNS
lookup from redirecting the request into a private network. Page connections are
closed after each request. The internally created client ignores proxy settings
from the environment. An injected client/transport is a trusted integration seam.

PDFs, JavaScript rendering and compressed page responses are not implemented;
they produce explicit snippet fallbacks. The fetcher requests uncompressed HTML
to bound both response size and memory use. HTTP errors and DNS/network timeouts
also produce labelled fallbacks rather than fabricated source content.

## Cache and experiment identity

`web-pages-v1-<query-sha256>.json` is a separate query-cache namespace. Existing
snippet-only caches are preserved and are not treated as downloaded page text.
Successful page reads are reused. Failed page reads are retried if that query is
requested again, without repeating the cached DuckDuckGo lookup. Cached evidence
retains its recorded retrieval date; it is not a claim of current information.

Use a new benchmark run for this retrieval method. Keep historical snippet-search
results unchanged; improved source access does not establish a score improvement.

## Verification

Run `.venv/bin/python -m unittest discover -s tests -p 'test_harness_web*.py'`.
Tests use invented HTML, mocked DNS and mocked HTTP. No benchmark documents,
credentials, external search or inference requests are required.
