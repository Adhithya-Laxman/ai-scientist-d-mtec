"""An empty or cut-off reply gets one more attempt with a request for a shorter answer."""

import asyncio
import unittest

from ai_scientist_harness import prompts
from ai_scientist_harness.stage import _Calls


def record(status, text, error=""):
    return {"status": status, "answer_markdown": text, "error_category": error}


def calls(replies):
    item = _Calls.__new__(_Calls)
    item.model, item.adaptations, item.seen = "m", [], []

    async def request(role, prompt):
        item.seen.append((role, prompt))
        return replies.pop(0)
    item._request = request
    return item


class IncompleteRetryTests(unittest.TestCase):
    def test_complete_reply_is_not_retried(self):
        item = calls([record("success", "done")])
        self.assertEqual(asyncio.run(item._complete("solve", "P"))["answer_markdown"], "done")
        self.assertEqual(len(item.seen), 1)

    def test_empty_reply_is_retried_once_with_a_shorter_answer_request(self):
        item = calls([record("incomplete", "", "incomplete_answer"), record("success", "short answer")])
        result = asyncio.run(item._complete("solve", "P"))
        self.assertEqual(result["answer_markdown"], "short answer")
        self.assertEqual([role for role, _ in item.seen], ["solve", "solve-retry"])
        self.assertEqual(item.seen[1][1], "P" + prompts.RETRY_INCOMPLETE)
        self.assertEqual(item.adaptations, ["incomplete_answer_retried"])

    def test_longer_partial_text_is_kept_when_the_retry_is_worse(self):
        item = calls([record("incomplete", "a long partial draft", "incomplete_answer"), record("incomplete", "", "incomplete_answer")])
        self.assertEqual(asyncio.run(item._complete("solve", "P"))["answer_markdown"], "a long partial draft")
        self.assertEqual(item.adaptations, [])

    def test_other_errors_are_not_retried_here(self):
        item = calls([record("error", "", "transport_error")])
        self.assertEqual(asyncio.run(item._complete("solve", "P"))["error_category"], "transport_error")
        self.assertEqual(len(item.seen), 1)


if __name__ == "__main__":
    unittest.main()
