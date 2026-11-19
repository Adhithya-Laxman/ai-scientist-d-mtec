"""Later parts of a problem are solved with the pages of its earlier parts."""

import unittest

from ai_scientist_harness.stage import _problem, _with_problem_pages

ORDER = ["Q1", "Q2", "Q1a", "Q1b", "Q1c", "Q2a", "Q2b", "MC3", "AP3"]
MAPPING = {"shared_pages": [], "questions": [
    {"id": "Q1", "pages": [1], "depends_on": []}, {"id": "Q2", "pages": [1], "depends_on": []},
    {"id": "Q1a", "pages": [2], "depends_on": []}, {"id": "Q1b", "pages": [2, 3], "depends_on": ["Q1a"]},
    {"id": "Q1c", "pages": [3], "depends_on": []}, {"id": "Q2a", "pages": [4], "depends_on": []},
    {"id": "Q2b", "pages": [4], "depends_on": ["Q2a"]}, {"id": "MC3", "pages": [1], "depends_on": []},
    {"id": "AP3", "pages": [5], "depends_on": []}]}


class ProblemPagesTests(unittest.TestCase):
    def test_problem_group_is_the_label_up_to_its_first_number(self):
        self.assertEqual([_problem(x) for x in ("Q1c", "OQ2e", "AP1a", "CT1b", "OQ1_a", "P2Q4b", "P1Q1", "1.1b", "Q1", "MC3")],
                         ["Q1", "OQ2", "AP1", "CT1", "OQ1", "P2", "P1", "1", "Q1", "MC3"])
        self.assertEqual([_problem(x) for x in ("A.a", "ST", "")], [None] * 3)

    def test_later_units_depend_on_earlier_units_of_the_same_problem_only(self):
        units = {u["id"]: u["depends_on"] for u in _with_problem_pages(MAPPING, ORDER)["questions"]}
        self.assertEqual(units["Q1"], [])
        self.assertEqual(units["Q2"], [])
        self.assertEqual(units["Q1a"], ["Q1"])
        self.assertEqual(units["Q1b"], ["Q1a", "Q1"])
        self.assertEqual(units["Q1c"], ["Q1", "Q1a", "Q1b"])
        self.assertEqual(units["Q2b"], ["Q2a", "Q2"])
        self.assertEqual(units["MC3"], [])
        self.assertEqual(units["AP3"], [])

    def test_exam_style_labels_share_their_problem_pages(self):
        mapping = {"shared_pages": [], "questions": [{"id": q, "pages": [n], "depends_on": []}
                                                     for n, q in enumerate(["P1Q1", "P1Q2", "P2Q1", "P2Q4a", "P2Q4b"], 1)]}
        units = {u["id"]: u["depends_on"] for u in _with_problem_pages(mapping, ["P1Q1", "P1Q2", "P2Q1", "P2Q4a", "P2Q4b"])["questions"]}
        self.assertEqual(units["P1Q2"], ["P1Q1"])
        self.assertEqual(units["P2Q1"], [])
        self.assertEqual(units["P2Q4b"], ["P2Q1", "P2Q4a"])

    def test_original_mapping_is_not_changed_and_a_missing_map_stays_missing(self):
        before = [dict(u, depends_on=list(u["depends_on"])) for u in MAPPING["questions"]]
        _with_problem_pages(MAPPING, ORDER)
        self.assertEqual(MAPPING["questions"], before)
        self.assertIsNone(_with_problem_pages(None, ORDER))


if __name__ == "__main__":
    unittest.main()
