"""Synthetic grades only; no benchmark files or API requests."""
import math
import unittest

from ai_scientist_harness.benchmark_dashboard import CONDITIONS, build, compare, external_comparison, merge_accepted_grades, replace_baselines, tim_comparison


def row(model, question, condition, points, maximum=10):
    return dict(model=model, paper=1, qid=question, condition=condition,
                awarded=points, maximum=maximum, status='validated')


class DashboardTests(unittest.TestCase):
    def test_comparison_excludes_missing_and_explicit_policy_zero_without_dropping_genuine_zero(self):
        rows = [row('a', q, c, 0 if c == 'none' else 5) for q in ('genuine', 'missing', 'placeholder') for c in CONDITIONS]
        rows[6]['status'] = 'solver_unanswered'
        rows[11]['policy_zero'] = True
        result, shared, _ = compare(rows, ['a'])
        self.assertEqual(result['planned_units'], 3)
        self.assertEqual(result['unmatched_units'], 2)
        self.assertEqual(result['units'], 1)
        self.assertEqual(shared, [('a', 1, 'genuine')])
        self.assertEqual(result['models'][0]['scores']['none'], 0)
        self.assertEqual(result['models'][0]['deltas']['calc'], 50)

    def test_course_comparison_exposes_every_configuration_and_same_model_cohort(self):
        rows=[]
        for paper, gains in [(1, (1, 3, -1, -2)), (2, (-1, 1, 2, 3))]:
            for m in ['a', 'b']:
                rows += [{**row(m, 'x', c, 5 if c == 'none' else 5+gains[CONDITIONS.index(c)-1]), 'paper': paper} for c in CONDITIONS]
        rows[-1]['status'] = 'solver_unanswered'
        coverage={'retained_models':['a','b'], 'analysis_coverage':{'validated_cells':19,'planned_cells':20},
                  'original_coverage':{}, 'excluded_models':[], 'remaining_missing_reasons':{}}
        metadata={str(p):dict(course='Course '+str(p), title='Invented', label='Invented '+str(p)) for p in (1,2)}
        data=build({'items':rows,'papers':{str(p):dict(stage='terminal') for p in (1,2)}}, coverage, {'models':{}}, metadata)
        courses=data['views']['all']['none']['courses']
        self.assertEqual(courses[0]['comparison']['effects'][1]['delta_mean'],30)
        self.assertEqual(courses[0]['comparison']['effects'][3]['delta_mean'],-20)
        self.assertEqual(courses[1]['comparison']['eligible_models'],1)
        self.assertEqual(courses[1]['comparison']['unmatched_units'],1)
        self.assertEqual(len(courses[1]['comparison']['effects']),4)

    def test_aligned_missing_replaces_old_score_without_touching_harness(self):
        original = {'items': [row('a', 'x', c, 7) for c in CONDITIONS]}
        missing = {**row('a', 'x', 'none', 0), 'status': 'solver_unanswered'}
        result = replace_baselines(original, {'items': [missing]})
        self.assertEqual(result['items'][0]['status'], 'solver_unanswered')
        self.assertEqual(result['items'][1:], original['items'][1:])
        with self.assertRaisesRegex(ValueError, 'Missing corrected'):
            replace_baselines({'items': [row('a', 'y', 'none', 9)]}, {'items': [missing]})

    def test_tim_separate_cohort_excludes_reference_author_keeps_zero_and_missing(self):
        items = [{**row(m, q, c, 0 if c == 'none' else 5), 'paper': 203}
                 for m in ('a', 'author') for q in ('x', 'y') for c in CONDITIONS]
        for r in items:
            if r['condition'] in ('rag', 'calc+web+rag'):
                r['status'] = 'unavailable'
            if r['model'] == 'a' and r['qid'] == 'y' and r['condition'] == 'web':
                r['status'] = 'solver_unanswered'
        result = tim_comparison({'stage': 'terminal', 'items': items}, ['a', 'author'], 'author')
        self.assertEqual(len(result['models']), 1)
        self.assertEqual(result['models'][0]['matched_questions'], 1)
        self.assertEqual(result['models'][0]['scores']['none'], 0)
        self.assertEqual(result['models'][0]['deltas']['web'], 50)
        self.assertEqual([e['condition'] for e in result['effects']], ['calc', 'web'])
        self.assertEqual([e['delta_mean'] for e in result['effects']], [50, 50])
        self.assertEqual([e['n'] for e in result['effects']], [1, 1])
        self.assertEqual(result['tool_validated'], 7)
        with self.assertRaisesRegex(ValueError, 'identity'):
            tim_comparison({'stage': 'terminal', 'items': items+items[:1]}, ['a', 'author'], 'author')

    def test_fixes_all_five_identities_keeps_zero_and_weights_models_equally(self):
        rows = [row('a', 'x', c, 0 if c == 'none' else 10) for c in CONDITIONS]
        rows += [row('b', q, c, 10 if c == 'none' else 0) for q in ['x', 'y'] for c in CONDITIONS]
        rows += [row('a', 'unmatched', 'calc', 0)]
        result, _, _ = compare(rows, ['a', 'b'])
        self.assertEqual(result['units'], 3)
        self.assertEqual([e['delta_mean'] for e in result['effects']], [0]*4)
        self.assertEqual([m['n'] for m in result['models']], [1, 2])
        self.assertEqual(result['effects'][0]['wins'], 1)

    def test_rejects_duplicate_or_differing_maxima(self):
        rows = [row('a', 'x', c, 5) for c in CONDITIONS]
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            compare(rows + rows[:1], ['a'])
        rows[-1]['maximum'] = 20
        with self.assertRaisesRegex(ValueError, 'scales'):
            compare(rows, ['a'])

    def test_web_reference_has_broader_explicit_four_condition_cohort(self):
        rows = [row('a', 'x', c, 5) for c in CONDITIONS[1:]]
        self.assertEqual(compare(rows, ['a'])[0]['units'], 0)
        self.assertEqual(compare(rows, ['a'], 'web')[0]['units'], 1)

    def test_external_uses_same_questions_across_models_without_guessing_null_index(self):
        rows = [row(m, q, c, 5) for m, qs in [('a', ['x','y']), ('b', ['x'])]
                for q in qs for c in CONDITIONS]
        result, shared, lookup = compare(rows, ['a','b'])
        aa = {m: {'variants':[{'intelligence_index':20}]} for m in ['a','b']}
        aa['unmapped'] = {'variants':[{'intelligence_index':None}]}
        ext = external_comparison(shared, lookup, 'none', aa)
        self.assertEqual(ext['questions_per_model'], 1)
        self.assertEqual(len(ext['points']), 2)

    def test_course_balancing_does_not_treat_extra_sheets_as_extra_courses(self):
        rows=[]
        for paper, questions, gain in [(1, ['a','b'], 10), (2, ['a','b'], 10), (3, ['a'], -10)]:
            for q in questions:
                for c in CONDITIONS:
                    r=row('a', q, c, 5 if c=='none' else 5+gain/10)
                    rows.append({**r, 'paper':paper})
        view, _, _ = compare(rows,['a'],courses={1:'Course A',2:'Course A',3:'Course B'})
        self.assertAlmostEqual(view['effects'][0]['delta_mean'], 0)
        self.assertEqual(view['models'][0]['courses'], ['Course A','Course B'])

    def test_merge_uses_existing_baselines_and_keeps_current_grade_over_duplicate(self):
        status={'items':[row('a','x','none',7), {**row('a','y','none',0),'status':'baseline_preserved'},
                         {**row('a','z','calc',0),'status':'historical_preserved'}]}
        records=[{'paper':1,'model':'a','condition':'baseline','guide':'same',
                  'questions':{'x':{'awarded':1,'maximum':10},'y':{'awarded':0,'maximum':10,'policy_zero':False}}},
                 {'paper':1,'model':'a','condition':'calc','guide':'same',
                  'questions':{'z':{'awarded':0,'maximum':10,'policy_zero':True}}}]
        merged,rejected=merge_accepted_grades(status,records,{1:'same'})
        self.assertEqual(merged['items'][0]['awarded'],7)
        self.assertEqual(merged['items'][1]['status'],'validated')
        self.assertEqual(merged['items'][1]['awarded'],0)
        self.assertEqual(merged['items'][2]['status'],'solver_unanswered')
        self.assertEqual(len(rejected),1)
        with self.assertRaisesRegex(ValueError,'different rubric'):
            merge_accepted_grades(status,records,{1:'different'})

    def test_build_rejects_nonfinite_scores_and_requires_verified_course_names(self):
        rows=[row('a', 'x', c, 0) for c in CONDITIONS]
        rows[0].update(status='solver_unanswered', awarded=999)
        coverage={'retained_models':['a'], 'analysis_coverage':{'validated_cells':4,'planned_cells':5},
                  'original_coverage':{}, 'excluded_models':[], 'remaining_missing_reasons':{}}
        status={'items':rows,'papers':{'1':{'stage':'terminal'}}}
        metadata={'1':{'course':'Course A','title':'Practice exam','label':'Course A · Practice exam'}}
        data=build(status,coverage,{'models':{}},metadata)
        self.assertEqual(data['views']['all']['none']['units'], 0)
        self.assertIsNone(data['views']['all']['matrix'][0]['cells']['none']['score'])
        self.assertEqual(data['views']['course:Course A']['web']['units'],1)
        with self.assertRaisesRegex(ValueError,'metadata'):
            build(status,coverage,{'models':{}},{})
        rows[1]['awarded']=math.nan
        with self.assertRaisesRegex(ValueError,'Invalid validated'):
            build(status,coverage,{'models':{}},metadata)


if __name__ == '__main__':
    unittest.main()
