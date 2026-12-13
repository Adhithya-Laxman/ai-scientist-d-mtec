import unittest
from ai_scientist import PipelineError
from ai_scientist_harness.baseline_answer_repair import raw_answer, target_quotes, solve_prompt

class AnswerRepairTests(unittest.TestCase):
    def test_complete_free_text_is_gradeable_without_normalization(self):
        answer=raw_answer(dict(status='success',finish_reason='stop',answer_markdown='Synthetic answer: 42.'),'Q1')
        self.assertEqual(answer['worked_solution'],'Synthetic answer: 42.')
        self.assertIsNone(raw_answer(dict(status='error',finish_reason='',answer_markdown='partial'),'Q1'))
        self.assertIsNone(raw_answer(dict(status='incomplete',finish_reason='length',answer_markdown='partial'),'Q1'))

    def test_reasoning_is_not_promoted_to_answer(self):
        self.assertIsNone(raw_answer(dict(status='success',finish_reason='stop',answer_markdown='<|inner_prefix|>reasoning only'),'Q1'))
        answer=raw_answer(dict(status='success',finish_reason='stop',answer_markdown='<|inner_prefix|>hidden<|inner_suffix|>42'),'Q1')
        self.assertEqual(answer['worked_solution'],'42')

    def test_quote_must_be_literal_question_source_and_cover_exact_targets(self):
        value={'questions':[{'id':'Q1','pages':[1],'quote':'Invented question?'}]}
        self.assertEqual(target_quotes(value,{'Q1'},['Invented question? Context.']),value)
        for bad in [{'questions':[{'id':'Q1','pages':[1],'quote':'Invented answer 42'}]},
                    {'questions':[{'id':'Q2','pages':[1],'quote':'Invented question?'}]}]:
            with self.assertRaises(PipelineError):target_quotes(bad,{'Q1'},['Invented question? Context.'])

    def test_single_question_prompt_does_not_request_entire_paper_or_json(self):
        prompt=solve_prompt('Q1','Invented question?')
        self.assertIn('ONLY',prompt)
        self.assertNotIn('Solve the entire',prompt)
        self.assertIn('Invented question?',prompt)
        self.assertIn('Plain text',prompt)

class RepairExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_omitted_paper_is_rejected_before_preparation(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from ai_scientist.storage import write_json
        from ai_scientist_harness.baseline_answer_repair import repair
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);root=repo/'results/repair'
            write_json(root/'plan.json',dict(pins={},targets=[dict(paper=14,model='model-a',qid='Q1')]))
            execution=SimpleNamespace(credential_count=5,credential_rates=[15]*5,options=SimpleNamespace(max_attempts=3))
            with self.assertRaisesRegex(PipelineError,'Recovery scope changed'):
                await repair(repo,root,execution)

    async def test_saved_text_grades_while_new_solver_waits_and_no_saved_solver_replay(self):
        import asyncio, tempfile, subprocess
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from ai_scientist.storage import write_json, read_json, file_hash
        from ai_scientist.pipeline import _checkpoint
        from ai_scientist.documents import PreparedPaper
        from ai_scientist_harness import baseline_answer_repair as repair
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp);subprocess.run(['git','init','--quiet',tmp],check=True)
            (repo/'.gitignore').write_text('results/\n')
            root=repo/'results/repair';pilot=repo/'results/pilot';original=repo/'results/old/papers/p/preprocessed.json'
            prep=dict(texts={'questions':'Invented question?'},page_texts={'questions':['Invented question?']},
                      documents={'questions':{'source':'invented.pdf'}})
            _checkpoint(repo,original,prep)
            write_json(repo/'results/settings.json',dict(limits={},author='author',judge='judge',schema_attempts=1))
            write_json(pilot/'config.json',dict(signature={'paper_entry':{
                'prepared':str(original.relative_to(repo)),'config':'results/settings.json'}}))
            saved=repo/'results/saved/jobs/a.json';write_json(saved,dict(model_key='model-a',status='success',finish_reason='stop',answer_markdown='saved plain answer'))
            targets=[dict(paper=11,model='model-a',qid='Q1',mode='saved_text_grade_only',saved_record=str(saved.relative_to(repo)),saved_sha256=file_hash(saved)),
                     dict(paper=11,model='model-b',qid='Q2',mode='targeted_solve')]
            write_json(root/'plan.json',dict(pins={},targets=targets,parents=[dict(paper=11,pilot='results/pilot',parent_id='old')],toolkit='synthetic',protocol='synthetic'))
            paper=root/'paper11/papers/p'
            write_json(paper/'rubric/grading.json',{'questions':[{'id':'Q1'},{'id':'Q2'}]})
            _checkpoint(repo,paper/'question_map.json',dict(shared_pages=[],questions=[{'id':'Q1','pages':[1],'depends_on':[]},{'id':'Q2','pages':[1],'depends_on':[]}]))
            if getattr(self,'reuse_targets',False):
                old_map=repo/'results/cached/question_map.json';old_quotes=repo/'results/cached/literal-targets.json'
                write_json(old_map,read_json(paper/'question_map.json'))
                _checkpoint(repo,old_quotes,{'questions':[{'id':'Q1','pages':[1],'quote':'Invented question?'},{'id':'Q2','pages':[1],'quote':'Invented question?'}]})
                plan=read_json(root/'plan.json')
                plan['parents'][0].update(batch_map=str(old_map.relative_to(repo)),literal_targets=str(old_quotes.relative_to(repo)))
                plan['pins']={str(p.relative_to(repo)):file_hash(p) for p in [old_map,old_quotes]}
                write_json(root/'plan.json',plan)
            ready=asyncio.Event();graded=[];solver_models=[]
            async def grade(model,qid,answer):
                graded.append((model,qid,answer['worked_solution']))
                if model=='model-a':ready.set()
                return dict(paper=11,model=model,qid=qid,condition='none',status='validated',awarded=1,maximum=1)
            async def call(*args,**kwargs):
                self.assertFalse(getattr(self,'reuse_targets',False),'Cached target maps must not trigger author replay')
                value={'questions':[{'id':'Q2','pages':[1],'quote':'Invented question?'}]}
                return args[-1](value)
            async def native(papers,models,**kwargs):
                await asyncio.wait_for(ready.wait(),1);solver_models.extend(models)
                write_json(repo/'results'/kwargs['run_id']/'jobs/b.json',dict(status='success',finish_reason='stop',answer_markdown='new plain answer'))
            document=SimpleNamespace(as_paper=lambda markdown:PreparedPaper('invented','markdown',markdown,(),'invented'))
            execution=SimpleNamespace(credential_count=5,credential_rates=[15]*5,options=SimpleNamespace(max_attempts=3))
            with patch.object(repair,'_inherit_frozen'),patch.object(repair.Pipeline,'check_guide'),patch.object(repair.Pipeline,'documents',return_value={'questions':document}),patch.object(repair.Pipeline,'call',side_effect=call),patch.object(repair,'frozen_baseline_grader',return_value=grade),patch.object(repair,'run_prepared',side_effect=native):
                await asyncio.wait_for(repair.repair(repo,root,execution),3)
            self.assertEqual(solver_models,['model-b'])
            self.assertEqual(graded[0],('model-a','Q1','saved plain answer'))
            self.assertEqual(read_json(root/'status.json')['success'],2)
            self.assertTrue((root/'completion.json').exists())

    async def test_continuation_reuses_pinned_targets_without_author_calls(self):
        self.reuse_targets=True
        await self.test_saved_text_grades_while_new_solver_waits_and_no_saved_solver_replay()
