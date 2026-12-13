import unittest
from dashboard.pilot_results import paired, course_balanced

class ResultsTests(unittest.TestCase):
    def test_parallel_pass_completion_order_does_not_override_later_unit_outcomes(self):
        import tempfile
        from pathlib import Path
        from ai_scientist.storage import write_json,file_hash,fingerprint
        from ai_scientist_harness.pilot_recovery import recovered_rows
        for later_score in [0, 9]:
            with self.subTest(later_score=later_score), tempfile.TemporaryDirectory() as temp:
                repo=Path(temp);parent=repo/'results/optimizer-pilots/original'
                original=[self.row('a','q1','optimized',5)]
                write_json(parent/'grades-private.json',original);write_json(parent/'completion.json',{})
                for name,score,unit_second,pass_second in [('original',8,1,4),('repair',later_score,2,3)]:
                    root=repo/'results/optimizer-pilot-retries'/name
                    row=dict(original[0],awarded=score)
                    write_json(root/'config.json',dict(parent=parent.name,parent_completion_sha256=file_hash(parent/'completion.json'),
                        parent_grades_sha256=file_hash(parent/'grades-private.json'),retry=[['a','q1']],saved_prose=[]))
                    write_json(root/'grades-private.json',[row]);write_json(root/'summary.json',{})
                    write_json(root/'status.json',dict(status='complete',updated_at=f'2026-01-01T00:00:0{pass_second}+00:00'))
                    result='units/'+fingerprint(['a','q1'])[:24]+'/result.json'
                    write_json(root/result,dict(identity=dict(model='a',qid='q1'),row=row,at=f'2026-01-01T00:00:0{unit_second}+00:00'))
                    write_json(root/'completion.json',dict(config_sha256=file_hash(root/'config.json'),artifacts={
                        n:file_hash(root/n) for n in ['grades-private.json','status.json','summary.json',result]}))
                merged,_,_=recovered_rows(repo,parent,original)
                self.assertEqual(merged[0]['awarded'],later_score)

    def test_recoveries_merge_only_targets_and_preserve_regressions_and_failures(self):
        import tempfile
        from pathlib import Path
        from ai_scientist.storage import write_json,file_hash
        from ai_scientist_harness.pilot_recovery import recovered_rows
        with tempfile.TemporaryDirectory() as temp:
            repo=Path(temp);parent=repo/'results/optimizer-pilots/original';parent.mkdir(parents=True)
            original=[self.row('a','q1','optimized',8),self.row('a','q2','optimized',4)]
            write_json(parent/'grades-private.json',original);write_json(parent/'completion.json',{})
            for i,(key,row) in enumerate([('q1',dict(original[0],awarded=0)),
                    ('q2',dict(original[1],status='failed',awarded=None))]):
                root=repo/f'results/optimizer-pilot-retries/retry-{i}';root.mkdir(parents=True)
                write_json(root/'config.json',dict(parent=parent.name,parent_completion_sha256=file_hash(parent/'completion.json'),
                    parent_grades_sha256=file_hash(parent/'grades-private.json'),retry=[['a',key]],saved_prose=[]))
                write_json(root/'grades-private.json',[row if x['qid']==key else x for x in original])
                write_json(root/'status.json',dict(status='complete',updated_at=f'2026-01-01T00:00:0{i}+00:00'))
                write_json(root/'summary.json',{})
                write_json(root/'completion.json',dict(config_sha256=file_hash(root/'config.json'),
                    artifacts={n:file_hash(root/n) for n in ['grades-private.json','status.json','summary.json']}))
            merged,runs,_=recovered_rows(repo,parent,original)
            self.assertEqual(len(merged),2);self.assertEqual(len(runs),2)
            self.assertEqual(merged[0]['awarded'],0);self.assertEqual(merged[1]['status'],'failed')
            write_json(root/'grades-private.json',original)
            with self.assertRaisesRegex(ValueError,'integrity'):recovered_rows(repo,parent,original)

    def row(self,model,qid,condition,a,m=10,**extra):
        return dict(paper=1,model=model,qid=qid,condition=condition,status='validated',awarded=a,maximum=m,**extra)
    def test_matched_only_equal_model_weight_and_real_zero(self):
        old=[self.row('a','q1','none',0),self.row('a','q2','none',10),self.row('b','q1','none',0),self.row('b','extra','none',10)]
        new=[self.row('a','q1','optimized',10),self.row('a','q2','optimized',10),self.row('b','q1','optimized',0),self.row('b','extra','optimized',10,policy_zero=True)]
        s=paired(old,new,1,'none');self.assertEqual(s['cells'],3);self.assertEqual(s['delta'],25);self.assertEqual(s['score'],50)
        self.assertEqual(paired(old,new,1,'none',[(1,'q1')])['cells'],1)
    def test_duplicate_bad_numeric_and_changed_scale_rejected(self):
        a=self.row('a','q1','none',1);b=self.row('a','q1','optimized',1)
        for old,new in [([a,a],[b]),([dict(a,awarded=float('nan'))],[b]),([a],[dict(b,maximum=11)])]:
            with self.assertRaises(ValueError):paired(old,new,1,'none')
    def test_equal_course_weight_and_complete_course_coverage(self):
        def p(c,score,model='a'):return dict(course=c,pairs={'models':[dict(model=model,baseline=0,score=score)]})
        r=course_balanced([p(1,100),p(1,100),p(2,0),p(1,100,'missing')]);self.assertEqual(len(r),1);self.assertEqual(r[0]['score'],50)
    def test_pinned_precomputed_external_matches_without_raw_pages(self):
        from dashboard.pilot_results import reference_models
        saved={'models':{'invented':{'match_status':'family_reference_variant_unspecified','variants':[
            {'name':'Invented high','slug':'invented-high','intelligence_index':12,'extra':'omit'}]}}}
        row=reference_models(saved,['invented'])[0]
        self.assertEqual(row['variants'][0]['intelligence_index'],12)
        self.assertNotIn('extra',row['variants'][0])
