"""A finite source-cleaning pass; preserve originals and fail closed on lost questions."""
import argparse
import asyncio
from datetime import datetime,timezone
import fcntl
import io
import os
from pathlib import Path
import traceback

from ai_scientist import PipelineError
from ai_scientist.autograding import ReferenceMismatch
from ai_scientist.pipeline import Pipeline,_packet,_strict_json
from ai_scientist.preparation import prepare_document
from ai_scientist.storage import read_json,write_json,file_hash,require_private
from .preparation_recovery import recover
from .run import _code,TRACING

PLAN='''[TASK:question-source-redaction-plan]
The supplied original question PDF contains printed answers/worked solutions.
Identify rectangles covering ONLY supplied correct answers, worked solutions and
solution-only annotations. Preserve EVERY question, subquestion, instruction,
input datum, unmarked multiple-choice option and question figure. Never mask a
question because its solution is adjacent. If they overlap inseparably, set safe=false.
Use top-left image coordinates normalized 0..1000, x increasing right, y down.
Inspect all pages visually; no page may be omitted. Do not quote document text.
Return ONLY JSON {"safe":true,"pages":[{"page":1,"boxes":[[x0,y0,x1,y1]]}]}.
Every box must remove only answer/solution material, preserving all question content.
'''
VERIFY='''[TASK:question-source-cleaning-verification]
Compare ORIGINAL_QUESTIONS with CLEANED_QUESTIONS page by page. The original is
answer-bearing. Reject if any original question/subquestion, instruction, required
input datum, MCQ option or original question figure is missing, changed or illegible.
Reject if supplied correct answers, marked correct choices, worked solutions or
solution annotations remain in the cleaned copy. Do not require solution-only
figures to be retained. Blank answer spaces and unmarked options are acceptable.
Do not infer missing content or trust the redaction planner. No document quotations.
Return ONLY JSON {"questions_preserved":true,"figures_preserved":true,
"answers_removed":true,"missing_question_count":0,"remaining_answer_count":0,
"uncertain":false}. Set uncertain=true if any part cannot be established visually.
'''


def validate_plan(value,pages):
    if (not isinstance(value,dict) or set(value)!={'safe','pages'} or type(value['safe']) is not bool
            or not isinstance(value['pages'],list) or len(value['pages'])!=pages):
        raise PipelineError('Invalid source redaction plan.')
    for i,row in enumerate(value['pages'],1):
        if (set(row)!={'page','boxes'} or type(row['page']) is not int or row['page']!=i
                or not isinstance(row['boxes'],list) or not 0<=len(row['boxes'])<=64):
            raise PipelineError('Every affected page needs bounded explicit answer regions.')
        area=0
        for box in row['boxes']:
            if (not isinstance(box,list) or len(box)!=4 or any(type(n) not in [int,float] for n in box)
                    or not 0<=box[0]<box[2]<=1000 or not 0<=box[1]<box[3]<=1000):
                raise PipelineError('Invalid source redaction coordinates.')
            area+=(box[2]-box[0])*(box[3]-box[1])
        if area>650000:raise PipelineError('Redaction would obscure too much of a question page.')
    if not any(p['boxes'] for p in value['pages']):raise PipelineError('A cleaning pass must remove at least one remaining answer region.')
    if not value['safe']:raise ReferenceMismatch('Question and solution regions cannot be safely separated.')
    return value


def validate_verification(value):
    expected=dict(questions_preserved=True,figures_preserved=True,answers_removed=True,
        missing_question_count=0,remaining_answer_count=0,uncertain=False)
    if (not isinstance(value,dict) or set(value)!=set(expected)
            or any(type(value[k]) is not type(v) or value[k]!=v for k,v in expected.items())):
        raise ReferenceMismatch('Cleaned source failed independent preservation/answer-removal verification.')
    return value


def render_redacted_pdf(document,plan,destination):
    from PIL import Image,ImageDraw
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    target=canvas.Canvas(str(destination))
    for page,row in zip(document.metadata['pages'],plan['pages']):
        with Image.open(document.directory/page['image']) as original:
            image=original.convert('RGB');draw=ImageDraw.Draw(image);w,h=image.size
            for x0,y0,x1,y1 in row['boxes']:
                draw.rectangle((int(x0*w/1000),int(y0*h/1000),int(x1*w/1000+.999),int(y1*h/1000+.999)),fill='white')
            width,height=w*72/200,h*72/200
            target.setPageSize((width,height));target.drawImage(ImageReader(image),0,0,width=width,height=height)
            target.showPage()
    target.save()


def additional_cleaning_lineage(repo, root, previous, exhausted, config):
    """One explicit human-authorized pass after the original three were spent."""
    prior = repo/'results/pipelines'/exhausted
    saved = read_json(prior/'cleaning-config.json')
    process = read_json(prior/'process.json')
    proc = Path('/proc')/str(process['pid'])/'stat'
    if proc.exists() and int(proc.read_text().rsplit(')',1)[1].split()[19]) == process['process_start_ticks']:
        raise PipelineError('The exhausted cleaning worker must have exited.')
    if (saved.get('cleaning_pass') != 3 or saved['parent'] != config['parent']
            or saved['source_sha256'] != config['source_sha256']
            or read_json(prior/'cleaning-status.json')['status'] != 'failed'
            or config.get('previous',{}).get('run') != previous
            or config.get('cleaning_pass') != 2):
        raise PipelineError('Additional cleaning requires the safe first draft and exact exhausted third pass.')
    for path in (repo/'results/pipelines').glob('*/cleaning-config.json'):
        if path.parent != root and read_json(path).get('additional_authorization',{}).get('exhausted') == exhausted:
            raise PipelineError('The single additional cleaning allowance is already reserved.')
    return dict(exhausted=exhausted, pins={str(p.relative_to(repo)):file_hash(p) for p in
        [prior/'cleaning-config.json',prior/'cleaning-status.json',prior/'process.json']})


async def clean_source(repo,run_id,parent_id,execution,*,previous=None,rejected=None,unstarted=None,additional_from=None):
    repo=Path(repo);parent=repo/'results/pipelines'/parent_id;root=repo/'results/pipelines'/run_id
    old=read_json(parent/'config.json');sources=next(iter(old['explicit'].values()));source=repo/sources['questions']
    config=dict(parent=parent_id,parent_config_sha256=file_hash(parent/'config.json'),source_sha256=file_hash(source),code=_code(),cleaning_pass=1)
    previous_pdf=None
    if previous:
        prior=repo/'results/pipelines'/previous
        process=read_json(prior/'process.json');proc=Path('/proc')/str(process['pid'])/'stat'
        if proc.exists() and int(proc.read_text().rsplit(')',1)[1].split()[19])==process['process_start_ticks']:
            raise PipelineError('The prior cleaning worker must have exited.')
        before=read_json(prior/'cleaning-config.json')
        if before['parent']!=parent_id or before['source_sha256']!=file_hash(source) or before.get('cleaning_pass',1)>=3:
            raise PipelineError('Only three bounded cleaning passes on the same original source are permitted.')
        checks=[read_json(p) for p in (prior/'calls').glob('*.json') if read_json(p)['role']=='question-source-cleaning-verification']
        if len(checks)!=1:raise PipelineError('Require the exact prior preservation check.')
        check=checks[0];job=repo/'results'/check['run_id']/'jobs'/(check['job_id']+'.json')
        decision=_strict_json(read_json(job)['answer_markdown'])
        if (decision.get('questions_preserved') is not True or decision.get('figures_preserved') is not True
                or decision.get('missing_question_count')!=0 or decision.get('uncertain') is not False
                or type(decision.get('remaining_answer_count')) is not int or decision['remaining_answer_count']<=0):
            raise PipelineError('A follow-up may only remove remaining answers from a question-preserving draft.')
        previous_pdf=source.parent/'recovered-question-only'/(previous+'.pdf')
        config.update(cleaning_pass=before.get('cleaning_pass',1)+1,previous=dict(run=previous,config_sha256=file_hash(prior/'cleaning-config.json'),
            verification_job_sha256=file_hash(job),draft_sha256=file_hash(previous_pdf),remaining_answers=decision['remaining_answer_count']))
    if rejected or unstarted:
        if not previous or not rejected or not unstarted:
            raise PipelineError('Final repair requires safe, rejected and unstarted parent evidence.')
        bad=repo/'results/pipelines'/rejected;waiter=repo/'results/pipelines'/unstarted
        for ancestor in (bad,waiter):
            process=read_json(ancestor/'process.json');proc=Path('/proc')/str(process['pid'])/'stat'
            if proc.exists() and int(proc.read_text().rsplit(')',1)[1].split()[19])==process['process_start_ticks']:
                raise PipelineError('All rejected source workers must have exited.')
        bad_config=read_json(bad/'cleaning-config.json')
        if (before.get('cleaning_pass',1)!=1 or bad_config.get('cleaning_pass')!=2
                or bad_config['source_sha256']!=config['source_sha256'] or bad_config['parent']!=parent_id
                or bad_config.get('previous',{}).get('run')!=previous
                or read_json(bad/'cleaning-status.json')['status']!='failed'
                or read_json(waiter/'cleaning-status.json')['status']!='failed'
                or any((waiter/'calls').glob('*.json')) or (waiter/'cleaning-config.json').exists()):
            raise PipelineError('Only an unused third pass may branch from the verified safe first draft.')
        config['cleaning_pass']=3
        for sibling in (repo/'results/pipelines').glob('*/cleaning-config.json'):
            saved=read_json(sibling)
            if (sibling.parent!=root and saved.get('source_sha256')==config['source_sha256']
                    and saved.get('parent')==parent_id and saved.get('cleaning_pass',1)>=3):
                raise PipelineError('The third cleaning allowance is already reserved; a fourth pass is forbidden.')
        config['rejected_lineage']={str(p.relative_to(repo)):file_hash(p) for p in
            [bad/'cleaning-config.json',bad/'cleaning-status.json',bad/'process.json',bad/'redaction-plan.json',
             waiter/'process.json',waiter/'cleaning-status.json']}
    if additional_from:
        if not previous or rejected or unstarted:
            raise PipelineError('An additional pass must use only the verified safe first draft.')
        config['additional_authorization']=additional_cleaning_lineage(repo,root,previous,additional_from,config)
        config['cleaning_pass']=4
    if (root/'cleaning-config.json').exists() and read_json(root/'cleaning-config.json')!=config:
        raise PipelineError('The frozen source-cleaning pass changed.')
    write_json(root/'cleaning-config.json',config)
    def publish(stage,status='running',**fields):
        write_json(root/'cleaning-status.json',dict(stage=stage,status=status,updated_at=datetime.now(timezone.utc).isoformat(),**fields))
    with (root/'.cleaning.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            original=prepare_document(source,repo,role='questions')
            document=prepare_document(previous_pdf,repo,role='questions') if previous_pdf else original
            pages=len(document.metadata['pages'])
            pipeline=Pipeline(repo,root,old['models'],repo.parent/'command_line_scoring',execution,old['limits'],None,old['author'],old['judge'],old['schema_attempts'])
            publish('answer_region_planning',pages=pages)
            plan=await pipeline.call(source,_packet([('untouched_original_questions',original,''),('safe_previous_draft',document,'')]) if (rejected or additional_from) else _packet([('original_questions',document,'')]),old['author'],
                'question-source-redaction-plan',PLAN+('\nAn explicit additional bounded repair is authorized. Prior broad masks lost question text. Use the smallest answer-only regions on SAFE_PREVIOUS_DRAFT, and compare against UNTOUCHED_ORIGINAL_QUESTIONS. Never remove a whole line or option to hide a correctness mark. Set safe=false if separation cannot preserve questions.' if additional_from else '')+('\nThis is the FINAL unused third pass. An intervening draft was rejected for changing question content and is NOT supplied. Work only from SAFE_PREVIOUS_DRAFT, using UNTOUCHED_ORIGINAL_QUESTIONS to distinguish original question content from answers. Do not redact question text, instruction text, options, data or figures. Use precise small answer-only rectangles; if uncertain set safe=false.' if rejected else '')+(f"\nThe prior draft preserves all questions and figures but its independent check found {config['previous']['remaining_answers']} remaining answers. Inspect this partially cleaned draft for ALL remaining solution text and annotations, including partially erased remnants. Do not rely on the prior plan." if previous else ''),lambda v:validate_plan(v,pages))
            write_json(root/'redaction-plan.json',plan)
            destination=source.parent/'recovered-question-only'/(run_id+'.pdf');require_private(repo,[destination]);destination.parent.mkdir(parents=True,exist_ok=True)
            if not destination.exists():render_redacted_pdf(document,plan,destination)
            cleaned=prepare_document(destination,repo,role='questions')
            publish('independent_preservation_check',pages=pages,redacted_regions=sum(len(p['boxes']) for p in plan['pages']))
            decision=await pipeline.call(source,_packet([('original_questions',original,''),('cleaned_questions',cleaned,'')]),old['judge'],
                'question-source-cleaning-verification',VERIFY,validate_verification)
            write_json(root/'preservation-verification.json',decision)
            write_json(root/'derivation.json',dict(original_sha256=file_hash(source),cleaned_path=str(destination.relative_to(repo)),
                cleaned_sha256=file_hash(destination),plan_sha256=file_hash(root/'redaction-plan.json'),
                verification_sha256=file_hash(root/'preservation-verification.json')))
            publish('normal_preparation')
            await recover(repo,run_id,parent_id,execution,clean_questions=destination)
            publish('finished','complete',pages=pages)
        except BaseException as error:
            (root/'cleaning-error.log').write_text(traceback.format_exc());publish('stopped','failed',error_category=type(error).__name__);raise


def main():
    from ai_scientist.cli import _api_keys
    from ai_scientist.runner import RunOptions
    from ai_scientist.streaming_transport import SSEChatTransport
    from ai_scientist.scoring import _identifier
    from .optimizer_command import StudyExecution
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--parent',required=True);p.add_argument('--previous');p.add_argument('--wait-for-previous',action='store_true');p.add_argument('--rejected');p.add_argument('--unstarted');p.add_argument('--additional-from');a=p.parse_args()
    _identifier(a.run_id);_identifier(a.parent)
    for name in [a.previous,a.rejected,a.unstarted,a.additional_from]:
        if name:_identifier(name)
    if a.wait_for_previous and not a.previous:raise PipelineError('A waiting cleanup requires its previous pass.')
    repo=a.repo.resolve();root=repo/'results/pipelines'/a.run_id
    require_private(repo,[root]);root.mkdir(parents=True,exist_ok=True)
    if any(os.environ.get(k,'').lower() in {'1','true','yes'} for k in TRACING):raise PipelineError('Disable external tracing.')
    write_json(root/'process.json',dict(pid=os.getpid(),process_start_ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])))
    async def start():
        keys=_api_keys(repo,3)
        async with StudyExecution(repo,keys[0],api_keys=keys[1:],options=RunOptions(concurrency=29,requests_per_minute=15,max_attempts=1,
                request_timeout=600,remote_tokenizer=True,provider_budget_fallback=True),credential_rates=[15,15,15],
                rate_limit_dir=repo/'data/rag/rate_limits',transport=SSEChatTransport()) as execution:
            try:
                if a.wait_for_previous:
                    prior=repo/'results/pipelines'/a.previous
                    write_json(root/'cleaning-status.json',dict(status='waiting',stage='waiting_for_previous_pass',updated_at=datetime.now(timezone.utc).isoformat()))
                    while True:
                        state=read_json(prior/'cleaning-status.json')
                        process=read_json(prior/'process.json');proc=Path('/proc')/str(process['pid'])/'stat'
                        alive=proc.exists() and int(proc.read_text().rsplit(')',1)[1].split()[19])==process['process_start_ticks']
                        if state['status'] in {'complete','failed'} and not alive:break
                        await asyncio.sleep(30)
                    if state['status']=='complete':
                        write_json(root/'cleaning-status.json',dict(status='skipped',stage='previous_pass_succeeded',updated_at=datetime.now(timezone.utc).isoformat()))
                        return
                await clean_source(repo,a.run_id,a.parent,execution,previous=a.previous,rejected=a.rejected,unstarted=a.unstarted,additional_from=a.additional_from)
            except BaseException as error:
                write_json(root/'cleaning-status.json',dict(status='failed',stage='stopped',error_category=type(error).__name__,updated_at=datetime.now(timezone.utc).isoformat()))
                (root/'cleaning-error.log').write_text(traceback.format_exc());raise
    asyncio.run(start())


if __name__=='__main__':main()
