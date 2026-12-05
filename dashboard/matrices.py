"""Completed-exam comparisons using the dashboard's already matched numeric cells."""
from statistics import mean
from textwrap import fill

import pandas as pd
import streamlit as st

from dashboard.results_tables import COURSE, harness_name

SERIES=('H1','H2','H3')


def configuration_name(config):
    """Human-readable policy identity; never include generated instruction text."""
    direct=config.get('harness')=='none' and not config.get('check_review')
    roles=('direct',) if direct else ('solve','check' if config.get('check_review') else 'format')
    edited=[role for role in roles if config.get(role+'_instructions')=='Customized']
    return ' · '.join([config['series'],config['harness_name'],
        'Direct structured answer; no CHECK review' if direct else
        'CHECK review + structured answer' if config.get('check_review') else 'Format; no CHECK review',
        'Edited '+', '.join(edited)+' instructions' if edited else 'Original instructions',
        'policy '+config['policy'][:12] if config.get('policy') else 'policy identity unavailable'])


def matrix_rows(data, papers):
    """Equal paper weight per model; incomplete course comparisons stay unknown."""
    lookup={(r['paper'],r['model'],r['series']):r for r in data['matrix_models'] if r['paper'] in papers}
    rows=[]
    for model in data['models']:
        for series in SERIES:
            available=[lookup[p,model,series] for p in papers if (p,model,series) in lookup]
            paired=[r for r in available if r['delta_pp'] is not None]
            complete=len(paired)==len(papers) and bool(papers)
            scored=[r for r in available if r['available_score_pct'] is not None]
            rows.append(dict(model=model,series=series,
                baseline_pct=mean(r['baseline_pct'] for r in paired) if complete else None,
                score_pct=mean(r['score_pct'] for r in paired) if complete else None,
                delta_pp=mean(r['delta_pp'] for r in paired) if complete else None,
                available_score_pct=mean(r['available_score_pct'] for r in scored) if len(scored)==len(papers) else None,
                reason='Matched' if complete else '; '.join(sorted({r['reason'] for r in available if r['delta_pp'] is None})) or 'No completed exact-policy run',
                matched_cells=sum(r['matched_cells'] for r in paired),
                papers_matched=len(paired),papers_required=len(papers)))
    return rows


def section(data, title, papers, key):
    st.header(title)
    course=COURSE[papers[0]]
    configs={r['series']:r for r in data['configurations'] if r['course']==course}
    names={s:configuration_name(configs[s]) if s in configs else s+' · Configuration unavailable' for s in SERIES}
    st.caption('Papers '+', '.join(map(str,papers))+' · equal paper weight within each model')
    for s in SERIES:st.markdown('**'+names[s]+'**')
    rows=matrix_rows(data,papers)
    for r in rows:r['configuration']=names[r['series']]
    df=pd.DataFrame(rows)
    if df.empty:
        st.info('No models with validated exam grades available.')
        return
    valid=df[df.delta_pp.notna()].round(2).copy()
    missing=df[df.delta_pp.isna()].copy()
    for source in (valid,missing):
        source['axis']=source['configuration'].map(lambda s:fill(s,40))
    missing['delta_pp']=0  # Neutral placeholder series is explicitly labeled N/A, never exported as a score.
    st.markdown('#### Gain over matched baseline (percentage points)')
    st.echarts_chart({
        'animation':False,
        'grid':{'left':220,'right':35,'top':25,'bottom':190},
        'dataset':[{'source':valid},{'source':missing}],
        'xAxis':{'type':'category','data':[fill(names[s],40) for s in SERIES],
                 'axisLabel':{'interval':0}},
        'yAxis':{'type':'category','data':data['models'],'inverse':True,'axisLabel':{'interval':0}},
        'visualMap':{'min':-100,'max':100,'dimension':'delta_pp','seriesIndex':0,
                     'orient':'horizontal','left':'center','bottom':0,
                     'text':['Improved (+pp)','Regressed (−pp)'],
                     'inRange':{'color':['#b2182b','#f7f7f7','#2166ac']}},
        'tooltip':{'trigger':'item'},
        'series':[
            {'type':'heatmap','name':'Matched gain (pp)','datasetIndex':0,
             'encode':{'x':'axis','y':'model','value':'delta_pp',
                       'tooltip':['model','configuration','baseline_pct','score_pct','delta_pp','matched_cells','papers_matched','papers_required']},
             'label':{'show':True,'formatter':'{@delta_pp}'}},
            {'type':'heatmap','name':'No compatible matched grades','datasetIndex':1,
             'encode':{'x':'axis','y':'model','value':'delta_pp','tooltip':['model','configuration','reason','available_score_pct','papers_matched','papers_required']},
             'itemStyle':{'color':'#666666'},'label':{'show':True,'formatter':'N/A'}}]},
        height=240+30*len(data['models']),width='stretch',key=key+'-gain',
        alt=title+': signed gains and regressions for every model and named harness; N/A means no complete matched comparison')
    wide=[]
    for model in data['models']:
        row={'Model':model}
        for r in rows:
            if r['model']!=model:continue
            s=r['series']
            row.update({s+' baseline %':r['baseline_pct'],s+' score %':r['score_pct'],
                        s+' gain (pp)':r['delta_pp'],s+' available score %':r['available_score_pct'],
                        s+' coverage':r['reason'],s+' cells':r['matched_cells'],
                        s+' papers':str(r['papers_matched'])+'/'+str(r['papers_required'])})
        wide.append(row)
    st.dataframe(pd.DataFrame(wide).round(2),hide_index=True,height=35+35*len(wide),
                 alt=title+': baseline scores, harness scores, signed gains and matched coverage for every model')
    st.download_button('Download '+title+' matrix CSV',df.to_csv(index=False),key+'.csv','text/csv',key=key+'-csv')


def render(data):
    st.title('How each harness helped each model')
    st.caption('All retained papers and all course groups on one page · completed runs only · numeric metadata only')
    st.write('H1, H2 and H3 mean the frozen first, second and third policy ranks for each course—not exam-score rankings. '
             'The full configuration is printed above every matrix and on its axis. Policy IDs distinguish instruction versions.')
    st.info('Positive values are gains over baseline; negative values are regressions. '
            'Each harness is paired independently with baseline on identical model/question cells; rank cohorts can differ. '
            'N/A means no compatible comparison, never a zero score. Completed runs can still have incomplete grade coverage. '
            'Course scores require coverage on every retained paper in that course and give each paper equal weight. '
            'These are observed configuration differences, not proof of which individual component caused a gain.')
    st.caption('The latest verified completed run for each exact policy is used, including regressions. '
               'In-progress runs and separate data/OLS interventions are not folded into frozen H1–H3. '
               'Matched cells count only graded question units, not full-paper coverage. '
               'All models remain visible even where a comparison is unavailable.')
    for paper in data['papers']:
        section(data,f'Paper {paper} · {COURSE[paper]}',[paper],f'matrix-paper-{paper}')
        saved=[dict(r,harness_name=harness_name(r['harness'])) for r in data.get('exams',[])
               if r['paper']==paper and r['stage'] in {'Exam harness','Historical harness'} and r.get('validated')]
        if saved:
            st.markdown('#### All completed configurations and separate recovery results')
            st.caption('Each run stays separate. Different policy versions and data/OLS interventions are not substituted into H1–H3.')
            columns=['model','run','harness_name','policy','frozen_rank','score_pct','baseline_pct','delta_pp','validated','matched_cells','status']
            history=pd.DataFrame(saved)
            history=history[[c for c in columns if c in history]]
            st.dataframe(history,hide_index=True,width='stretch',alt=f'Paper {paper}: all verified completed harness versions, individual models and coverage')
    for course in dict.fromkeys(COURSE[p] for p in data['papers']):
        papers=[p for p in data['papers'] if COURSE[p]==course]
        section(data,course,papers,'matrix-course-'+course.lower().replace(' ','-'))
    for error in data['errors']:st.warning('Numeric metadata unavailable: '+error)
