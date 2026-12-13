"""Standalone local dashboard with every retained paper visible; numeric exports only."""
from datetime import datetime
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import altair as alt
import pandas as pd
import streamlit as st
from dashboard.results_tables import snapshot, COURSE, harness_name
from dashboard.matrices import configuration_name

REPO=Path(__file__).resolve().parents[1]


def frame(rows):
    df=pd.DataFrame(rows)
    if 'saved_at' in df:
        df['saved_at']=pd.to_datetime(df['saved_at'],unit='s',utc=True).dt.tz_convert('Europe/Zurich').astype(str).replace('NaT','Unknown')
    front=[k for k in ['paper','course','papers','model','stage','series','harness_name','frozen_rank','rank','harness',
        'calculator','web_search','lecture_retrieval','check_review','solve_instructions','format_instructions',
        'score_pct','baseline_pct','matched_score_pct','delta_pp','validated','failed','solver_failed','grade_failed','unanswered','missing','planned','planned_cells',
        'matched_cells','status'] if k in df]
    return df[front+[k for k in df if k not in front]]


def table(rows, name):
    df=frame(rows)
    if df.empty:
        st.info('No verified results available.')
        return
    st.dataframe(df,hide_index=True,width='stretch',alt=name.replace('-',' ')+'; scores, coverage and configuration metadata',column_config={
        k:st.column_config.NumberColumn(label,format='%.2f') for k,label in
        [('score_pct','Score % (available grades)'),('baseline_pct','Matched baseline %'),
         ('matched_score_pct','Matched harness %'),('delta_pp','Matched Δ (pp)')] if k in df})
    st.download_button('Download '+name+' CSV',df.to_csv(index=False),name+'.csv','text/csv',key=name)


def plot(rows, comparison, title, configurations=()):
    names={r['series']:configuration_name(r) for r in configurations}
    rows=[dict(r,configuration=names.get(r['series'],r['series']+' · '+harness_name(r['harness']) if 'harness' in r else r['series']))
          for r in rows if r['comparison']==comparison]
    st.markdown('#### '+title)
    if not rows:
        st.info('No compatible matched grades for this comparison.')
        return
    chart=alt.Chart(pd.DataFrame(rows)).mark_bar().encode(
        x=alt.X('series:N',title=None,sort=['Baseline','H1','H2','H3','Best observed']),
        y=alt.Y('score_pct:Q',title='Matched score (%)',scale=alt.Scale(domain=[0,100])),
        color=alt.Color('configuration:N',title='Configuration',
                        legend=alt.Legend(orient='bottom',direction='vertical',labelLimit=1200)),
        tooltip=[alt.Tooltip('series:N'),alt.Tooltip('configuration:N',title='Configuration'),alt.Tooltip('score_pct:Q',format='.2f'),
                 alt.Tooltip('models:Q')]).properties(height=220)
    st.altair_chart(chart,width='stretch',alt=title+' on identical model and question cells')
    for r in rows:
        if 'harness' in r:st.markdown('**'+r['series']+' — '+r['configuration']+'**')
    if min(r['models'] for r in rows)<3:
        st.caption('Limited matched coverage: fewer than three models. See individual-model tables before generalizing.')
    st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch',alt=title+' numeric scores and matched coverage')


def configuration_key(rows):
    if not rows:
        st.warning('Frozen harness definitions are unavailable for this course.')
    for r in rows:
        customized=[role for role in ['solve','direct','check','format'] if r.get(role+'_instructions')=='Customized']
        instructions='Customized '+', '.join(customized)+' instructions' if customized else 'Original instructions'
        flow='Direct answer' if r['harness']=='none' else 'Solve → '+('CHECK review' if r['check_review'] else 'Format answer')
        st.markdown('**'+r['series']+' — '+r['harness_name']+'**  \n'+flow+' · '+instructions)


@st.cache_data(ttl=300,show_spinner='Verifying numeric result checkpoints…')
def load(path):
    return snapshot(Path(path))


def main(repo=REPO):
    st.set_page_config(page_title='D-MTEC · Retained results',layout='wide')
    st.title('D-MTEC · All retained results')
    st.caption('Baseline → harness → coaching → held-out · Qwen models excluded · local, read-only')
    st.write('Papers 1, 4, 5, 6, 7, 11, 12, 13, 15, 16, 17, 18 and 19. Excluded: 2, 3, 8, 9, 10, 14 and 20.')

    data=load(str(repo))
    st.caption('Loaded '+datetime.now(ZoneInfo('Europe/Zurich')).strftime('%d %b %Y %H:%M %Z')+
               ' · '+str(len(data['models']))+' models with validated exam grades · six course groups')
    st.warning('Completed runs can have partial coverage. Missing and failed grades are not successful answers. '
               'Fresh held-out preparation failed for Course 2, Marketing and Macroeconomics. '
               'Practice uses six models, not the full exam roster. No results are adopted here.')
    st.caption('Exam score_pct uses validated grades only. delta_pp uses matched baseline/harness cells. '
               'Best observed selects one policy per paper on exam scores and is exploratory. '
               'Latest completed exact-policy runs include regressions; retry overlays replace all targeted outcomes. '
               'Frozen top-three plots compare the same model–question cells across the available frozen ranks. '
               'Blank is unknown; a missing rank is unavailable, not zero.')
    st.subheader('What H1, H2 and H3 mean')
    st.write('H1–H3 are the three frozen policy ranks for that course, not model names or exam-score rankings. '
             'The tool combinations and instruction versions can differ by course. CHECK means an ordinary '
             'review step inside that policy; the separate postsolve critique is a different experiment. '
             'Lecture retrieval (RAG) searches course materials. A calculator is not a Stata/data-file execution tool.')
    table(data['configurations'],'frozen-harness-configurations')
    table(data['exams'],'all-paper-model-results')
    table(data['practice'],'all-course-model-practice')
    table(data['plot_models'],'matched-plot-model-results')
    for paper in data['papers']:
        st.header(f'Paper {paper} · {COURSE[paper]}')
        st.subheader('What each harness does')
        configurations=[r for r in data['configurations'] if r['course']==COURSE[paper]]
        configuration_key(configurations)
        table(configurations,f'paper-{paper}-configurations')
        rows=[r for r in data['plots'] if r['paper']==paper]
        a,b=st.columns(2)
        with a:plot(rows,'Best observed','Baseline versus best observed harness',configurations)
        with b:plot(rows,'Frozen top three','Baseline versus frozen top three',configurations)
        present={r['series'] for r in rows if r['comparison']=='Frozen top three'}
        missing={'H1','H2','H3'}-present
        if missing:st.info('Unavailable on a common matched subset: '+', '.join(sorted(missing)))
        table([r for r in data['exams'] if r['paper']==paper],f'paper-{paper}')
    st.header('Course summaries')
    st.caption('Practice appears once per course. Course plots give each paper equal weight within each model, '
               'then each shared model equal weight. Different comparison panels may have different coverage. '
               'A course best-observed bar combines the separately selected paper policies.')
    for course in dict.fromkeys(COURSE.values()):
        st.subheader(course)
        configurations=[r for r in data['configurations'] if r['course']==course]
        configuration_key(configurations)
        table(configurations,course.lower().replace(' ','-')+'-configurations')
        a,b=st.columns(2)
        with a:plot([r for r in data['course_plots'] if r['course']==course],'Best observed','Baseline versus best observed',configurations)
        with b:plot([r for r in data['course_plots'] if r['course']==course],'Frozen top three','Baseline versus top three',configurations)
        table([r for r in data['exams'] if r['course']==course],course.lower().replace(' ','-')+'-exam-results')
        table([r for r in data['practice'] if r['course']==course],course.lower().replace(' ','-')+'-practice')
    st.header('Artificial Analysis reference')
    ref=data['reference'];st.caption(ref['status']+' · '+str(ref.get('retrieved_at','date unavailable'))+
        ' · external metadata, separate from local exam scores')
    public=[dict(model=m['model'],match=m['match_status'],**v) for m in ref['models']
            if m['model'] in data['models'] for v in (m['variants'] or [{}])]
    table(public,'external-model-reference')
    st.link_button('Artificial Analysis source','https://artificialanalysis.ai/')
    for error in data['errors']:st.warning('Numeric metadata unavailable: '+error)
    st.caption('CSV files contain only displayed numeric metadata and run identities; import them into Excel or pandas. '
               'No questions, answers, rubrics, prompts or credentials are exported. '
               'Awake-only historical timing corrections are unknown; raw runtime comparisons are omitted.')


if __name__=='__main__':
    st.set_page_config(layout='wide')
    st.navigation([
        st.Page('app_pages/results.py',title='Retained results',icon=':material/table_chart:',default=True,
                help='All retained results, frozen configurations, coverage and external model reference.'),
        st.Page('app_pages/model_matrices.py',title='Harness × model matrices',icon=':material/grid_on:',url_path='model-matrices',
                help='Every paper and course together: named frozen harnesses, each model’s score and matched baseline gain.'),
    ],position='top').run()
