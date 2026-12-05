import streamlit as st
from dashboard.app import load, REPO
from dashboard.matrices import render

render(load(str(REPO)))

st.page_link('app_pages/results.py',label='External model reference, dated matches and full result provenance',icon=':material/table_chart:')
