"""LangGraph solving harness for the D-MTEC pipeline.

Lives outside the ai_scientist package so adding it does not change the code
hashes that existing pipeline runs check on --resume.
"""

from .graph import Attempt, Policy, StageTrace, Variant, solve
