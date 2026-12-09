"""Frozen single unresolved pair; seed73 alternatives only."""
from pilot90_cases import CASES as ORIGINAL
CASES=tuple((name+"-73",text,expected,stress,73) for name,text,expected,stress,_ in ORIGINAL if name.startswith("03-"))
