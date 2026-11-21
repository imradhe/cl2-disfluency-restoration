#!/usr/bin/env python3
"""Run full-corpus, fold-safe psycholinguistic feature comparisons."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from disfluency.psycholinguistic import main

if __name__=='__main__':
    main()
