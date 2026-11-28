#!/usr/bin/env python3
"""Download every database of the paper into data/raw/<db>/ (standard library only; see afpipe/download.py).

    python download.py                  # all databases (about 56 GB), 6 concurrent downloads
    python download.py --db mitdb afdb  # a subset
    python download.py --list           # sources and sizes only
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from afpipe.download import main

if __name__ == "__main__":
    main()
