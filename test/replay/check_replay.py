#!/usr/bin/env python3
"""Reject unsuccessful or nonconservative replays before reporting timings."""
import argparse
import json
import re
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('logs',nargs='+',type=Path)
args=parser.parse_args()
results=[]
for path in args.logs:
    log=path.read_text()
    if re.search(r'ERROR|illegal memory|not all particles|Not all particles',log):
        raise SystemExit(f'{path}: driver reported an error')
    expected=re.search(r'REPLAY_EXPECTED particles=(\d+) flux=([^\s]+)',log)
    result=re.search(r'REPLAY_RESULT particles=(\d+) median_seconds=([^\s]+) repetitions=(\d+)',log)
    if not expected or not result:
        raise SystemExit(f'{path}: incomplete replay')
    count=int(expected[1]);reference=float(expected[2]);repetitions=int(result[3])
    scores=[float(v) for v in re.findall(r'REPLAY_BATCH_FLUX sum=([^\s]+)',log)]
    if len(scores)!=repetitions+1:
        raise SystemExit(f'{path}: expected one tally check per warmup/timed move')
    error=max(abs(value-reference) for value in scores)
    if not error<=1e-10*max(1.,abs(reference)):
        raise SystemExit(f'{path}: weighted path-length mismatch {error}')
    results.append(dict(log=str(path),particles=count,median_seconds=float(result[2]),
                        repetitions=repetitions,max_absolute_tally_error=error,
                        max_relative_tally_error=error/max(1.,abs(reference))))
print(json.dumps(results,indent=2))
