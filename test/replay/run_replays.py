#!/usr/bin/env python3
"""Run public-driver replays serially, alternating order, without any builds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess

p=argparse.ArgumentParser()
p.add_argument('--element',required=True,type=Path)
p.add_argument('--entity',required=True,type=Path)
p.add_argument('--mesh',required=True,type=Path)
p.add_argument('--input',action='append',required=True,type=Path)
p.add_argument('--output',required=True,type=Path)
p.add_argument('--rounds',type=int,default=2)
p.add_argument('--repetitions',type=int,default=3)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
rows=[]
for round_number in range(a.rounds):
    order=('element','entity') if round_number%2==0 else ('entity','element')
    for data in a.input:
        for variant in order:
            exe=getattr(a,variant).resolve()
            log=a.output/f'{data.stem}-{variant}-round{round_number}.log'
            command=[str(exe),'bench',str(a.mesh.resolve()),str(data.resolve()),str(a.repetitions),'resident']
            print('RUN',round_number,variant,data.name,flush=True)
            with log.open('w') as stream:
                subprocess.run(command,env=dict(os.environ,PUMITALLY_REPLAY_CHECK='1'),
                               stdout=stream,stderr=subprocess.STDOUT,check=True)
            text=log.read_text()
            if re.search(r'ERROR|illegal memory|Not all particles',text):
                raise RuntimeError(f'driver failure: {log}')
            expected=re.search(r'REPLAY_EXPECTED particles=(\d+) flux=([^\s]+)',text)
            result=re.search(r'REPLAY_RESULT particles=(\d+) median_seconds=([^\s]+) repetitions=(\d+)',text)
            if not expected or not result:
                raise RuntimeError(f'incomplete replay: {log}')
            count=int(expected[1]); reference=float(expected[2])
            scores=[float(x) for x in re.findall(r'REPLAY_BATCH_FLUX sum=([^\s]+)',text)]
            times=[float(value) for repeat,value in re.findall(r'REPLAY_TIME repetition=(-?\d+) seconds=([^\s]+)',text) if int(repeat)>=0]
            error=max(abs(x-reference) for x in scores) if scores else float('inf')
            if len(scores)!=a.repetitions+1 or len(times)!=a.repetitions or not error<=1e-10*max(1.,abs(reference)):
                raise RuntimeError(f'failed tally/timing validation: {log}, error={error}')
            row=dict(round=round_number,variant=variant,particles=count,log=str(log),
                     times_seconds=times,median_seconds=statistics.median(times),
                     max_relative_tally_error=error/max(1.,abs(reference)))
            rows.append(row)
            (a.output/'rows.json').write_text(json.dumps(rows,indent=2)+'\n')
            print('VALID',count,variant,row['median_seconds'],flush=True)
summary=[]
for count in sorted({r['particles'] for r in rows}):
    medians={}
    for variant in ('element','entity'):
        values=[t for r in rows if r['particles']==count and r['variant']==variant for t in r['times_seconds']]
        medians[variant]=statistics.median(values)
    summary.append(dict(particles=count,element_seconds=medians['element'],entity_seconds=medians['entity'],
                        speedup=medians['element']/medians['entity']))
manifest=dict(summary=summary,rows=rows,description='Full PumiTally MoveToNextLocation API: host-event element control versus fused native entity callback; includes staging, origin checking and requested rebuilds. Each particle is reset to its supplied origin using CopyInitialPosition outside timing. Not a pure traversal-algorithm comparison.',
              executable_sha256={v:hashlib.sha256(getattr(a,v).read_bytes()).hexdigest() for v in ('element','entity')},
              input_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in a.input})
(a.output/'comparison.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(summary,indent=2),flush=True)
