from pathlib import Path
import subprocess,os,re,json,statistics,hashlib
r=Path.cwd();out=r/'build/plain-mapped-results';out.mkdir(exist_ok=True)
mesh='/users/mersoj2/code/Pumi-Tally Example Case/wistell-D-bb-finemesh.osh';data=r/'build/replay-input/wistell-1m-083.bin'
variants={'previous_pinned':(r/'build/mapped-segment-snapshot/replay_transport',True),'fixed_pinned':(r/'build/replay-walk-mapped/replay_transport',True),'fixed_per_call':(r/'build/replay-walk-mapped/replay_transport',False)}
rows=[]
for round_id,order in enumerate((list(variants),list(reversed(variants)))):
 for variant in order:
  exe,pinned=variants[variant];name=out/f'{variant}-r{round_id}.log'
  env=dict(os.environ,PUMITALLY_FUSED_MAPPED='1',PUMITALLY_REPLAY_CHECK='1',PUMITALLY_CLEANUP='0')
  env.pop('PUMITALLY_PIN_REPLAY_INPUT',None)
  if pinned:env['PUMITALLY_PIN_REPLAY_INPUT']='1'
  with name.open('w') as log:subprocess.run([str(exe),'bench',mesh,str(data),'7','resident'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  text=name.read_text();expected=float(re.search(r'REPLAY_EXPECTED particles=1000000 flux=([^\s]+)',text)[1]);scores=[float(x) for x in re.findall(r'REPLAY_BATCH_FLUX sum=([^\s]+)',text)]
  if len(scores)!=8 or re.search(r'ERROR|Not all particles|MAPPED_FUSED used=0',text) or text.count('MAPPED_FUSED used=1')!=8 or max(abs(x-expected) for x in scores)>1e-10*expected:raise RuntimeError(str(name))
  times=[1000*float(seconds) for rep,seconds in re.findall(r'REPLAY_TIME repetition=(-?\d+) seconds=([^\s]+)',text) if int(rep)>=0]
  row=dict(round=round_id,variant=variant,api_ms=statistics.median(times),samples_ms=times,speedup_over_original_driver=319.283859/statistics.median(times));rows.append(row);print('VALID',row,flush=True);(out/'rows.json').write_text(json.dumps(rows,indent=2)+'\n')
summary=[]
for variant in variants:
 samples=[x for row in rows if row['variant']==variant for x in row['samples_ms']];median=statistics.median(samples);summary.append(dict(variant=variant,api_ms=median,min_ms=min(samples),max_ms=max(samples),samples=len(samples),speedup_over_original_driver=319.283859/median))
(out/'comparison.json').write_text(json.dumps(dict(scope='Actual complete API, no profiler attached, original unsorted million-particle .83 bank, seven measured calls plus warmup per process, two reverse-order rounds. Pinned variants exclude one-time external host registration, which is printed separately. Per-call variant includes registration and unregistration each time.',summary=summary,rows=rows,input_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),exe_sha256={k:hashlib.sha256(v[0].read_bytes()).hexdigest() for k,v in variants.items()}),indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)
