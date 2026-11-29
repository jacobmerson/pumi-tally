from pathlib import Path
import subprocess,os,re,json,statistics,hashlib,time
r=Path.cwd();out=r/'build/final-sweep-results';out.mkdir(exist_ok=True);corpus=json.loads((r/'build/final-sweep-input/manifest.json').read_text());rows=[];failures=[]
variants={
 'gpu_element':dict(exe=r/'build/replay-cuda/replay_transport',profile='gpu',method='element'),
 'gpu_entity_pinned':dict(exe=r/'build/replay-walk-mapped/replay_transport',profile='gpu',method='entity',pinned=True),
 'gpu_entity_register':dict(exe=r/'build/replay-walk-mapped/replay_transport',profile='gpu',method='entity',pinned=False),
 'cpu_element':dict(exe=r/'build/final-sweep-app/cpu-direct/element/replay_transport',profile='cpu',method='element'),
 'cpu_entity':dict(exe=r/'build/final-sweep-app/cpu-direct/native/replay_transport',profile='cpu',method='entity')}
manifest=dict(scope='Complete blocking PumiTally MoveToNextLocation API. Mesh setup and CopyInitialPosition excluded. Warmup then three measured calls per process, two reverse-order rounds. Unsorted identical uniform-start flights; no profiler. GPU pinned mode excludes one-time caller registration; register mode includes per-call registration/unregistration. CPU fused body uses direct host pointers, otherwise identical final algorithm. Single-rank DPS FP64, CPU two OpenMP threads.',corpus=corpus,variants={k:{**v,'exe':str(v['exe']),'sha256':hashlib.sha256(v['exe'].read_bytes()).hexdigest()} for k,v in variants.items()},repetitions=3,rounds=2)
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
def save():
 (out/'rows.json').write_text(json.dumps(rows,indent=2));(out/'failures.json').write_text(json.dumps(failures,indent=2))
 summary=[]
 for case in corpus['rows']:
  d={k:case[k] for k in ('particles','ratio','tag')};d['methods']={}
  for name in variants:
   values=[x for row in rows if row['variant']==name and row['particles']==case['particles'] and row['ratio']==case['ratio'] for x in row['samples_ms']]
   if values:d['methods'][name]=dict(median_ms=statistics.median(values),min_ms=min(values),max_ms=max(values),samples=len(values),rounds=sum(1 for row in rows if row['variant']==name and row['particles']==case['particles'] and row['ratio']==case['ratio']))
  for name in ('gpu_entity_pinned','gpu_entity_register','cpu_entity'):
   baseline='cpu_element' if name=='cpu_entity' else 'gpu_element'
   if name in d['methods'] and baseline in d['methods']:d['methods'][name]['speedup_over_element']=d['methods'][baseline]['median_ms']/d['methods'][name]['median_ms']
  summary.append(d)
 (out/'comparison.json').write_text(json.dumps(dict(summary=summary,failures=failures,complete=len(rows)+len(failures)==150),indent=2))
for profile,names in [('gpu',['gpu_element','gpu_entity_pinned','gpu_entity_register']),('cpu',['cpu_element','cpu_entity'])]:
 for round_id in range(2):
  for case in corpus['rows']:
   for name in names if round_id==0 else list(reversed(names)):
    v=variants[name];log=out/f"{name}-n{case['particles']}-r{case['tag']}-round{round_id}.log"
    env=dict(os.environ,OMP_NUM_THREADS='2',OMP_PROC_BIND='false',PUMITALLY_REPLAY_CHECK='1',PUMITALLY_CLEANUP='0')
    for key in ('PUMITALLY_FUSED_MAPPED','PUMITALLY_PIN_REPLAY_INPUT','PUMITALLY_COORDINATE_LIMIT','PUMITALLY_PROFILE_ONE_CALL'):env.pop(key,None)
    if v['method']=='entity':env['PUMITALLY_FUSED_MAPPED']='1'
    if v.get('pinned'):env['PUMITALLY_PIN_REPLAY_INPUT']='1'
    if case['ratio']==100:env['PUMITALLY_COORDINATE_LIMIT']='92932.1136149001'
    print('RUN',profile,round_id,name,case['particles'],case['ratio'],flush=True);start=time.monotonic()
    try:
     with log.open('w') as stream:subprocess.run([str(v['exe']),'bench',corpus['mesh'],case['input'],'3','resident'],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=600)
     text=log.read_text();expected=re.search(r'REPLAY_EXPECTED particles=(\d+) flux=([^\s]+)',text)
     if not expected or int(expected[1])!=case['particles']:raise RuntimeError('missing expected marker')
     reference=float(expected[2]);scores=[float(x) for x in re.findall(r'REPLAY_BATCH_FLUX sum=([^\s]+)',text)]
     samples=[1000*float(seconds) for rep,seconds in re.findall(r'REPLAY_TIME repetition=(-?\d+) seconds=([^\s]+)',text) if int(rep)>=0]
     if re.search(r'ERROR|Not all particles|MAPPED_FUSED used=0',text):raise RuntimeError('driver error or fallback')
     if len(scores)!=4 or len(samples)!=3:raise RuntimeError('missing samples')
     error=max(abs(x-reference) for x in scores)/max(1.,abs(reference))
     if not error<=1e-10:raise RuntimeError(f'tally error {error}')
     if v['method']=='entity' and text.count('MAPPED_FUSED used=1')!=4:raise RuntimeError('not final fused driver')
     if v['method']=='entity' and any(int(x)!=0 for x in re.findall(r'MAPPED_FUSED.*state=(\d+)',text)):raise RuntimeError('incomplete state')
     row=dict(variant=name,profile=profile,round=round_id,particles=case['particles'],ratio=case['ratio'],samples_ms=samples,median_ms=statistics.median(samples),max_relative_tally_error=error,process_seconds=time.monotonic()-start,log=str(log));rows.append(row);print('VALID',json.dumps(row),flush=True)
    except Exception as e:
     failure=dict(variant=name,profile=profile,round=round_id,particles=case['particles'],ratio=case['ratio'],error=str(e),log=str(log));failures.append(failure);print('FAILED',json.dumps(failure),flush=True)
    save()
print('DONE',len(rows),'valid',len(failures),'failures',flush=True)
