from pathlib import Path
import subprocess,os,re,json,statistics,hashlib,time
r=Path.cwd();out=r/'build/final-sweep-results';corpus=json.loads((r/'build/final-sweep-input/manifest.json').read_text());rows=json.loads((out/'rows.json').read_text());assert sum(x['profile']=='gpu' for x in rows)==90;failures=[]
manifest=json.loads((out/'manifest.json').read_text());manifest.update(cpu_scope='Benchmark-only known-source initialization outside timer; long-double verified one million sources and byte-identical prefixes across banks. Geometry reused within process. Two rounds per bank with reversed MFP order; Final CPU grid prioritized; original CPU controls collected below MFP10. Original CPU long-flight controls uncollected due cost. Native MFP100 uses separate geometry envelope identical to GPU. Three measured calls per round below MFP10, one otherwise; each round has warmup.',cpu_executable_sha256={v:hashlib.sha256((r/'build/final-sweep-app/cpu-direct'/v/'replay_batch').read_bytes()).hexdigest() for v in ('element','native')},cpu_seed_manifest=json.loads((r/'build/final-sweep-input/seed-manifest.json').read_text()))
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
def save():
 (out/'rows.json').write_text(json.dumps(rows,indent=2));(out/'failures.json').write_text(json.dumps(failures,indent=2));summary=[]
 for case in corpus['rows']:
  d={k:case[k] for k in ('particles','ratio','tag')};d['methods']={}
  for name in ('gpu_element','gpu_entity_pinned','gpu_entity_register','cpu_element','cpu_entity'):
   rr=[row for row in rows if row['variant']==name and row['particles']==case['particles'] and row['ratio']==case['ratio']];values=[x for row in rr for x in row['samples_ms']]
   if values:d['methods'][name]=dict(median_ms=statistics.median(values),min_ms=min(values),max_ms=max(values),samples=len(values),rounds=len(rr))
  for name in ('gpu_entity_pinned','gpu_entity_register','cpu_entity'):
   baseline='cpu_element' if name=='cpu_entity' else 'gpu_element'
   if name in d['methods'] and baseline in d['methods']:d['methods'][name]['speedup_over_element']=d['methods'][baseline]['median_ms']/d['methods'][name]['median_ms']
  summary.append(d)
 (out/'comparison.json').write_text(json.dumps(dict(summary=summary,failures=failures,complete=len(rows)==138 and not failures),indent=2))
save()
for variant in ('native','element'):
 for index,count in enumerate((10000,100000,1000000)):
  allcases=[x for x in corpus['rows'] if x['particles']==count and (variant=='native' or x['ratio']<10)]
  groups=([allcases[:-1],allcases[-1:]] if variant=='native' else [allcases])
  for group in groups:
   name='cpu_entity' if variant=='native' else 'cpu_element'
   if all(any(row['variant']==name and row['particles']==count and row['ratio']==case['ratio'] and row['round']==rr for row in rows) for case in group for rr in (0,1)):continue
   suffix='large-envelope' if group[0]['ratio']==100 else 'ordinary';log=out/f'{name}-n{count}-{suffix}-batch.log';exe=r/'build/final-sweep-app/cpu-direct'/variant/'replay_batch'
   env=dict(os.environ,OMP_NUM_THREADS='2',OMP_PROC_BIND='false',PUMITALLY_REPLAY_CHECK='1',PUMITALLY_CLEANUP='0',PUMITALLY_REPLAY_SEEDS=str(r/'build/final-sweep-input'/f'seeds-{count}.bin'))
   for key in ('PUMITALLY_FUSED_MAPPED','PUMITALLY_PIN_REPLAY_INPUT','PUMITALLY_COORDINATE_LIMIT','PUMITALLY_PROFILE_ONE_CALL'):env.pop(key,None)
   if variant=='native':env['PUMITALLY_FUSED_MAPPED']='1'
   if group[0]['ratio']==100:env['PUMITALLY_COORDINATE_LIMIT']='92932.1136149001'
   command=[str(exe),corpus['mesh']]+[f"{1 if case['ratio']>=10 else 3}:{case['input']}" for case in group]
   print('RUN_BATCH',name,count,suffix,flush=True);start=time.monotonic();section=[];completed=0
   with log.open('w') as stream:
    process=subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    for line in process.stdout:
     stream.write(line);stream.flush()
     if line.startswith('REPLAY_CASE_BEGIN'):section=[line]
     elif section:section.append(line)
     if line.startswith('REPLAY_CASE_END'):
      text=''.join(section);marker=re.search(r'REPLAY_CASE_BEGIN round=(\d+) input=(\S+) repetitions=(\d+)',text);round_id=int(marker[1]);case=next(x for x in group if x['input']==marker[2]);reps=int(marker[3]);expected=re.search(r'REPLAY_EXPECTED particles=(\d+) flux=([^\s]+)',text);assert int(expected[1])==count;reference=float(expected[2]);scores=[float(x) for x in re.findall(r'REPLAY_BATCH_FLUX sum=([^\s]+)',text)];samples=[1000*float(seconds) for rep,seconds in re.findall(r'REPLAY_TIME repetition=(-?\d+) seconds=([^\s]+)',text) if int(rep)>=0]
      if re.search(r'ERROR|Not all particles|MAPPED_FUSED used=0',text):raise RuntimeError('driver failure '+str(log))
      assert len(scores)==reps+1 and len(samples)==reps
      assert text.count('REPLAY_SEEDED sources=')==reps+1
      error=max(abs(x-reference) for x in scores)/max(1.,abs(reference));assert error<=1e-10
      if variant=='native':assert text.count('MAPPED_FUSED used=1')==reps+1 and all(int(x)==0 for x in re.findall(r'MAPPED_FUSED.*state=(\d+)',text))
      row=dict(variant=name,profile='cpu',round=round_id,particles=count,ratio=case['ratio'],samples_ms=samples,median_ms=statistics.median(samples),max_relative_tally_error=error,elapsed_process_seconds=time.monotonic()-start,log=str(log));rows[:]=[x for x in rows if not(x['variant']==name and x['particles']==count and x['ratio']==case['ratio'] and x['round']==round_id)];rows.append(row);completed+=1;save();print('VALID',json.dumps(row),flush=True);section=[]
    returncode=process.wait()
   if returncode or completed!=2*len(group):raise RuntimeError(f'Incomplete batch: {log} code={returncode} completed={completed}')
print('DONE',len(rows),'valid',len(failures),'failures',flush=True)
