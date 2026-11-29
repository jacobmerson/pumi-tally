from pathlib import Path
import subprocess,os,json
r=Path.cwd();out=r/'build/final-sweep-checks';out.mkdir(exist_ok=True);rows=[]
for variant in ('native','element'):
 exe=r/'build/final-sweep-app/cpu-direct'/variant;cwd=out/variant;cwd.mkdir(exist_ok=True);mesh=cwd/'cube.osh'
 env=dict(os.environ,OMP_NUM_THREADS='2',OMP_PROC_BIND='false',PUMITALLY_REPLAY_CHECK='1')
 if variant=='native':env['PUMITALLY_FUSED_MAPPED']='1'
 for name,args in [('create',['replay_mesh_check','create',str(mesh)]),('api',['replay_api_smoke',str(mesh)]),('score',['replay_mesh_check','verify',str(cwd/'fluxresult.osh')]),('reactivation',['replay_reactivation',str(mesh)]),('reactivation_score',['replay_mesh_check','verify-reactivation',str(cwd/'fluxresult.osh')])]:
  log=cwd/(name+'.log')
  with log.open('w') as stream:subprocess.run([str(exe/args[0])]+args[1:],cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
  text=log.read_text()
  if 'ERROR' in text or 'MAPPED_FUSED used=0' in text:raise RuntimeError(str(log))
  if variant=='native' and name in ('api','reactivation') and 'MAPPED_FUSED used=1' not in text:raise RuntimeError('fused not entered')
  rows.append(dict(backend='cpu',variant=variant,test=name,result='pass'));(out/'results.json').write_text(json.dumps(rows,indent=2));print('PASS',variant,name,flush=True)
