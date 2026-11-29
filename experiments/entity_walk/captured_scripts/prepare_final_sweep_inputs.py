from pathlib import Path
import subprocess,os,json,hashlib
r=Path.cwd();dest=r/'build/final-sweep-input';dest.mkdir(exist_ok=True)
mesh='/users/mersoj2/code/Pumi-Tally Example Case/wistell-D-bb-finemesh.osh';oracle='/users/mersoj2/code/pumi-pic/build/worktrees/search-pr-series/build/wistell-callback-comparison/oracle.txt';exe=r/'build/replay-walk-mapped/replay_transport'
rows=[]
for count in (10000,100000,1000000):
 for ratio,tag in ((.001,'0001'),(.1,'01'),(.83,'083'),(10.,'10'),(100.,'100')):
  name=f'wistell-{count}-{tag}.bin';path=dest/name
  old=r/'build/replay-input'/f'wistell-{count//1000}k-{tag}.bin'
  if count==1000000:old=r/'build/replay-input'/f'wistell-1m-{tag}.bin'
  if not path.exists():
   if old.exists():path.symlink_to(old)
   else:
    with path.with_suffix('.log').open('w') as log:subprocess.run([str(exe),'generate',mesh,oracle,str(count),str(ratio),str(path),'input'],env=dict(os.environ,PUMIPIC_WALK_START='uniform',OMP_NUM_THREADS='2',OMP_PROC_BIND='false'),stdout=log,stderr=subprocess.STDOUT,check=True)
  rows.append(dict(particles=count,ratio=ratio,tag=tag,input=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
  (dest/'manifest.json').write_text(json.dumps(dict(mesh=mesh,elements=5716740,ordering='original unsorted',starts='uniform in volume-weighted tetrahedra',rows=rows),indent=2))
  print('READY',name,flush=True)
