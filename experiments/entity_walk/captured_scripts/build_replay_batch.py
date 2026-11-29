from pathlib import Path
import json,subprocess
r=Path.cwd();p=r/'build/final-sweep-app/cpu-direct';manifest=json.loads((p/'manifest.json').read_text());commands=manifest['commands']
for variant in ('native','element'):
 old=str(p/variant/'replay_transport.o');compile=next(c[:] for c in commands if '-c' in c and c[-1]==old);compile[compile.index('-c')+1]=str(r/'build/final-sweep-app/replay_batch.cpp');compile[-1]=str(p/variant/'replay_batch.o');link=next(c[:] for c in commands if '-c' not in c and old in c);link=[x.replace('replay_transport','replay_batch') for x in link]
 with (p/variant/'batch-build.log').open('w') as log:
  subprocess.run(compile,stdout=log,stderr=subprocess.STDOUT,check=True);subprocess.run(link,stdout=log,stderr=subprocess.STDOUT,check=True)
 print('BUILT',variant,flush=True)
