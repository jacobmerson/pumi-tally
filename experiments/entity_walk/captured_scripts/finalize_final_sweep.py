from pathlib import Path
import json,csv,platform,hashlib
r=Path.cwd();p=r/'build/final-sweep-results';d=json.loads((p/'comparison.json').read_text());rows=json.loads((p/'rows.json').read_text());failures=json.loads((p/'failures.json').read_text())
assert d['complete'] and len(rows)==138 and not failures
for case in d['summary']:
 assert len(case['methods'])==(5 if case['ratio']<10 else 4)
 assert all(v['samples']==(2 if name.startswith('cpu') and case['ratio']>=10 else 6) and v['rounds']==2 for name,v in case['methods'].items())
with (p/'timings.csv').open('w',newline='') as stream:
 writer=csv.writer(stream);writer.writerow(['particles','mfp_over_mean_diameter','variant','median_ms','min_ms','max_ms','samples','speedup_over_element'])
 for case in d['summary']:
  for name,v in case['methods'].items():writer.writerow([case['particles'],case['ratio'],name,v['median_ms'],v['min_ms'],v['max_ms'],v['samples'],v.get('speedup_over_element',1.)])
state=json.loads((p/'state.json').read_text());state.update(phase='complete',session=None,valid_case_rounds=len(rows),benchmark_processes=99,measured_calls=sum(len(x['samples_ms']) for x in rows),max_relative_tally_error=max(x['max_relative_tally_error'] for x in rows),failures=failures,cpu='AMD Ryzen 9 3900X; OMP_NUM_THREADS=2; OMP_PROC_BIND=false',gpu='RTX 2060 SUPER; sm_75',limitations=['One 3D Wistell-D mesh with 5716740 tetrahedra; no mesh-size scaling sweep','Single MPI rank and DPS backend only','Original CPU controls measured only at MFP ratios .001, .1, .83; final CPU method measured at all five ratios','Whole API combines traversal, storage, launch fusion and input handling; not pure algorithm speedup','CPU direct-host-pointer counterpart of final CUDA fused-input body','Setup, source reset and one-time external pin registration excluded; per-call-registration variant includes registration overhead','Aggregate weighted-path oracle on Wistell; separate analytic cube checks validate per-cell tallies'])
(p/'state.json').write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(state,indent=2))
for case in d['summary']:
 m=case['methods'];print(case['particles'],case['ratio'],*[f'{m[n]["median_ms"]:.4f}' for n in ['gpu_element','gpu_entity_pinned','gpu_entity_register','cpu_entity']],f'GPU {m["gpu_entity_pinned"]["speedup_over_element"]:.2f}x',f'CPU {m["cpu_entity"].get("speedup_over_element",0):.2f}x')
