#!/usr/bin/env python3
"""Copy the production sources and apply the isolated, opt-in benchmark fixture."""
from pathlib import Path
import argparse,shutil,subprocess,hashlib,json
p=argparse.ArgumentParser();p.add_argument('destination',type=Path);args=p.parse_args()
experiment=Path(__file__).resolve().parent;root=experiment.parents[1];dest=args.destination.resolve()
if dest.exists():raise SystemExit('Choose a new destination; existing directories are not overwritten.')
dest.mkdir(parents=True)
for directory in ('src','cmake'):shutil.copytree(root/directory,dest/directory)
shutil.copy2(root/'CMakeLists.txt',dest/'CMakeLists.txt')
subprocess.run(['patch','--batch','-p1','-i',str(experiment/'seeded_preparation.patch')],cwd=dest,check=True)
print('CPU fixture:',dest)
print('Build this copy with PUMITALLY_NATIVE_ENTITY_WALK=ON and CMAKE_CXX_FLAGS=-DPUMITALLY_REPLAY_SEEDED_PREPARATION; supply your installed CPU pumipic_DIR.')
print('The seed file is enabled by PUMITALLY_REPLAY_SEEDS; source generation and source-cell validation must precede timings.')
