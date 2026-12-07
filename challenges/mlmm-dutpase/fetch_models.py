"""Fetch a named public checkpoint and verify it before use."""
from pathlib import Path
import argparse,hashlib,json,shutil,subprocess,urllib.request

ROOT=Path(__file__).resolve().parent
MODELS={
 'polar-s':('mace-polar-s','mace_polar_1','MACE-POLAR-1-S.model'),
 'polar-m':('mace-polar-m','mace_polar_1','MACE-POLAR-1-M.model'),
 'omol':('mace-omol','mace_omol_0','MACE-omol-0-extra-large-1024.model')}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',choices=MODELS);a=p.parse_args()
 method,release,filename=MODELS[a.model]
 expected=json.loads((ROOT/'CHECKPOINTS.json').read_text())[method]
 folder=ROOT/'weights';folder.mkdir(exist_ok=True);target=folder/filename
 if not target.exists():
  temporary=folder/(filename+'.download')
  url=f'https://github.com/ACEsuit/mace-foundations/releases/download/{release}/{filename}'
  try:
   with urllib.request.urlopen(url,timeout=90) as response,temporary.open('wb') as output:
    shutil.copyfileobj(response,output)
  except Exception:
   # An OS-trust-store curl can help where Python's CA store is incomplete.
   # TLS verification remains enabled in both routes.
   curl=shutil.which('curl.exe') or shutil.which('curl')
   if not curl:raise
   subprocess.run([curl,'--fail','--location','--show-error','--output',str(temporary),url],check=True)
  actual=hashlib.sha256(temporary.read_bytes()).hexdigest()
  if actual!=expected:raise ValueError(f'Checkpoint hash mismatch for {filename}; downloaded file is not used')
  temporary.replace(target)
 actual=hashlib.sha256(target.read_bytes()).hexdigest()
 if actual!=expected:raise ValueError(f'Existing checkpoint hash mismatch for {filename}; file was not replaced')
 print(json.dumps({'model':a.model,'file':str(target),'sha256':actual,'status':'verified'},indent=2))

if __name__=='__main__':main()
