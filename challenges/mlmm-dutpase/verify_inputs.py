"""Compare all distributed QM/MM arrays with the unchanged source archives."""
from pathlib import Path
import hashlib,json,re,tarfile
import numpy as np

ROOT=Path(__file__).resolve().parent
Z={'H':1,'C':6,'N':7,'O':8,'Mg':12,'P':15,'S':16}

def parse(raw):
 lines=raw.decode().splitlines();i=next(i for i,l in enumerate(lines) if re.fullmatch(r'\s*-?\d+\s+\d+\s*',l))
 q,m=map(int,lines[i].split());i+=1;numbers=[];xyz=[]
 while i<len(lines) and lines[i].strip():
  v=lines[i].split();assert len(v)==4;numbers.append(Z[v[0].capitalize()]);xyz.append([float(x) for x in v[1:]]);i+=1
 mm=np.array([[float(v) for v in line.split()] for line in lines[i:] if line.strip()])
 return np.array(numbers),np.array(xyz),mm,q,m

def main():
 entries=[]
 for line in (ROOT/'sequences.fasta').read_text().splitlines():
  if line.startswith('>'):entries.append('')
  elif line.strip():entries[-1]+=line.strip()
 assert len(entries)==3 and len(entries[0])==154 and entries[0][144]=='H'
 assert entries[1]==entries[0][:144]+'A'+entries[0][145:] and entries[2]==entries[0][:137]
 record=json.loads((ROOT/'RUN_RECORD.json').read_text());n=0
 for archive in record['archives']:
  path=ROOT/archive['file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==archive['sha256']
  dataset=ROOT/'datasets'/f"dUTPase_{archive['case']}_original2013"
  meta=json.loads((dataset/'manifest.json').read_text());coords=[]
  with tarfile.open(path,'r:*') as t:
   members={Path(m.name).name:m for m in t if m.isfile()}
   assert len(members)==len(meta['points'])
   for p in meta['points']:
    raw=t.extractfile(members[p['label']]).read();assert hashlib.sha256(raw).hexdigest()==p['source_sha256']
    z,x,mm,q,m=parse(raw);stored=np.load(dataset/p['file'])
    assert np.array_equal(z,stored['Z']) and np.array_equal(x,stored['xyz']) and np.array_equal(mm,stored['mm'])
    assert np.isfinite(x).all() and np.isfinite(mm).all()
    assert (q,m)==(p['charge'],p['multiplicity'])==(-2,1)
    assert len(z)==p['QM_atoms'] and len(mm)==p['MM_points']
    assert np.count_nonzero(z==12)==1 and np.count_nonzero(z==15)==3
    a=meta['coordinate_mapping'];d=lambda u,v:float(np.linalg.norm(x[a[u]]-x[a[v]]))
    cv=d('P_alpha','leaving_O')-d('P_alpha','water_O')+.5*(d('water_O','transferring_H')-d('transferring_H','acceptor_O'))
    assert abs(cv-p['coordinate'])<1e-10;coords.append(cv);n+=1
  assert np.all(np.diff(coords)>0)
 assert n==71
 report={'status':'passed','configurations':n,'protein_sequences':'WT and two specified mutants verified','scope':'Original archive hashes and exact QM/MM input arrays, chemical state and path ordering verified'}
 out=ROOT/'outputs';out.mkdir(exist_ok=True);(out/'input-validation.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2))

if __name__=='__main__':main()
