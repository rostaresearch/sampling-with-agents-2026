"""Frozen quantum/MM-field energies and raw QM electronic forces for the IOP set."""
import argparse,pathlib,json,hashlib,time,os,numpy as np,torch
from ase import Atoms
from ase.units import Hartree,Bohr
from mace.calculators import mace_polar,mace_omol
from mace_point_mm import attach_point_mm,clear_point_mm
p=argparse.ArgumentParser();p.add_argument('--root',default=str(pathlib.Path(__file__).parent));p.add_argument('--out-subdir',default='outputs/results');p.add_argument('--method',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--dataset',action='append',required=True);p.add_argument('--limit',type=int);p.add_argument('--device',default='cuda');a=p.parse_args()
root=pathlib.Path(a.root);out=root/a.out_subdir/a.method;out.mkdir(parents=True,exist_ok=True);torch.set_default_dtype(torch.float64);torch.set_num_threads(2);factor=23.06054783061903;tick=time.time();state={'method':a.method,'status':'loading','checkpoint_sha256':hashlib.sha256(pathlib.Path(a.checkpoint).read_bytes()).hexdigest(),'device':a.device,'dtype':'float64','points':[]}
def dump():(out/'status.json').write_text(json.dumps(state,indent=2)+'\n')
dump()
try:
 polar=a.method.startswith('mace-polar')
 if polar:
  probe=json.loads((root/'mm_embedding'/a.method/'probe.json').read_text());assert probe['numerical_checks_pass'] and probe['checkpoint_sha256']==state['checkpoint_sha256'];calc=mace_polar(model=a.checkpoint,device=a.device,default_dtype='float64',pbc_handling='realspace',compute_stress=False);model=calc.models[0]
 else:calc=mace_omol(model=a.checkpoint,device=a.device,default_dtype='float64')
 state['setup_seconds']=time.time()-tick;state['status']='evaluating';dump()
 for name in [n.strip() for n in a.dataset]:
  meta=json.loads((root/'datasets'/name/'manifest.json').read_text());rows=[]
  for i,pt in enumerate(meta['points'][:a.limit] if a.limit else meta['points']):
   t=time.time();v=np.load(root/'datasets'/name/pt['file']);atoms=Atoms(numbers=v['Z'],positions=v['xyz'],pbc=False);atoms.info.update(charge=pt['charge'],spin=pt['multiplicity']);row={'dataset':name,'point':i,'label':pt['label'],'coordinate':pt['coordinate'],'stage':pt.get('stage'),'source_sha256':pt['source_sha256'],'charge':pt['charge'],'multiplicity':pt['multiplicity']}
   if polar:
    if hasattr(model.electric_potential_descriptor,'clear_external_sources'):clear_point_mm(model)
    data=calc._atoms_to_batch(atoms).to_dict();pred=model(data,compute_force=False,compute_stress=False);gas=float(pred['energy'].sum().detach())*factor;row['ML_gas_kcal_mol']=gas
    assert len(v['mm'])>0,'Native MM charges missing'
    mm=torch.tensor(v['mm'],dtype=torch.float64,device=a.device);attach_point_mm(model,mm[:,:3],mm[:,3]);pred=model(data,compute_force=True,compute_stress=False);e=float(pred['energy'].sum().detach())*factor;f=pred['forces'].detach().cpu().numpy();charge=float(pred['total_charge'].sum().detach());assert np.isfinite(e) and np.isfinite(f).all() and abs(charge-pt['charge'])<1e-6
    row.update(ML_embedded_electronic_kcal_mol=e,MM_embedding_shift_kcal_mol=e-gas,total_QM_charge_e=charge,MM_points=len(mm));classical=pt.get('native_classical_remainder_kcal_mol')
    if classical is not None:row['ML_MM_total_kcal_mol']=e+classical
    forcefile=out/(name+f'_force_{i:03d}.npz');arrays={'ML_QM_force_eV_A':f}
    if 'reference_QM_gradient_hartree_bohr' in v:
     ref=-v['reference_QM_gradient_hartree_bohr']*Hartree/Bohr;assert ref.shape==f.shape;arrays['reference_QM_force_eV_A']=ref;row['QM_electronic_force_component_RMS_difference_kcal_mol_A']=float(np.sqrt(np.mean((f-ref)**2))*factor)
     if 'is_link' in v:
      real=~v['is_link'];row['real_QM_electronic_force_component_RMS_difference_kcal_mol_A']=float(np.sqrt(np.mean((f[real]-ref[real])**2))*factor)
    np.savez_compressed(forcefile,**arrays);row['force_file']=forcefile.name;row['force_scope']='Raw independent QM atoms including virtual links; excludes classical MM/LJ gradients and link-force projection.'
   else:
    atoms.calc=calc;row['ML_gas_kcal_mol']=float(atoms.get_potential_energy())*factor;assert np.isfinite(row['ML_gas_kcal_mol']);row['scope']='Isolated QM only; not a full MM-embedded model.'
   row['seconds']=time.time()-t;rows.append(row);state['points'].append(row);(out/(name+'.json')).write_text(json.dumps({'method':a.method,'checkpoint_sha256':state['checkpoint_sha256'],'points':rows},indent=2)+'\n');dump();print(json.dumps({'dataset':name,'point':i,'seconds':row['seconds'],'force_RMS':row.get('real_QM_electronic_force_component_RMS_difference_kcal_mol_A')}),flush=True)
 state.update(status='complete',total_seconds=time.time()-tick);dump()
except Exception as exc:state.update(status='failed',error=repr(exc));dump();raise
