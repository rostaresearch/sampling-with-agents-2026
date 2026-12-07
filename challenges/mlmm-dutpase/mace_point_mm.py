"""Aperiodic fixed-point-charge coupling to the native PolarMACE field update.

QM densities keep their checkpoint GTO widths and finite-difference multipoles.
External MM sources are point monopoles (zero source width), not a uniform field.
This is a research adapter that requires validation; it is not the native ASE API.
MM-MM, classical boundary terms and QM-MM LJ belong to the native MM remainder.
"""
import math
import torch
from graph_longrange.external_source_features import GTOElectrostaticExternalSourceFeatures
from graph_longrange.external_source_energy import GTOElectrostaticCrossEnergy,GTOElectrostaticExternalSourceEnergy
from graph_longrange.utils import FIELD_CONSTANT

K=FIELD_CONSTANT/(4*math.pi)  # eV angstrom / e^2; native graph_longrange constant

def point_potential(target,source,charges,widths,chunk=256):
    """Point-MM potential projected onto Gaussian receive functions.

    Convolution width = sigma_receive; denominator sqrt(2)*sigma_receive.
    The 1e-6 angstrom denominator regularizer matches graph_longrange's kernel.
    """
    value=target.new_zeros((len(target),len(widths)))
    for start in range(0,len(source),chunk):
        stop=min(start+chunk,len(source))
        r=torch.linalg.vector_norm(source[start:stop,None,:]-target[None,:,:],dim=-1)
        smooth=torch.erf(r[:,:,None]/(math.sqrt(2)*widths[None,None,:]))/(r[:,:,None]+1e-6)
        value=value+K*torch.sum(charges[start:stop,None,None]*smooth,dim=0)
    return value

class PointMMFeatures(GTOElectrostaticExternalSourceFeatures):
    def __init__(self,base):
        super().__init__(base,external_scale=.5)  # half in each spin channel
    def _forward_dynamic_source_target_realspace(self,source_feats,cache):
        self._require_cache_mode(cache,'st_realspace')
        assert not torch.any(source_feats[:,1:]!=0),'MM sources must be monopoles'
        block=self.base.realspace_features
        assert block.projection_max_l==1 and block.density_max_l==1
        source=cache['src_positions'];target=cache['tgt_positions']
        assert torch.all(cache['src_batch']==0) and torch.all(cache['tgt_batch']==0)
        shifts=torch.stack([torch.zeros_like(block.x),block.x,block.y,block.z]).to(target)
        extended=(target[:,None,:]+shifts[None,:,:]).reshape(-1,3)
        widths=target.new_tensor(block.projection_smearing_widths)
        phi=point_potential(extended,source,source_feats[:,0],widths).reshape(len(target),4,-1)
        n=block.num_radial;result=target.new_zeros((len(target),4*n))
        result[:,:n]=block.l0_factors*phi[:,0,:]
        result[:,n::3]=block.l1_factors*(phi[:,2,:]-phi[:,0,:])
        result[:,n+1::3]=block.l1_factors*(phi[:,3,:]-phi[:,0,:])
        result[:,n+2::3]=block.l1_factors*(phi[:,1,:]-phi[:,0,:])
        return result

class PointMMCrossEnergy(GTOElectrostaticCrossEnergy):
    def _forward_realspace(self,source_feats,source_positions,source_batch,
                           target_feats,target_positions,target_batch,num_graphs):
        assert num_graphs==1 and torch.all(source_batch==0) and torch.all(target_batch==0)
        assert not torch.any(target_feats[:,1:]!=0),'MM sources must be monopoles'
        q,positions,_=self._as_displaced_charges(source_feats,source_positions,source_batch)
        sigma=self.reference_energy.realspace_energy.density_smearing_width
        potential=point_potential(positions,target_positions,target_feats[:,0],positions.new_tensor([sigma]))[:,0]
        return torch.sum(q*potential).reshape(1)

def attach_point_mm(model,xyz_mm,q_mm):
    """Attach or update external fixed point charges on a realspace PolarMACE."""
    if not isinstance(model.electric_potential_descriptor,PointMMFeatures):
        assert model.pbc_handling=='realspace'
        model.electric_potential_descriptor=PointMMFeatures(model.electric_potential_descriptor)
        base=model.coulomb_energy
        cross=PointMMCrossEnergy.from_energy(base)
        model.coulomb_energy=GTOElectrostaticExternalSourceEnergy(base,cross)
    dimension=model.coulomb_energy.base.realspace_energy.density_max_l
    coeff=xyz_mm.new_zeros((len(xyz_mm),(dimension+1)**2));coeff[:,0]=q_mm
    batch=torch.zeros(len(xyz_mm),dtype=torch.long,device=xyz_mm.device)
    model.electric_potential_descriptor.set_external_sources(coeff,xyz_mm,batch)
    model.coulomb_energy.set_external_sources(coeff,xyz_mm,batch)

def clear_point_mm(model):
    model.electric_potential_descriptor.clear_external_sources()
    model.coulomb_energy.clear_external_sources()
