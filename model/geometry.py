"""Periodic geometry features of a structure (no density information)."""
import numpy as np
import torch
from e3nn import o3
from ase import Atoms
from ase.neighborlist import neighbor_list


def periodic_geometry(elements, positions, lattice, cutoff=8., radial=8, lmax=3):
    """Image displacement features; electronic Gamma blocks are never replicated."""
    atoms = Atoms(elements,positions=positions,cell=lattice,pbc=True)
    i,j,delta = neighbor_list("ijD",atoms,cutoff,self_interaction=True)
    n = len(elements)
    delta = torch.tensor(delta,dtype=torch.float64)
    distance = delta.norm(dim=-1)
    sh = o3.spherical_harmonics(list(range(lmax+1)),delta,normalize=True,normalization="component")
    weight = (1-distance/cutoff).clamp_min(0)**2*(1+2*distance/cutoff)
    centers = torch.linspace(0,cutoff,radial,dtype=torch.float64)
    rbf = torch.exp(-((distance[:,None]-centers)*radial/cutoff)**2)
    index = torch.tensor(i*n+j,dtype=torch.long)
    sumsh = torch.zeros(n*n,sh.shape[-1],dtype=torch.float64)
    sums = torch.zeros(n*n,1,dtype=torch.float64)
    sumsh.index_add_(0,index,weight[:,None]*sh)
    sums.index_add_(0,index,weight[:,None])
    sumsh = sumsh/sums.clamp_min(1)
    features = []
    start = 0
    for L in range(lmax+1):
        size = 2*L+1
        part = (rbf[:,:,None]*sh[:,None,start:start+size]*weight[:,None,None]).flatten(1)
        result = torch.zeros(n*n,radial*size,dtype=torch.float64)
        result.index_add_(0,index,part)
        features.append(result/sums.clamp_min(1))
        start += size
    return torch.cat(features,dim=-1),sumsh
