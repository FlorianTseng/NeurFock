"""Material and dataset access.

`Material` holds everything the network needs for one structure (overlap, H_core and their square-root
metric factors in the angular AO frame, geometry features). `TrajectoryDataset` reads the label archives
listed in index.json (written by data/finalize.py), builds the materials once and caches them under
WORKSPACE/cache/materials.
"""
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, fields
from pathlib import Path
import hashlib
import json
import os
import threading

import numpy as np
import torch
from scipy.linalg import block_diag

from .basis import OrbitalBasis
from .geometry import periodic_geometry
from .physics import metric_factors
from .neurfock_io import Archive

from .paths import WORKSPACE as PROJECT


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


@dataclass
class Material:
    material_id: str
    elements: list
    nelectron: int
    S: torch.Tensor
    angular: torch.Tensor
    slots: torch.Tensor
    positions: torch.Tensor
    lattice: torch.Tensor
    atomic_numbers: torch.Tensor
    static_S: torch.Tensor
    static_H: torch.Tensor
    geometry: torch.Tensor
    metric_root: torch.Tensor
    metric_invroot: torch.Tensor
    overlap_angular: torch.Tensor
    hcore_angular: torch.Tensor

    def to(self, device):
        return Material(**{f.name: getattr(self, f.name).to(device) if isinstance(getattr(self, f.name), torch.Tensor)
                           else getattr(self, f.name) for f in fields(self)})


class TrajectoryDataset:
    """Material cache: builds each material of the index once, then serves it from an in-memory LRU
    (bounded by config['cache_materials']) and a disk cache under WORKSPACE/cache/materials."""

    def __init__(self, index, config):
        self.index = read_json(index) if isinstance(index, (str, Path)) else index
        payload = {key: value for key, value in self.index.items() if key != 'sha256'}
        if hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() != self.index['sha256']:
            raise ValueError('Index fingerprint mismatch')
        self.root = Path(self.index['dataset_root'])
        self.basis, self.config = OrbitalBasis(), config
        self.materials = OrderedDict()
        # The trainer's prefetch thread pool reads and writes this LRU concurrently: lookups and insertions
        # take a lock, while the build / torch.load stay outside it so streaming is not serialized.
        self._mat_lock = threading.Lock()
        self.cache = PROJECT / 'cache/materials'
        self.cache.mkdir(parents=True, exist_ok=True)
        self.by_material = {}
        for row in self.index['trajectories']:
            self.by_material.setdefault(row['parent_material_id'], []).append(row)

    def material(self, row):
        mid = row['parent_material_id']
        with self._mat_lock:
            if mid in self.materials:
                self.materials.move_to_end(mid)
                return self.materials[mid]
        directory = self.root / row['directory']
        key = hashlib.sha256(json.dumps([mid, row['shared_operators_sha256'],
            file_hash(directory / 'cell.json'), self.config['model']['cutoff'],
            self.config['model']['radial'], self.config['model']['lmax'], 1]).encode()).hexdigest()[:20]
        cached = self.cache / f'{mid}-{key}.pt'
        if cached.exists():
            try:
                material = torch.load(cached, map_location='cpu', weights_only=False)
            except Exception:               # unreadable cache (interrupted write): rebuild
                material = self._material(row)
        else:
            material = self._material(row)
            # tmp name must be unique per WRITER, not per process: pool threads
            # share a pid, and two simultaneous first-touch builds of the same
            # material would otherwise race on one tmp file — one thread's
            # replace() moves it away and the other's raises FileNotFoundError.
            temporary = cached.with_suffix(
                f'.{os.getpid()}.{threading.get_ident()}.tmp')
            torch.save(material, temporary)
            temporary.replace(cached)
        with self._mat_lock:
            self.materials[mid] = material
            while len(self.materials) > self.config.get('cache_materials', 32):
                self.materials.popitem(last=False)
        return material

    def _material(self, row):
        import ast
        directory = self.root / row['directory']
        cell = read_json(directory / 'cell.json')
        if cell.get('cart') or cell.get('spin') or cell.get('dimension') != 3 or cell['unit'] != 'Angstrom':
            raise ValueError('Expected real spherical nonmagnetic Gamma RKS')
        atoms = ast.literal_eval(cell['atom']) if isinstance(cell['atom'], str) else cell['atom']
        elements, positions = [atom[0] for atom in atoms], np.array([atom[1] for atom in atoms])
        lattice = np.array(cell['a'])
        atomic = [self.basis.atomic(element) for element in elements]
        expected = [(i, int(b[1]), int(b[3])) for i, atom in enumerate(atomic) for b in atom[0]._bas]
        if expected != [(int(b[0]), int(b[1]), int(b[3])) for b in cell['_bas']]:
            raise ValueError('Native AO shell order differs from frozen BOA basis')
        angular = torch.tensor(block_diag(*[a[2] for a in atomic]), dtype=torch.float64)
        slots = torch.tensor(np.concatenate([a[1] + i * self.basis.dim for i, a in enumerate(atomic)]), dtype=torch.long)
        with Archive(directory / 'states.npz') as archive:
            overlap, core = archive.operators()
        s, h = [torch.tensor(np.asarray(value), dtype=torch.float64) for value in (overlap, core)]
        root, invroot = metric_factors(s)
        d = self.basis.dim
        embedding = torch.zeros(len(elements) * d, len(s), dtype=torch.float64)
        embedding[slots, torch.arange(len(s))] = 1

        def static_blocks(matrix):
            matrix = matrix / (matrix.norm() / len(matrix)**.5).clamp_min(1e-10)
            full = embedding @ matrix @ embedding.T
            return full.reshape(len(elements), d, len(elements), d).permute(0, 2, 1, 3)

        geometry, _ = periodic_geometry(elements, positions, lattice,
            self.config['model']['cutoff'], self.config['model']['radial'], self.config['model']['lmax'])
        nelectron = int(row['nelectron'])
        return Material(row['parent_material_id'], elements, nelectron, s, angular, slots,
            torch.tensor(positions, dtype=torch.float64), torch.tensor(lattice, dtype=torch.float64),
            torch.tensor([a[0].atom_charge(0) for a in atomic], dtype=torch.long),
            static_blocks(angular @ s @ angular.T), static_blocks(angular @ invroot @ h @ invroot @ angular.T),
            geometry,
            angular @ root @ angular.T, angular @ invroot @ angular.T, angular @ s @ angular.T,
            angular @ h @ angular.T)
