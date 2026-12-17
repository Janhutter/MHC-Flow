import csv
import gzip
import json
from collections import Counter
from io import StringIO
from pathlib import Path

import h5py
import numpy as np
import torch
from Bio import PDB
from Bio.SeqUtils import seq1
from openfold.np.residue_constants import restypes
from torch.utils.data import Dataset

from dataset_8k_xray import PDB_Dataset, one_hot_encode_sequence


SPLIT_KEYS = {
    'train': 'train_clusters',
    'valid': 'validation_clusters',
    'test': 'test_clusters',
}


class PDB_Dataset_Mixed(Dataset):
    """C-alpha structures from the released MHC-Diff paper split or legacy split files."""

    def __init__(self, datadir, split='train'):
        split = split.removeprefix('100k_')
        if split not in SPLIT_KEYS:
            raise ValueError(f'Unknown 100K split: {split}')
        root = Path(datadir)
        recipe = root / 'split_recipes' / 'paper_split.json'
        index = root / 'samples.tsv.gz'
        if recipe.exists() or index.exists():
            self.entry_sources = self._load_release(root, recipe, index, split)
        else:
            path = root / f'100k_{split}.hdf5'
            if not path.is_file():
                raise FileNotFoundError(
                    f'No MHC-Diff 100K release found in {root}. Expected {recipe} and {index}, '
                    f'or the legacy split file {path}.'
                )
            with h5py.File(path, 'r') as handle:
                self.entry_sources = dict.fromkeys(handle.keys(), path)

        self.pdb_names = list(self.entry_sources)
        if not self.pdb_names:
            raise ValueError(f'The MHC-Diff 100K {split} split is empty in {root}')

    @staticmethod
    def _load_release(root, recipe, index, split):
        with recipe.open() as handle:
            definition = json.load(handle)
        clusters = {key: set(definition[key]) for key in SPLIT_KEYS.values()}
        cluster_ids = [cluster for group in clusters.values() for cluster in group]
        if len(cluster_ids) != len(set(cluster_ids)) or any(not group for group in clusters.values()):
            raise ValueError(f'Expected nonempty, disjoint cluster assignments in {recipe}')

        entries = {}
        counts = Counter()
        seen = set()
        with gzip.open(index, 'rt', newline='') as handle:
            for row in csv.DictReader(handle, delimiter='\t'):
                name = row['sample_id']
                cluster = int(row['cluster_id'])
                if name in seen or cluster not in cluster_ids:
                    raise ValueError(f'Duplicate sample or unassigned cluster for {name} in {index}')
                seen.add(name)
                if cluster in clusters[SPLIT_KEYS[split]]:
                    counts[row['source']] += 1
                    filename = Path(row['structure_file']).name.removesuffix('.gz').removesuffix('.zip')
                    entries[name] = root / 'structures' / filename

        recipe_split = SPLIT_KEYS[split].removesuffix('_clusters')
        counts_to_check = {
            f'{recipe_split}_structures': len(entries),
            f'{recipe_split}_xray': counts['xray'],
        }
        for key, actual in counts_to_check.items():
            if key in definition and definition[key] != actual:
                raise ValueError(f'{index} contains {actual} for {key}, expected {definition[key]} from {recipe}')

        for path in sorted(set(entries.values())):
            if not path.is_file():
                raise FileNotFoundError(
                    f'Missing 100K {split} structures: {path}. Extract the dataset archive '
                    'and unpack any compressed HDF5 structure files.'
                )
        return entries

    def __len__(self):
        return len(self.pdb_names)

    def __getitem__(self, index):
        name = self.pdb_names[index]
        path = self.entry_sources[name]
        try:
            with h5py.File(path, 'r') as handle:
                entry = handle[name]
                if isinstance(entry, h5py.Group):
                    peptide = self._read_atom14(entry['peptide'])
                    protein = self._read_atom14(entry['protein'])
                else:
                    model = PDB.PDBParser(QUIET=True).get_structure(name, StringIO(entry.asstr()[()]))[0]
                    peptide = self._read_pdb_chain(model['P'])
                    protein = self._read_pdb_chain(model['M'], max_residues=178)
            data = {'graph_name': name}
            for prefix, (coords, sequence) in (('peptide', peptide), ('protein_pocket', protein)):
                if not sequence or not np.isfinite(coords).all():
                    raise ValueError(f'Empty or nonfinite C-alpha coordinates for {prefix}')
                data[f'{prefix}_positions'] = torch.as_tensor(coords, dtype=torch.float32)
                data[f'{prefix}_features'] = one_hot_encode_sequence(sequence)
                data[f'{prefix}_idx'] = torch.ones(len(sequence), dtype=torch.bool)
                data[f'num_{prefix}_residues'] = len(sequence)
            data['pos_in_seq'] = torch.arange(1, len(peptide[1]) + 1)
            return data
        except (KeyError, ValueError, IndexError, PDB.PDBExceptions.PDBConstructionException) as exc:
            raise ValueError(f'Invalid 100K entry {name!r} in {path}: {exc}') from exc

    @staticmethod
    def _read_atom14(chain):
        coords = chain['atom14_gt_positions'][:, 1, :]
        aatype = chain['aatype'][:]
        if coords.shape != (len(aatype), 3) or aatype.ndim != 1:
            raise ValueError('atom14 coordinates and amino-acid types have inconsistent shapes')
        if 'atom14_gt_exists' in chain:
            exists = chain['atom14_gt_exists'][:, 1].astype(bool)
            coords, aatype = coords[exists], aatype[exists]
        return coords, ''.join(restypes[i] if 0 <= i < len(restypes) else 'X' for i in aatype)

    @staticmethod
    def _read_pdb_chain(chain, max_residues=None):
        residues = [residue for residue in list(chain)[:max_residues] if 'CA' in residue]
        coords = np.array([residue['CA'].coord for residue in residues]).reshape(-1, 3)
        sequence = ''.join(seq1(residue.resname, custom_map={'MSE': 'M'}) for residue in residues)
        return coords, sequence

    collate_fn = staticmethod(PDB_Dataset.collate_fn)
