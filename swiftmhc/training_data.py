"""SwiftMHC inputs from the two benchmark split layouts."""

from io import StringIO
from pathlib import Path

import h5py
import torch
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1
from torch.utils.data import Dataset

from dataset_100k_xray import PDB_Dataset_Mixed
from .reference.dataset import ProteinLoopDataset
from .reference.preprocess import _read_mask_data, _read_residue_data_from_structure


class SwiftMHCTrainingDataset(Dataset):
    def __init__(self, dataset, data_dir, split, fold, model_config):
        root = Path(data_dir)
        self.name = split
        self.options = dict(
            device=torch.device('cpu'),
            float_dtype=torch.float32,
            peptide_maxlen=model_config.peptide_maxlen,
            protein_maxlen=model_config.protein_maxlen,
        )
        self.sources = []
        self.native = {}
        self.read_raw_pdb = dataset == 'pmhc_100K_xray'
        if self.read_raw_pdb:
            release = PDB_Dataset_Mixed(root, split)
            self.sources = [(path, name, None) for name, path in release.entry_sources.items()]
            for path in set(release.entry_sources.values()):
                self.native[path] = ProteinLoopDataset(path, entry_names=[], **self.options)
            masks = Path(__file__).parent / 'reference' / 'masks'
            self.reference = _read_mask_data(masks / 'HLA-A0201-GDOMAIN.mask')
            self.groove = {number for _, number, _ in _read_mask_data(masks / 'HLA-A0201-CROSS.mask')}
            self.aligner = PairwiseAligner()
            self.aligner.substitution_matrix = substitution_matrices.load('BLOSUM62')
            self.aligner.open_gap_score = -10
            self.aligner.extend_gap_score = -0.5
        elif dataset == 'pmhc_8K_xray':
            if not 0 <= fold <= 9:
                raise ValueError('SwiftMHC 8K fold must be between 0 and 9')
            files = (
                [(f'BA_cluster{fold}.hdf5', True), (f'xray_cluster{fold}.hdf5', False)]
                if split == 'test' else [(f'{split}_fold{fold}.hdf5', True)]
            )
            for filename, affinity in files:
                path = root / filename
                reader = ProteinLoopDataset(path, **self.options)
                self.native[path] = reader
                self.sources.extend((path, name, affinity) for name in reader.entry_names)
        else:
            raise ValueError(f'Unknown SwiftMHC dataset {dataset!r}')
        if not self.sources:
            raise ValueError(f'Empty SwiftMHC {split} split in {root}')

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, index):
        path, name, has_affinity = self.sources[index]
        reader = self.native[path]
        try:
            if self.read_raw_pdb:
                with h5py.File(path, 'r') as handle:
                    entry = handle[name]
                    pdb = entry.asstr()[()] if isinstance(entry, h5py.Dataset) else None
                if pdb is not None:
                    data = reader.encode_structural_data(self._convert_pdb(name, pdb), name, True)
                    data['ids'] = name
                    data['class'] = torch.tensor(1)
                    has_affinity = False
                else:
                    data = reader.get_entry(name)
                    has_affinity = 'affinity' in data
            else:
                data = reader.get_entry(name)
                has_affinity = has_affinity and 'affinity' in data
            data['affinity_valid'] = torch.tensor(has_affinity)
            for key, default in [('affinity', 0.0), ('affinity_lt', False), ('affinity_gt', False)]:
                data.setdefault(key, torch.tensor(default))
            return data
        except (ValueError, KeyError, RuntimeError) as exc:
            raise ValueError(f'Cannot load SwiftMHC sample {name} from {path}: {exc}') from exc

    def _convert_pdb(self, name, pdb):
        model = PDBParser(QUIET=True).get_structure(name, StringIO(pdb))[0]
        peptide = [residue for residue in model['P'] if is_aa(residue)]
        receptor = [residue for residue in model['M'] if is_aa(residue)]
        if len(peptide) < 3 or len(receptor) < 3:
            raise ValueError('Expected peptide chain P and receptor chain M with at least three residues')

        receptor_sequence = ''.join(seq1(r.resname, custom_map={'MSE': 'M'}) for r in receptor)
        reference_sequence = ''.join(aa.one_letter_code for _, _, aa in self.reference)
        alignment = next(iter(self.aligner.align(reference_sequence, receptor_sequence)))
        cross_mask = torch.zeros(len(receptor), dtype=torch.bool)
        reference_blocks, receptor_blocks = alignment.aligned
        for (ref_start, ref_end), (receptor_start, receptor_end) in zip(reference_blocks, receptor_blocks):
            cross_mask[receptor_start:receptor_end] = torch.tensor([
                number in self.groove for _, number, _ in self.reference[ref_start:ref_end]
            ])

        cpu = torch.device('cpu')
        protein_data = _read_residue_data_from_structure(receptor, cpu)
        peptide_data = _read_residue_data_from_structure(peptide, cpu)
        protein_data['self_residues_mask'] = protein_data['backbone_rigid_mask'].bool()
        protein_data['cross_residues_mask'] = cross_mask & protein_data['self_residues_mask']
        peptide_data['self_residues_mask'] = torch.ones(len(peptide), dtype=torch.bool)
        peptide_data['cross_residues_mask'] = peptide_data['backbone_rigid_mask'].bool()
        if not protein_data['cross_residues_mask'].any() or not peptide_data['cross_residues_mask'].any():
            raise ValueError('Structure has no valid backbone frames in the peptide or aligned groove')
        protein_data['proximities'] = receptor_proximities(protein_data)
        return {
            chain: {key: value.numpy() for key, value in data.items()}
            for chain, data in [('protein', protein_data), ('peptide', peptide_data)]
        }

    collate = staticmethod(ProteinLoopDataset.collate)


def receptor_proximities(protein):
    """Minimum heavy-atom distance mapped to SwiftMHC's proximity features."""
    atoms = protein['atom14_gt_positions']
    exists = protein['atom14_gt_exists'].bool()
    length, atom_count, _ = atoms.shape
    distances = torch.cdist(atoms.flatten(0, 1), atoms.flatten(0, 1))
    valid = exists.flatten()
    distances.masked_fill_(~(valid[:, None] & valid[None, :]), torch.inf)
    minimum = distances.reshape(length, atom_count, length, atom_count).amin(dim=(1, 3))
    return (1 + minimum).reciprocal().unsqueeze(-1)
