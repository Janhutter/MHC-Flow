"""Smoke-check the 100K split files and batched C-alpha dataset format."""

import argparse

from torch.utils.data import DataLoader

from dataset_100k_xray import PDB_Dataset_Mixed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', help='Extracted MHC-Diff 100K dataset directory')
    args = parser.parse_args()

    seen = set()
    for split in ('train', 'valid', 'test'):
        dataset = PDB_Dataset_Mixed(args.data_dir, split=split)
        overlap = seen.intersection(dataset.pdb_names)
        if overlap:
            raise ValueError(f'{split} has {len(overlap)} sample IDs already seen in another split')
        seen.update(dataset.pdb_names)

        loader = DataLoader(dataset, batch_size=4, collate_fn=dataset.collate_fn)
        batch = next(iter(loader))
        print(f'{split}: {len(dataset):,} structures, first batch {batch["graph_name"]}')


if __name__ == '__main__':
    main()
