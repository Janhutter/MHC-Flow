#!/usr/bin/env python

from argparse import ArgumentParser
import os
from glob import glob
import subprocess
from uuid import uuid4
import tempfile
import re

from Bio.PDB.Structure import Structure
from Bio.PDB.Model import Model
from Bio.PDB.Chain import Chain
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.PDBIO import PDBIO


tmp_dir = tempfile.gettempdir()

pdb_parser = PDBParser()

rmsd_pattern = re.compile(r" RMSD *= *(\d*\.\d+),")


arg_parser = ArgumentParser(description="compares chains 'M' of all input pdb files against each other by TM-align and outputs the RMSD values to a table")
arg_parser.add_argument("pdb_directory", help="directory containing pdb files to be compared")
arg_parser.add_argument("output_csv", help="where rmsd values will go")


def separate_chain(path: str, chain_id: str) -> str:

    pdb = pdb_parser.get_structure(path, path)
    model = list(pdb.get_models())[0]

    output_structure = Structure("o")
    output_model = Model(1)
    output_structure.add(output_model)
    output_chain = Chain("M")
    output_model.add(output_chain)
    for chain in model.get_chains():
        if chain.id == chain_id:
            for residue in chain.get_residues():
                n = residue.get_id()[1]

                # take only the G-domain
                if n >= 2 and n <= 180:
                    output_chain.add(residue)

    tmp_path = os.path.join(tmp_dir, uuid4().hex + ".pdb")

    io = PDBIO()
    io.set_structure(output_structure)
    io.save(tmp_path)

    return tmp_path


if __name__ == "__main__":

    args = arg_parser.parse_args()

    pdbids = []
    chain_paths = {}
    for path in glob(os.path.join(args.pdb_directory, "????.pdb")):

        pdbid = os.path.splitext(os.path.basename(path))[0]

        pdbids.append(pdbid)
        chain_paths[pdbid] = separate_chain(path, "M")

    try:
        with open(args.output_csv, "wt") as output_file:
            output_file.write("pdbid1,pdbid2,rmsd(Å)\n")

        for index1, pdbid1 in enumerate(pdbids):

            pdb1_path = chain_paths[pdbid1]

            for pdbid2 in pdbids[(index1 + 1):]:

                pdb2_path = chain_paths[pdbid2]

                r = subprocess.run(["TMalign", pdb1_path, pdb2_path], check=True, capture_output=True)

                text = r.stdout.decode("utf_8")

                m = rmsd_pattern.search(text)

                if m is None:
                    raise Exception(text)

                rmsd = float(m.group(1))

                with open(args.output_csv, "at") as output_file:

                    output_file.write(f"{pdbid1},{pdbid2},{rmsd:.3f}\n")
    finally:
        for path in chain_paths.values():
            os.remove(path)
