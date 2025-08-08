import os
import argparse
import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.PDB.PDBParser import PDBParser

def load_pdb(pdbfile):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(os.path.basename(pdbfile).split('.')[0], pdbfile)
    residues = [r for r in structure.get_residues()]

    records = SeqIO.parse(pdbfile, 'pdb-atom')
    seqs = [str(r.seq) for r in records]

    distances = np.empty((len(residues), len(residues)))
    for x in range(len(residues)):
        for y in range(len(residues)):
            one = residues[x]["CA"].get_coord()
            two = residues[y]["CA"].get_coord()
            distances[x, y] = np.linalg.norm(one - two)

    return distances, seqs[0]

def load_cmap(pdbfile, cmap_thresh):
    D, seq = load_pdb(pdbfile)
    A = np.zeros(D.shape, dtype=np.float32)
    A[D < cmap_thresh] = 1
    return A, seq

def read_files(folder_path, label, cmap_thresh):
    data = []
    for filename in os.listdir(folder_path):
        if not filename.lower().endswith(".pdb"):
            continue
        file_path = os.path.join(folder_path, filename)
        try:
            A, seq = load_cmap(file_path, cmap_thresh)
            A_str = str(A.tolist())
            pdb_entry = {
                'filename': filename,
                'A': A_str,
                'seq': seq,
                'label': label
            }
            data.append(pdb_entry)
        except Exception as e:
            print(f"Warning: failed to process {filename}: {e}")
    return data

def main():
    parser = argparse.ArgumentParser(description="Process PDB files into CSV with contact maps and sequences")
    parser.add_argument("--positive_folder", required=True, help="Folder path for positive PDB files")
    parser.add_argument("--negative_folder", required=True, help="Folder path for negative PDB files")
    parser.add_argument("--output_csv", default="./scaffold_non-LLPS.csv", help="Output CSV file path")
    parser.add_argument("--cmap_thresh", type=float, default=10.0, help="Contact map distance threshold (angstrom)")
    args = parser.parse_args()

    print("Processing positive samples...")
    positive_data = read_files(args.positive_folder, 1, args.cmap_thresh)
    print(f"Processed {len(positive_data)} positive PDB files.")

    print("Processing negative samples...")
    negative_data = read_files(args.negative_folder, 0, args.cmap_thresh)
    print(f"Processed {len(negative_data)} negative PDB files.")

    combined_data = positive_data + negative_data
    df = pd.DataFrame(combined_data)
    df.to_csv(args.output_csv, index=False)
    print(f"Data saved to {args.output_csv}")

if __name__ == "__main__":
    main()
