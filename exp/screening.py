import numpy as np
import pandas as pd
import re
import os
from Bio import SeqIO
from MOSAIC.MOSAIC import MOSAIC, load_codon_usage_table
from tqdm import tqdm


def extract_cds():
    df_cds = pd.read_csv('MOSAIC/exp/data_screening/T2T-CHM13_cds.tsv', sep='\t')

    lst_cds_gene_id = df_cds['Gene ID'].tolist()
    lst_cds_gene_accession = df_cds['Protein accession'].tolist()

    set_cds_gene_id = set(lst_cds_gene_id)
    set_cds_gene_accession = set(lst_cds_gene_accession)

    set_cds_gene_accession.discard('XP_047303124.1')
    set_cds_gene_accession.discard('XP_047303139.1')

    count_total = 0
    count_exp = 0
    lst_gene_id = []
    lst_accession = []

    with open('MOSAIC/exp/data_screening/cds_exp.txt', 'w') as f:
        for seq_record in SeqIO.parse(open('MOSAIC/exp/data_screening/cds_from_genomic.fna', 'r'), 'fasta'):
            seq, desc = str(seq_record.seq), str(seq_record.description)
            match_gene = re.search(r"GeneID:(\d+)", desc)
            match_protein = re.search(r"protein_id=([\w\.]+)", desc)
            if match_gene:
                gene_id = int(match_gene.group(1))
            if match_protein:
                accession = match_protein.group(1)
            if gene_id in set_cds_gene_id and accession in set_cds_gene_accession:
                if gene_id in lst_gene_id:
                    continue
                f.write(f"{seq}\n")
                count_exp += 1
                lst_gene_id.append(gene_id)
                lst_accession.append(accession)
            count_total += 1

    print(f"Extracted CDS: {count_exp} / {count_total}")


def screening_cds(cds_file: str):
    with open(cds_file, 'r') as f:
        lst_cds = f.readlines()
    lst_cds = [cds.strip() for cds in lst_cds]

    mosaic = MOSAIC()
    source_codon_usage_table = load_codon_usage_table('MOSAIC/data/codon_usage_9606_human.csv')
    target_codon_usage_table = load_codon_usage_table('MOSAIC/data/codon_usage_511145_ecoli.csv')

    count_total = 0
    count_under_initialized = 0
    count_skipped = 0
    for seq in tqdm(lst_cds, desc='Screening CDS'):
        count_total += 1
        if len(seq) < 30 or len(seq) % 3 != 0:
            count_skipped += 1
            continue
            
        seq_initialized = mosaic.initialize(seq, source_codon_usage_table, target_codon_usage_table)
        mm_seq = mosaic.calculate_minmax(seq, source_codon_usage_table, window_size=10)
        mm_initialized = mosaic.calculate_minmax(seq_initialized, target_codon_usage_table, window_size=10)
        
        if np.sum(mm_initialized - mm_seq) < 0:
            count_under_initialized += 1

    print(f"Skipped: {count_skipped} / {count_total}")
    print(f"Under initialized: {count_under_initialized} / {count_total}")


if __name__ == "__main__":
    if not os.path.exists('MOSAIC/exp/data_screening/cds_exp.txt'):
        extract_cds()
    screening_cds('MOSAIC/exp/data_screening/cds_exp.txt')
