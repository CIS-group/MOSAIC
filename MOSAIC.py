import hydra
from hydra.utils import get_original_cwd
from hydra.core.hydra_config import HydraConfig
import numpy as np
import pandas as pd
import re
from pathlib import Path
from omegaconf import DictConfig
from tqdm import tqdm
import matplotlib.pyplot as plt


class MOSAIC():

    AMINO_ACIDS = [
        'A', 'C', 'D', 'E', 'F', 
        'G', 'H', 'I', 'K', 'L', 
        'M', 'N', 'P', 'Q', 'R', 
        'S', 'T', 'V', 'W', 'Y', 
        '*', 'X'] # * for stop codon
    CODONS = [f'{a}{b}{c}' for a in ['A', 'C', 'G', 'T'] for b in ['A', 'C', 'G', 'T'] for c in ['A', 'C', 'G', 'T']]
    CODON_TO_AMINO_ACID = {
        'TTT': 'F', 'TTC': 'F',
        'TTA': 'L', 'TTG': 'L',
        'CTT': 'L', 'CTC': 'L', 'CTA': 'L', 'CTG': 'L',
        'ATT': 'I', 'ATC': 'I', 'ATA': 'I',
        'ATG': 'M',
        'GTT': 'V', 'GTC': 'V', 'GTA': 'V', 'GTG': 'V',
        'TCT': 'S', 'TCC': 'S', 'TCA': 'S', 'TCG': 'S',
        'CCT': 'P', 'CCC': 'P', 'CCA': 'P', 'CCG': 'P',
        'ACT': 'T', 'ACC': 'T', 'ACA': 'T', 'ACG': 'T',
        'GCT': 'A', 'GCC': 'A', 'GCA': 'A', 'GCG': 'A',
        'TAT': 'Y', 'TAC': 'Y',
        'TAA': '*', 'TAG': '*',
        'CAT': 'H', 'CAC': 'H',
        'CAA': 'Q', 'CAG': 'Q',
        'AAT': 'N', 'AAC': 'N',
        'AAA': 'K', 'AAG': 'K',
        'GAT': 'D', 'GAC': 'D',
        'GAA': 'E', 'GAG': 'E',
        'TGT': 'C', 'TGC': 'C',
        'TGA': '*',
        'TGG': 'W',
        'CGT': 'R', 'CGC': 'R', 'CGA': 'R', 'CGG': 'R',
        'AGT': 'S', 'AGC': 'S',
        'AGA': 'R', 'AGG': 'R',
        'GGT': 'G', 'GGC': 'G', 'GGA': 'G', 'GGG': 'G',
    }
    AMINO_ACID_TO_CODON = {'X': []}
    for codon, aa in CODON_TO_AMINO_ACID.items():
        if aa not in AMINO_ACID_TO_CODON:
            AMINO_ACID_TO_CODON[aa] = []
        AMINO_ACID_TO_CODON[aa].append(codon)
    

    def __init__(self, cfg: DictConfig=None):
        self.cfg = cfg

    def tokenize(self, seq: str, type: str) -> list:
        if type == 'amino_acid':
            return list(seq) + ['*']
        elif type == 'codon':
            return [seq[i:i+3] for i in range(0, len(seq), 3)]
        else:
            raise ValueError(f"Invalid type: {type}")
    
    def calculate_minmax(self, codon_seq: str | list, codon_usage_table: dict, window_size: int=10) -> np.ndarray:
        if isinstance(codon_seq, str):
            codon_seq = self.tokenize(codon_seq, 'codon')
        amino_acid_seq = self._translate(codon_seq)

        n = len(codon_seq)
        if window_size <= 0:
            raise ValueError("window_size must be positive.")
        if n < window_size:
            return np.zeros(n, dtype=float)
        
        try:
            arr_codon_freq = np.array([codon_usage_table[c] for c in codon_seq], dtype=float)
        except KeyError as e:
            raise KeyError(f"Codon {e} not found in codon_usage_table") from e

        dict_max_freq, dict_min_freq, dict_avg_freq = {}, {}, {}
        for aa in self.AMINO_ACIDS:
            syn = self.AMINO_ACID_TO_CODON[aa]
            if not syn:
                dict_max_freq[aa] = 0.0
                dict_min_freq[aa] = 0.0
                dict_avg_freq[aa] = 0.0
                continue
            vals = [codon_usage_table[c] for c in syn]
            dict_max_freq[aa] = float(max(vals))
            dict_min_freq[aa] = float(min(vals))
            dict_avg_freq[aa] = float(sum(vals) / len(vals))
        
        try:
            arr_max_freq = np.array([dict_max_freq[aa] for aa in amino_acid_seq], dtype=float)
            arr_min_freq = np.array([dict_min_freq[aa] for aa in amino_acid_seq], dtype=float)
            arr_avg_freq = np.array([dict_avg_freq[aa] for aa in amino_acid_seq], dtype=float)
        except KeyError as e:
            raise KeyError(f"Amino acid {e} not supported in dict_*_freq (stop/unknown?)") from e

        sum_freq = self._sliding_sum(arr_codon_freq, window_size)
        sum_avg  = self._sliding_sum(arr_avg_freq,   window_size)
        sum_max  = self._sliding_sum(arr_max_freq,   window_size)
        sum_min  = self._sliding_sum(arr_min_freq,   window_size)

        diff = sum_freq - sum_avg
        den_pos = sum_max - sum_avg
        den_neg = sum_avg - sum_min

        out = np.zeros_like(diff, dtype=float)
        pos = diff >= 0

        out[pos]  = np.where(den_pos[pos] == 0, 0.0, diff[pos] / den_pos[pos] * 100.0)
        out[~pos] = np.where(den_neg[~pos] == 0, 0.0, diff[~pos] / den_neg[~pos] * 100.0)
        
        left = window_size // 2
        right = n - (out.size + left)
        
        return np.pad(out, (left, right), mode="constant", constant_values=0.0)
    
    def initialize(self, codon_seq: str | list, source_codon_usage_table: dict, target_codon_usage_table: dict) -> list:
        if isinstance(codon_seq, str):
            codon_seq = self.tokenize(codon_seq, 'codon')
        mapping_table = self._mapping_table(source_codon_usage_table, target_codon_usage_table)
        seq_initialized = []
        for codon in codon_seq:
            if codon in mapping_table:
                seq_initialized.append(mapping_table[codon])
            else:
                seq_initialized.append('X')
        return seq_initialized
    
    def harmonize(self, codon_seq: str | list, source_codon_usage_table: dict, target_codon_usage_table: dict, window_size: int=10) -> list:
        if isinstance(codon_seq, str):
            codon_seq = self.tokenize(codon_seq, 'codon')
        seq_initialized = self.initialize(codon_seq, source_codon_usage_table, target_codon_usage_table)
        
        mm_original = self.calculate_minmax(codon_seq, source_codon_usage_table, window_size)
        mm_0 = self.calculate_minmax(seq_initialized, target_codon_usage_table, window_size)
        loss_0 = self.mm_loss(mm_original, mm_0)

        seq_t = seq_initialized.copy()
        loss_t = loss_0
        count_accepted = 0
        count_rejected = 0
        for i in tqdm(range(self.cfg.max_iterations), desc='Harmonizing sequence...'):
            seq_new = self._mutate(seq_t)
            mm_new = self.calculate_minmax(seq_new, target_codon_usage_table, window_size)
            loss_new = self.mm_loss(mm_original, mm_new)
            
            temp_t = self._cooling_schedule(self.cfg.cooling_strategy, self.cfg.init_temp, i, self.cfg.max_iterations)
            acceptance = np.exp((loss_t-loss_new)/temp_t)

            if loss_new < loss_t or min(1, acceptance) > np.random.rand():
                seq_t = seq_new
                loss_t = loss_new
                count_accepted += 1
            else:
                count_rejected += 1
                continue
        codon_seq_harmonized = seq_t
        
        print(f"Accepted: {count_accepted} / {self.cfg.max_iterations}")
        print(f"Rejected: {count_rejected} / {self.cfg.max_iterations}")

        return codon_seq_harmonized

    def mm_loss(self, mm1: np.ndarray, mm2: np.ndarray) -> float:
        return np.sum(np.abs(mm1 - mm2))

    def _translate(self, codon_seq: list) -> list:
        amino_acid_seq = []
        for codon in codon_seq:
            amino_acid_seq.append(self.CODON_TO_AMINO_ACID.get(codon, 'X'))
        return amino_acid_seq

    def _sliding_sum(self, x: np.ndarray, w: int) -> np.ndarray:
        cs = np.cumsum(x, dtype=float)
        cs = np.concatenate(([0.0], cs))
        return cs[w:] - cs[:-w]
    
    def _mapping_table(self, source_codon_usage_table: dict, target_codon_usage_table: dict) -> dict:
        mapping_table = {}
        for amino_acid in self.AMINO_ACIDS:
            synonymous_codons = self.AMINO_ACID_TO_CODON[amino_acid].copy()
            source_codons_sorted = sorted(synonymous_codons, key=lambda x: source_codon_usage_table[x], reverse=True)
            target_codons_sorted = sorted(synonymous_codons, key=lambda x: target_codon_usage_table[x], reverse=True)
            for source_codon, target_codon in zip(source_codons_sorted, target_codons_sorted):
                mapping_table[source_codon] = target_codon
            
        return mapping_table

    def _mutate(self, seq: list) -> list:
        pos = np.random.randint(0, len(seq))
        amino_acid_seq = self._translate(seq)
        synonymous_codons = self.AMINO_ACID_TO_CODON[amino_acid_seq[pos]]
        new_codon = np.random.choice(synonymous_codons)
        new_seq = seq.copy()
        new_seq[pos] = new_codon
        return new_seq

    def _cooling_schedule(self, cooling_strategy: str, init_temp: float, iteration: int, max_iterations: int) -> float:
        if cooling_strategy == 'linear':
            return init_temp * (1 - iteration / max_iterations + 1e-6)
        elif cooling_strategy == 'exponential':
            return init_temp * np.exp(-iteration / max_iterations + 1e-6)
        elif cooling_strategy == 'logarithmic':
            return init_temp * np.log(1 + iteration / max_iterations + 1e-6)
        else:
            raise ValueError(f"Invalid cooling strategy: {cooling_strategy}")
        

@hydra.main(version_base="1.1", config_path=".", config_name="config")
def main(cfg: DictConfig):
    project_root = Path(get_original_cwd())
    out_dir = Path(HydraConfig.get().runtime.output_dir)

    input_seq_path = project_root / cfg.input_seq_path
    source_codon_usage_file = project_root / cfg.source_codon_usage_file
    target_codon_usage_file = project_root / cfg.target_codon_usage_file

    # load data
    with open(input_seq_path, 'r') as f:
        input_seq = f.read().strip()
    source_codon_usage_table = load_codon_usage_table(source_codon_usage_file)
    target_codon_usage_table = load_codon_usage_table(target_codon_usage_file)

    mosaic = MOSAIC(cfg)

    input_seq = mosaic.tokenize(input_seq, 'codon')
    harmonized_seq = mosaic.harmonize(input_seq, source_codon_usage_table, target_codon_usage_table)

    # save harmonized sequence to txt
    with open(out_dir / "harmonized_seq.txt", 'w') as f:
        f.write(''.join(harmonized_seq))
    print(f"Harmonized sequence saved.")

    visualize_minmax(mosaic.calculate_minmax(harmonized_seq, target_codon_usage_table), out_dir / "harmonized_minmax.png")
    visualize_minmax(mosaic.calculate_minmax(input_seq, source_codon_usage_table), out_dir / "input_minmax.png")


def load_codon_usage_table(codon_usage_file: str | Path) -> dict:
    df = pd.read_csv(codon_usage_file, header=None, dtype=str)
    flat = df.values.flatten()

    codon_pattern = re.compile(r'^[ATGC]{3}$')
    codon_freq = {}

    i = 0
    while i < len(flat) - 1:
        cell = flat[i]
        if isinstance(cell, str):
            cell = cell.strip()
        if isinstance(cell, str) and codon_pattern.match(cell):
            raw_freq = flat[i + 1]
            try:
                freq = float(str(raw_freq).replace('?', ''))
                codon_freq[cell] = freq
            except (ValueError, TypeError):
                pass
            i += 2
        else:
            i += 1

    return codon_freq

def visualize_minmax(mm: np.ndarray, save_path: str | Path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    mm_to_inch = 1/25.4
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['figure.figsize'] = (145*mm_to_inch, 110*mm_to_inch)
    
    fig, ax1 = plt.subplots(layout='constrained')
    ax1.set_xlabel('Codon Position', weight='bold', fontsize=12)
    ax1.set_ylabel('%MinMax', color='black', weight='bold', fontsize=12)
    ax1.set_ylim(-100, 100)
    plt.plot(mm, color='#000000')
    plt.hlines(0, 0, len(mm), colors='black', linestyles=':')
    plt.xticks(range(0, len(mm), 20))
    plt.yticks(range(-100, 101, 20))
    plt.savefig(save_path, dpi=300)
    plt.close()

if __name__ == "__main__":
    main()