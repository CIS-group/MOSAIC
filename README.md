# MOSAIC

**MOSAIC** is a Python-based tool for **codon harmonization** using the **%MinMax profile**.  
It optimizes a coding sequence for a target organism while preserving the amino acid sequence and matching the local translation pattern of a source organism.

The optimization is performed via a **Monte Carlo-based Simulated Annealing for Linked Codons (MOSAIC)** over synonymous codons.

---

## Features

- %MinMax profile calculation using sliding windows
- Initialization via rank-preserving codon mapping between source and target organisms
- Codon harmonization via simulated annealing
- Multiple cooling schedules (linear, exponential, logarithmic)
- Visualization of %MinMax profiles before and after harmonization

---

## Method Overview

1. **Tokenization**
   - Input DNA sequence is split into codons
   - Codons are translated into amino acids using the standard genetic code

2. **%MinMax Calculation**
   - Local %MinMax values are computed from codon usage frequencies
   - Values are normalized using synonymous codon minima and maxima

3. **Initialization**
   - Each source codon is mapped to a synonymous target codon
   - Codon usage rank is preserved within each amino acid

4. **Harmonization**
   - Random synonymous mutations are proposed
   - Mutations are accepted based on simulated annealing
   - Objective: minimize the absolute difference between source and target %MinMax profiles

---

## Input

- Coding DNA sequence (`.txt`)
- Codon usage tables for:
  - Source organism
  - Target organism

All file paths and hyperparameters are managed using **Hydra configuration**.

---

## Output

- `harmonized_seq.txt` — harmonized codon sequence
- `input_minmax.png` — %MinMax profile of the input sequence
- `harmonized_minmax.png` — %MinMax profile after harmonization

Outputs are saved in the Hydra-generated run directory.

---

## Dependencies

- Python ≥ 3.9
- NumPy
- Pandas
- Hydra / OmegaConf
- Matplotlib
- tqdm

---

## Notes

- Stop codons are explicitly handled
- Unknown or unsupported codons are mapped to `X`
- Large biological datasets should be managed outside the Git repository
