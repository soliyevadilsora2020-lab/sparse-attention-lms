# Sparse attention for long LMS activity sequences

Code and result files for the article

> D. A. Soliyeva, A. A. Soliyev. *Sparse attention for long activity sequences of a learning management system in early identification of low-performing students.* Submitted to the Scientific and Technical Journal of Information Technologies, Mechanics and Optics.

The repository contains a heterogeneous Transformer in which the static features of a student (and a classification token) are global tokens, while activity tokens attend only to three neighbouring blocks (global–local sparse attention), and an identical model with full attention.

## Contents

| File | Purpose |
|---|---|
| `src/models.py` | Heterogeneous Transformer; `FullAttention` and `SparseAttention` (global + block band) |
| `src/test_equiv.py` | Correctness checks of the sparse attention implementation |
| `src/data.py` | Documented generator of the synthetic cohort (3000 students, 448 three-hour steps) |
| `src/bench_memory.py` | Memory and time of one training step, sequence lengths 256–4096 |
| `src/train_eval.py` | Quality on synthetic data: full / sparse (blocks 16, 32, 64) / baselines, seeds 1–5 |
| `src/oulad_prep.py` | Preparation of OULAD module BBB (2013J, 2014J) for prediction at day 56 |
| `src/oulad_eval.py` | Quality on OULAD: 5-fold cross-validation and 2013J → 2014J temporal check |
| `src/oulad_summary.py` | Means, standard deviations and paired t-tests for the OULAD results |
| `src/make_figs.py` | Figure 1 and the summary of synthetic results |
| `src/synthetic_stats.py` | Welch and paired t-tests, full vs sparse (block 32), synthetic data |
| `src/bench_oom_check.py` | Re-check at 4096 steps: records that the full-attention process is killed for lack of memory |
| `results/` | All result files used for the numbers in the article (see below) |

### Result files

| File | Numbers in the article |
|---|---|
| `results_memory.json` | Table 1, Fig. 1 (memory and time; the full model at 4096 steps has no entry because its process was killed) |
| `bench_4096_oom_check.json` | Independent re-check at 4096 steps: exit code −9 (killed, out of memory) for full attention; the sparse model completed. Peak memory differs slightly between runs (555 MB here, 615 MB in Table 1) |
| `results_*.jsonl`, `summary.json` | Table 2 (synthetic data, five seeds per variant) |
| `synthetic_stats.json` | Welch's t-test, p = 0.064 |
| `test_equiv_output.txt` | Correctness checks of sparse attention (maximum difference 6·10⁻⁸) |
| `oulad_prep_output.txt` | OULAD sample: 4529 enrolments, 994 excluded, 3535 kept, 1311 positives |
| `oulad_*.jsonl`, `oulad_summary.json` | Table 3 (OULAD, cross-validation and 2013J → 2014J, paired t-tests) |
| `fig1.jpg` | Figure 1 |

## Reproduce

```bash
pip install -r requirements.txt
cd src
python test_equiv.py                    # correctness of sparse attention
python bench_memory.py                  # -> results_memory.json
for v in baselines full sparse16 sparse32 sparse64; do python train_eval.py $v; done
python make_figs.py                     # -> fig1.jpg, summary.json
```

### OULAD (real data)

The Open University Learning Analytics Dataset is **not redistributed here**. Download `anonymisedData.zip` from the original source (Kuzilek, Hlosta, Zdrahal, *Scientific Data* 4:170171, 2017, doi:10.1038/sdata.2017.171; licence CC BY 4.0): https://analyse.kmi.open.ac.uk/open_dataset. Place `studentInfo.csv`, `studentRegistration.csv`, `studentVle.csv` (or `studentVle.csv.gz`) and `vle.csv`, filtered to module `BBB`, in `src/oulad/`, then:

For the reported numbers, the unmodified files of module BBB (presentations 2013J and 2014J) were taken from the public teaching extract https://github.com/HakeoungLee/edis8100-datasets (folder `oulad-bbb`), which redistributes the original OULAD files for this module without changes.

```bash
python oulad_prep.py oulad              # -> oulad_bbb.npz
python oulad_eval.py baselines cv; python oulad_eval.py full cv; python oulad_eval.py sparse7 cv
python oulad_eval.py baselines temporal; python oulad_eval.py full temporal; python oulad_eval.py sparse7 temporal
python oulad_summary.py               # -> oulad_summary.json
```

## Environment used for the reported numbers

Virtual machine with 2 CPU cores and 8 GB of memory; Python 3, PyTorch 2.15, scikit-learn 1.9.1, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, Matplotlib 3.11.2. Both attention variants use explicit matrix products (no fused kernels).

## Use of AI

The code was written with the help of the AI assistant Claude (Anthropic); see the section "Declaration on the use of AI" in the article.

## Licence

Code: MIT (see `LICENSE`). OULAD remains under its own licence (CC BY 4.0).
