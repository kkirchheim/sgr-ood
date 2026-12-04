<div align="center">

# Neuro-Symbolic Out-of-Distribution Detection<br>via Scene Graph Reasoning

**Konstantin Kirchheim<sup>1,2</sup> &nbsp;·&nbsp; Krzysztof Czarnecki<sup>2</sup> &nbsp;·&nbsp; Frank Ortmeier<sup>1</sup>**

<sup>1</sup>Otto von Guericke University Magdeburg &nbsp;&nbsp; <sup>2</sup>University of Waterloo

<!-- TODO: replace XXXX.XXXXX with the arXiv ID once the preprint is out -->
[![arXiv](https://img.shields.io/badge/arXiv-pending-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/XXXX.XXXXX)
[![WACV 2027](https://img.shields.io/badge/WACV-2027-1f4e79.svg)](#citation)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5-ee4c2c.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hydra](https://img.shields.io/badge/config-Hydra-89b8cd.svg)](https://hydra.cc/)
[![pytorch-ood](https://img.shields.io/badge/built%20with-pytorch--ood-orange.svg)](https://github.com/kkirchheim/pytorch-ood)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<img src="assets/overview.png" alt="SGR overview: Grounding DINO detects objects, unary and binary classifiers turn them into a scene graph, and a Markov Logic Network scores the graph against weighted first-order constraints" width="100%">

</div>

## What is this?

A neural network will happily classify an image it has never seen anything like. **Scene Graph
Reasoning (SGR)** flags such out-of-distribution (OOD) inputs by checking whether the *structure*
of an image makes sense, and it can tell you *why* it does not.

1. **Perceive.** An open-vocabulary detector (Grounding DINO) finds the objects you prompt for
   ("eye", "mouth", "nose", …), and simple classifiers describe them (size, position) and their
   relations (above, inside, …). The result is a small scene graph.
2. **Reason.** A Markov Logic Network scores the graph against weighted first-order rules, e.g.
   *"there is a nose above a mouth"*. Images that violate the rules a normal image satisfies get a
   high OOD score, and the violated rules are the explanation.
3. **Learn the rules.** Instead of writing rules by hand, an evolutionary search proposes them with
   an LLM (Qwen3-8B) and keeps the knowledge bases that separate normal from anomalous data best
   with the fewest rules.

No concept detector is trained on the evaluation data. SGR works best on structurally regular
domains (faces, birds, object categories) and combines well with neural detectors such as ViM.

## Setup

```bash
git clone https://github.com/kkirchheim/sgr-ood.git && cd sgr-ood
conda create -n sgr python=3.12 && conda activate sgr
pip install -r requirements.txt
```

The rule search additionally needs **MPI** (e.g. `conda install -c conda-forge openmpi` or your
system's OpenMPI) and, for the LLM sampler, an OpenAI-compatible server. We used vLLM in its own
environment:

```bash
pip install vllm   # separate env recommended
vllm serve Qwen/Qwen3-8B --host 127.0.0.1 --port 8003 --max-model-len 8192
```

Tell the code where data, models and scene graphs live:

```bash
export SGR_DATA=/path/to/data   # datasets/, <dataset>/models/, <dataset>/predictions/
```

Datasets are downloaded automatically into `$SGR_DATA/datasets/`, except RIVAL10, which goes
into `$SGR_DATA/datasets/RIVAL10/` by hand.

## Usage

Each dataset (`rival10`, `cub200`, `celeb-a`, `coco`) has its own folder with the same entry
points and a Hydra config in `<dataset>/config/`. Any config value can be overridden on the
command line (`python test.py max_objects=10`).

### 1. Build the scene graphs

```bash
cd rival10
python train.py        # classifier + its features on every ID/OOD set (for the neural baselines)
python extract.py      # Grounding DINO detections
python preprocess.py   # detections → scene graphs
```

### 2. Evaluate a knowledge base

The knowledge bases from the paper ship in `<dataset>/config/constraints/`. They are plain
text, one rule per line:

```yaml
# rival10/config/constraints/domingo-random-it5-v1fix-seed1234.yaml (excerpt)
- exists x aspect(x)=square and label(x)=frog
- forall x forall y size(x)=small or containment(x,y)=inside
- forall x size(x)=large -> label(x)=deer
```

Evaluate SGR, the neural baselines and their combinations:

```bash
GPU=0
DATASET=rival10
KB=domingo-llm-it5-v1fix-seed1234   # a file in rival10/config/constraints/
SEEDS=1                             # number of test seeds

# MODE: sgr (SGR only), components (+ ablations), full (+ neural baselines and fusions)
MODE=full scripts/run-domingo-tests.sh "$GPU" "$DATASET:$KB:$SEEDS"

# results: rival10/outputs/domingo-test-domingo-llm-it5-v1fix-seed1234/results.csv
```

### 3. Search for a knowledge base

```bash
DATASET=rival10
SAMPLER=vllm        # vllm (LLM proposes rules) or random (no LLM: drop the vllm_url line)
SEED=1234
GPU=0

# the arguments after GPU are Hydra overrides
RUN_NAME=my-search scripts/run-evo-replicate.sh "$DATASET" "$SAMPLER" "$SEED" "$GPU" \
    sampler.vllm_url=http://127.0.0.1:8003/v1 \
    objective.dataset=Textures

# save the best knowledge base of the search as $DATASET/config/constraints/my-kb.yaml
python scripts/extract-best-kb.py "$DATASET/outputs/my-search" --dataset "$DATASET" --name my-kb
```

Textures serves as the OOD validation set; the test OOD sets are never seen by the search.

### 4. Reproduce the paper

[`scripts/paper/reproduce.sh`](scripts/paper/reproduce.sh) contains every run behind the tables
and figures:

```bash
scripts/paper/reproduce.sh search 0      # knowledge-base searches on GPU 0
scripts/paper/reproduce.sh kbs           # extract the selected knowledge bases
scripts/paper/reproduce.sh tests 0       # main results
scripts/paper/reproduce.sh ablations 0   # ablations and appendix experiments
scripts/paper/reproduce.sh popeval 0     # population evaluations for the search figures
scripts/paper/reproduce.sh figures       # → paper-results/figures/
scripts/paper/reproduce.sh tables        # → paper-results/generated/
```

Compare the output with [`paper-results/reference/`](paper-results/reference/), the tables as
published.

<details>
<summary><b>Repository layout</b></summary>

| path | contents |
|---|---|
| `compiler.py`, `compiler_counting.py` | rule grammar and compiler to tensor operations |
| `mln.py` | Markov Logic Network (pseudo-log-likelihood training) |
| `detectors.py`, `graph_detector.py`, `shared.py` | SGR and graph detectors, fusion, evaluation |
| `evo/`, `myevo/` | evolutionary search (MPI) and its LLM / uniform samplers, mutation, crossover, fitness |
| `<dataset>/` | entry points (`train.py`, `extract.py`, `preprocess.py`, `evo-mining.py`, `test.py`) and configs |
| `scripts/` | wrappers for search, tests, KB extraction, population evaluation |
| `scripts/paper/` | `reproduce.sh`, table and figure scripts |
| `paper-results/` | published tables (`reference/`) and non-run inputs of the table script |
| `tests/` | unit tests: `PYTHONPATH=. pytest tests` |

</details>

<details>
<summary><b>Reproducibility notes</b></summary>

- The per-run outputs of the original runs are not part of this repository; the reference tables
  are the record of the published numbers.
- The paper's searches ran before a fix to the mutation operator (a deleted rule could stay in an
  individual's signature, so the fitness cache could return another rule set's fitness). The fix is
  included (`tests/test_signature_consistency.py`), so rerunning the searches is not expected to give
  identical knowledge bases; the shipped RIVAL10 LLM KB is the individual the search actually scored.
  Tests of the shipped knowledge bases are unaffected.
- LLM sampling (temperature 1) makes the searches non-deterministic in any case. Tests of a given
  knowledge base are deterministic up to GPU numerics.
- The domain-size normalization runs (`synthall-normmln-*`) are given in `reproduce.sh` as the
  configuration the table reads; their original launch command was not preserved.
- Table 1's MLN-OOD rows come from the code base of Kirchheim et al. (2025)
  (`paper-results/greedy-kb-seed0.csv`). Logic-OOD re-mined with ViM accepts no rule on these
  datasets and is printed as "--".
- The appendix comparison with knowledge bases written by an LLM agent is not reproducible from
  this repository.

</details>

## Citation

```bibtex
@inproceedings{kirchheim2027sgr,
  title     = {Neuro-Symbolic Out-of-Distribution Detection via Scene Graph Reasoning},
  author    = {Kirchheim, Konstantin and Czarnecki, Krzysztof and Ortmeier, Frank},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## License

This code is released under the [MIT License](LICENSE).
