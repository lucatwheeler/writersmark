# WritersMark — A Writer's Mark

A Bayesian experiment studying whether dialogue generated in the style of a television show retains a statistically identifiable source-show signature.

**Luca Wheeler · Stanford CS 109 project competition silver medalist · 2023**

[Original report](report/a-writers-mark.pdf) · [Portfolio](https://lucawheeler.com)

## The experiment

The original study built word-frequency models from 50 television shows, restricted the comparison vocabulary to common English words, and tested generated dialogue prompted in the style of 22 shows. The report records **1,075 correct source-show choices in 1,078 pairwise comparisons (99.7%)**.

That is **pairwise source-show classification**, not 99.7% multiclass accuracy, identification of individual writers, a general AI detector, or proof of copyright infringement. The figures are historical results reported in the project write-up, not a newly reproduced benchmark.

## What is published

- The original report.
- A cleaned, dependency-free implementation of the word-frequency log-likelihood comparison used by the experiment.
- Synthetic example texts and tests.

Scraped television dialogue, generated study corpora, credentials and API clients are deliberately excluded. The synthetic example demonstrates the mechanics; it does not reproduce the historical result.

## Run the synthetic example

Requires Python 3.10+; no API keys, paid calls or external packages.

```sh
python classify.py --model-a examples/station.txt --model-b examples/garden.txt --query examples/query.txt
python -m unittest discover -s tests -v
```

The baseline tokenizes text, optionally filters it through a vocabulary file, estimates word probabilities and adds log probabilities under each candidate model. Unseen words receive a small floor probability. Equal class priors are assumed; ties are reported as ties.

```sh
python classify.py --help
```

## Research context

The project was motivated by creative attribution and writers' interests during the 2023 WGA strike. Its design is a limited, controlled experiment: show-specific content, prompting, vocabulary choices and correlated comparisons can all affect results. It does not establish how attribution would generalize to unrelated authors, shows or modern models.

## Provenance

The public implementation is adapted from Luca's original `MatchShow.py` final-project code, with local paths and dataset dependencies replaced by a small command-line interface. It is not a release of standard course-assignment solutions. The original report remains the record of the experiment and methodology.
