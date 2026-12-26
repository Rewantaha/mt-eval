# MT evaluation metrics, built for Arabic

Three machine translation metrics implemented from their papers, plus a command
line tool that scores a translated file against its reference and shows you
which segments failed.

- **BLEU** (Papineni et al., 2002) - word n-gram precision with a brevity penalty
- **chrF** (Popovic, 2015) - character n-gram F-score, with chrF++ as an option
- **WER / CER** - edit distance against the reference, with substitution, deletion and insertion counts

Standard library only. Python 3.8 or newer. No dependencies, nothing to install.

## Why this exists

Arabic is the case that makes the choice of metric matter. A translator writes
`الترجمة الجيدة`, a system writes `الترجمة جيدة`, and the meaning is close
enough that a reader barely notices. Word-level BLEU scores the second word as
completely wrong, because `الجيدة` and `جيدة` are different tokens. Character
n-grams still see `جيد` inside both, so chrF keeps most of the credit. The same
thing happens with `الإسكندرية` against `الاسكندرية`, with every definite
article, and with every pronoun suffix: Arabic packs grammar into the word, and
a word-level metric reads that as an error.

This toolkit lets you score the same output both ways and see the difference,
which is what the numbers below are for.

## The sample corpus, scored

`examples/` holds twelve Arabic segments: a reference and a system output with
the kind of errors a real system makes (hamza dropped, word order changed, a
verb swapped for a synonym, one segment wordier than the reference).

```bash
python -m mt_eval --reference examples/reference.ar.txt --hypothesis examples/hypothesis.ar.txt
```

```
Segments: 12

Corpus scores
  BLEU            43.14
                 1-gram 82.0, 2-gram 53.4, 3-gram 39.5, 4-gram 31.2
  chrF (beta=2)   78.34
  WER              41.8%  (S 23, D 17, I 6 over 110 reference tokens)
  CER              22.0%

Worst 5 segments by chrF
  #1  chrF 64.5  BLEU 20.2  WER 62.5%
      ref: افتتحت الجامعة مؤتمرها السنوي في الإسكندرية اليوم.
      hyp: الجامعة فتحت مؤتمرها السنوى في الاسكندرية اليوم
  ...
```

Read it like this. BLEU 43 with 82% of unigrams matching but only 31% of
4-grams means the system gets the words right and the phrasing wrong. WER 41.8%
with 23 substitutions against 6 insertions means the output is not adding
material, it is choosing different words. chrF at 78 sits well above BLEU
because the character overlap is high even where the tokens differ: this is the
morphology effect in one line.

The worst-segment list is the practical part. A corpus score tells you whether
to ship; the bottom five tell you what to fix.

## Install and run

```bash
git clone https://github.com/Rewantaha/mt-eval.git
cd mt-eval
python -m mt_eval --reference examples/reference.ar.txt --hypothesis examples/hypothesis.ar.txt
```

Nothing else. If you want to check the tests:

```bash
python -m unittest discover -v
```

## Command line

```
python -m mt_eval --reference REF --hypothesis HYP [options]

--worst N            how many failing segments to show (default 5, 0 hides them)
--json               machine-readable output
--tokenizer {word,none,char}
                     word (default) splits punctuation off; none assumes the
                     files are already tokenized; char scores per character
--smoothing {none,add-one,exp}
                     BLEU smoothing, default add-one
--beta FLOAT         chrF recall weight, default 2
--word-order N       add N word n-gram orders to chrF, i.e. chrF++
--include-whitespace count spaces in chrF character n-grams
--lowercase          score case-insensitively
```

The files are plain UTF-8, one segment per line, the same number of lines each.
Mismatched line counts exit with code 2 and say which file has how many.

## Library

```python
from mt_eval import corpus_bleu, corpus_chrf, word_error_rate, evaluate

corpus_bleu(hypotheses, references, smoothing="add-one").score   # 43.14
corpus_chrf(hypotheses, references).score                        # 78.34
word_error_rate(references, hypotheses).percentage                # 41.8
evaluate(references, hypotheses, worst=5)                        # everything at once
```

`references[i]` can be a single string or a list of reference strings; BLEU
picks the closest reference length for the brevity penalty and takes the best
n-gram match over the references.

## What each metric actually computes

**BLEU.** For orders 1 to 4, count the hypothesis n-grams that appear in the
reference (clipped at the reference count, so repetition earns nothing extra),
divide by the total hypothesis n-grams, take the geometric mean of those
precisions, multiply by a brevity penalty `exp(1 - r/c)` when the output is
shorter than the reference. Counts are summed over the whole corpus before
scoring, so no single segment can score well by luck.

Smoothing matters more than it sounds: with `--smoothing none`, one missing
4-gram anywhere in the file makes the entire score zero. `add-one` adds one to
every match and total; `exp` follows Chen and Cherry (2014).

**chrF.** Extract character n-grams of orders 1 to 6 from hypothesis and
reference, compute precision and recall for each order, combine them into an
F-score with `beta = 2` (recall counts double, because leaving content out is
worse than adding it), then average the per-order F-scores. Spaces are dropped
first, so a change in word spacing does not move the score. `--word-order 2`
adds word unigrams and bigrams to the average, which is chrF++.

**WER / CER.** Levenshtein distance between the hypothesis and the reference,
divided by the reference length, with the operations counted separately. There
is no shift operation, so a moved word costs two edits; that is the standard
definition and it is worth knowing when a score looks harsh.

## Validation against sacrebleu

The metrics were not written blind. Both were checked against sacrebleu 2.4 on
the sample corpus, with whitespace tokenization on both sides so the numbers are
comparable:

| Metric | This project | sacrebleu 2.4 | Difference |
| --- | --- | --- | --- |
| BLEU (`--tokenizer none`, add-one) | 41.2982 | 41.2596 | 0.04 |
| chrF (beta 2, orders 1-6) | 78.3399 | 78.3399 | 0.0000 |
| chrF++ (word order 2) | 74.1494 | 74.1603 | 0.011 |

chrF matches to four decimals. The BLEU gap is one convention: sacrebleu leaves
unigram precision unsmoothed and applies add-k only to orders 2 and up, while
`add-one` here smooths every order. The chrF++ gap is the punctuation splitter:
before counting word n-grams we detach punctuation from the ends of words, and
our punctuation list includes `، ؛ ؟` where sacrebleu's is ASCII only.

68 tests cover each metric, each option, the error cases (mismatched files,
empty input, unknown smoothing) and the exact values above.

## Project layout

```
mt-eval/
├── mt_eval/
│   ├── __init__.py       # public API
│   ├── tokenize.py       # word, whitespace and character tokenizers
│   ├── bleu.py           # BLEU with three smoothing methods
│   ├── chrf.py           # chrF and chrF++
│   ├── error_rate.py     # WER/CER with edit operation counts
│   ├── report.py         # corpus score plus the worst segments
│   └── cli.py            # command line
├── tests/                # 68 unit tests
├── examples/             # the Arabic reference/hypothesis pair used above
└── README.md
```

## Limitations

Worth knowing before anyone quotes these numbers:

- **None of these metrics know what a sentence means.** They count overlap.
  A fluent translation that paraphrases heavily scores badly, and a word salad
  that happens to reuse the reference's words scores well.
- **BLEU on Arabic is pessimistic.** That is the whole argument for chrF, but
  chrF is not immune either: it rewards shared characters, so a wrong word that
  looks like the right one still earns partial credit.
- **No normalization is applied.** If you want scoring that ignores hamza and
  alef variants, run both files through a normalizer first; the comparison is
  then fair in a different way. This project deliberately does not bundle one.
- **No significance testing.** Differences under about one point are noise at
  these corpus sizes; no bootstrap or paired test is implemented.
- **Single reference for chrF.** BLEU accepts several references, chrF here
  takes one per segment.
- **No METEOR, TER or neural metrics.** TER needs shift operations and a
  reference-driven alignment; COMET needs a model. Both are out of scope for a
  dependency-free tool.
- **Tokenization is whitespace and punctuation only.** That is right for Arabic
  and most European languages and wrong for Chinese and Japanese, where
  character-level scoring is the default for a reason.

## License

MIT. See `LICENSE`.
