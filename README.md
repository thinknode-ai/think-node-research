# Arrow of time test

Can shuffled still frames tell you which way time runs? This tests one hand-made rule on 10 small toy worlds, plus a few checks.

## Run

    pip install numpy
    python arrow_test.py

It takes about 8 minutes on 2 cores and writes results.csv. The random seeds are fixed, so it gives the same numbers as the posted figure.

## Where to look

- line_up: how similar frames are put in order
- clump: how "clustered" and "scattered" are measured
- trace_rule: how the direction is guessed

## Notes

These are toy models, and no new result is claimed. The question and the idea are by think_node. The code was written by Claude (Anthropic). No human expert has checked it.
