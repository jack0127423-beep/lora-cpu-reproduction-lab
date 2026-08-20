# Contributing

Small, reproducible contributions are welcome. Before opening a pull request:

1. Create a focused branch and explain the experimental question.
2. Run `python -m unittest discover -s tests -v`.
3. Run `python run_experiment.py --quick` followed by `python verify_results.py`.
4. Do not commit downloaded datasets, model checkpoints, or environment folders.
5. Report hardware, Python/PyTorch versions, seed, and any changed thresholds.

Bug reports should include the command, traceback, platform, and the smallest reproduction possible.
