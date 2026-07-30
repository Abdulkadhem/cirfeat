# Contributing

Thank you for improving CIR-Feat.

1. Create a focused branch from `main`.
2. Install the development environment with `python -m pip install -e ".[dev]"`.
3. Run `ruff check src tests` and `pytest` before opening a pull request.
4. Keep datasets, checkpoints, downloaded archives, and generated experiment
   outputs outside version control.
5. Document any change to corruption parameters, split definitions, or random
   seed construction because these affect the paper's paired comparisons.

Bug reports should include the operating system, Python and PyTorch versions,
the exact command, the configuration file, and the shortest reproducible log.
