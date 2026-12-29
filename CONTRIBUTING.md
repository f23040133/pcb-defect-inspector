# Contributing

Thank you for your interest in PCB Defect Inspector.

The project is currently maintained by **Myan Uddin** and is still selecting a public license. Until that decision is made, please open an issue to discuss substantial contributions before submitting code.

## Development setup

```bash
git clone https://github.com/f23040133/pcb-defect-inspector.git
cd pcb-defect-inspector
python -m venv .venv
source .venv/bin/activate
pip install -e .
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Contribution workflow

1. Open or claim an issue with clear acceptance criteria.
2. Create a focused branch for model, dataset, or architecture changes.
3. Add tests for new behaviour.
4. Update documentation and the research log when claims or workflows change.
5. Run the full test suite and synthetic smoke benchmark.
6. Open a pull request explaining the problem, approach, evidence, and limitations.

## Standards

Please follow [docs/QUALITY_GATES.md](docs/QUALITY_GATES.md), especially the experiment and benchmark-integrity rules. Do not commit private PCB images, credentials, generated datasets, model weights, or personal data.
