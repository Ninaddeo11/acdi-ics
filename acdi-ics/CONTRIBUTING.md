# Contributing to ACDI-ICS

Thank you for your interest in contributing! This document provides guidelines for contributions.

## How to Contribute

### Reporting Issues
- Use the [GitHub Issues](https://github.com/YOUR_USERNAME/acdi-ics/issues) tracker
- Include your OS, Python version, PyTorch version, and GPU info
- Attach a minimal reproducible example where possible

### Submitting Pull Requests

1. **Fork** the repository and create a branch from `main`:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Install dev dependencies:**
   ```bash
   pip install -r requirements.txt
   pip install pytest black isort flake8
   ```

3. **Make your changes** and ensure:
   - Code follows PEP8 (run `black . && isort .`)
   - All existing tests pass: `pytest tests/`
   - New functionality is covered by tests

4. **Commit** with a clear message:
   ```
   feat: add NES black-box attack with variance reduction
   fix: correct physics projection for WADI sensor bounds
   docs: clarify DDPM sampling arguments
   ```

5. **Open a Pull Request** against `main` with a description of your changes.

## Code Style

- Formatter: `black` (line length 100)
- Import sorter: `isort`
- Type hints encouraged on all public functions
- Docstrings: Google style

## Areas Where Contributions Are Welcome

- [ ] WADI preprocessing script (`src/data/preprocess_wadi.py`)
- [ ] Carlini–Wagner (CW) attack implementation (`src/attacks/cw.py`)
- [ ] NES black-box attack (`src/attacks/nes_blackbox.py`)
- [ ] Randomized smoothing certification (`experiments/certify.py`)
- [ ] Additional notebooks (synthetic quality, ablation study)
- [ ] draw.io pipeline figure (replace placeholder in paper)

## Dataset Policy

**Do not commit SWaT or WADI raw data.** These datasets require an iTrust/SUTD data-sharing agreement. See the README for download instructions.

The UCI AI4I dataset (CC BY 4.0) may be committed in `data/raw/ai4i/` if under 25 MB.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
