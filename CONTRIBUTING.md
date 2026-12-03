# Reproducibility questions and contributions

Use [Issues](https://github.com/TONGResearch/mlperf-tiny-toycar-reproduction/issues) for questions, suspected numerical discrepancies and proposed extensions. Include the repository commit, artifact path, exact command, environment, expected result and observed result. Do not include audio without redistribution rights, personal paths or credentials.

For a documentation correction, cite the artifact or original source that supports it. For a code change, describe its scientific effect and run the relevant numerical checks. Model, split, calibration, preprocessing and runtime changes need new run identifiers and an explicit comparison with the frozen campaign; do not replace archived results silently.

The standard-library check is:

```bash
python3 campaign/verify_campaign.py --package campaign --output ../toycar-contribution-review.json
python3 -m unittest discover -s campaign/project/scripts -p test_metrics.py -v
```

Choose a new receipt path. These commands verify existing artifacts and metric calculations, not new inference or training. See [reproduction instructions](docs/reproduction.md) for the other levels of replay.

For a new hardware result, follow the [lab notebook fields](docs/hardware-lab-notebook.md#record-a-new-experiment) and state what was personally performed. Record model/input hashes, firmware/toolchain, numerical agreement and measurement boundaries. Inference latency, whole-application latency, Flash, RAM and energy must be reported as separate quantities with their methods.

Source code, authored documentation and dataset-derived artifacts have different license scopes; see [LICENSE_SCOPE.md](LICENSE_SCOPE.md). Retain upstream attribution and disclose material tool assistance. A contribution does not imply benchmark certification or institutional endorsement.
