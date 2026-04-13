#!/usr/bin/env bash
# scripts/download_ai4i.sh
# Downloads the UCI AI4I 2020 Predictive Maintenance dataset (CC BY 4.0)
# No sign-up required.

set -e

OUTPUT_DIR="data/raw/ai4i"
mkdir -p "$OUTPUT_DIR"

URL="https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"

echo "Downloading UCI AI4I 2020 Predictive Maintenance Dataset..."
curl -L "$URL" -o "$OUTPUT_DIR/ai4i2020.csv"

echo "Downloaded to $OUTPUT_DIR/ai4i2020.csv"
echo ""
echo "To preprocess, run:"
echo "  python src/data/preprocess_ai4i.py --input $OUTPUT_DIR --output data/processed/ai4i"
