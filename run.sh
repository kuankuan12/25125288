#!/bin/bash

set -e

SEED=42
EPOCHS=50

echo "Setting random seed: $SEED"
export PYTHONHASHSEED=$SEED


echo "Training model..."
python -m src.train --seed $SEED --epochs $EPOCHS

echo "Testing model..."
python -m src.test --seed $SEED


