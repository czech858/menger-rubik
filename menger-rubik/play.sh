#!/usr/bin/env bash
# Launch the game from the project directory using the bundled venv.
cd "$(dirname "$0")" || exit 1
exec .venv/bin/python -m mengercube --config config.json "$@"
