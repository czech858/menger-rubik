.PHONY: run test preview setup

run:
	./play.sh

test:
	.venv/bin/python -m unittest discover -s tests -v

preview:
	.venv/bin/python -m mengercube --config config.json --png preview.png \
		--cols 160 --rows 50 --iterations 2 --scramble 10

setup:
	./scripts/setup.sh
