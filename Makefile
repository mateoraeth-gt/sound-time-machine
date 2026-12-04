# A beautiful Makefile to facilitate your life

activate:
	source .venv/bin/activate

eval-artist-leakage:
	cd src && uv run python sound_time_machine/model_evaluate/leakage.py
