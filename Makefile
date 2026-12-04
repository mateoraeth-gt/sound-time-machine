# A beautiful Makefile to facilitate your life

activate:
	source .venv/bin/activate

eval-artist-leakage:
	cd src && uv run python sound_time_machine/model_evaluate/leakage.py

train-genre:
	cd src && uv run python sound_time_machine/model_training/orchestrator.py \
		--batch_size 64 \
		--save \
		--epochs 1 \
		--size 20 \
		--target genre \
		--model_name CNN-model.joblib

train-decade:
	cd src && uv run python sound_time_machine/model_training/orchestrator.py \
		--batch_size 64 \
		--save \
		--epochs 1 \
		--size 20 \
		--target decade \
		--model_name CNN-model.joblib

reports-genre:
	cd src && uv run python sound_time_machine/model_evaluate/reports.py \
			--target genre \
			--model_name CNN-model.joblib

reports-decade:
	cd src && uv run python sound_time_machine/model_evaluate/reports.py \
			--target decade \
			--model_name CNN-model.joblib
