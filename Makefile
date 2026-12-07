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
		--target genre_deezer \
		--model_name CNN-model

train-decade:
	cd src && uv run python sound_time_machine/model_training/orchestrator.py \
		--batch_size 64 \
		--save \
		--epochs 1 \
		--size 20 \
		--target decade \
		--model_name CNN-model

	train-decade-cnn:
	cd src && uv run python sound_time_machine/model_training/orchestrator.py \
		--batch_size 64 \
		--save \
		--epochs 1 \
		--size 20 \
		--target decade \
		--model_name CNN_02_model

reports-genre:
	cd src && uv run python sound_time_machine/model_evaluate/reports.py \
			--target genre_deezer \
			--model_name model_baseline_model

reports-decade:
	cd src && uv run python sound_time_machine/model_evaluate/reports.py \
			--target decade \
			--model_name model_baseline_model
