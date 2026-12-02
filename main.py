from sound_time_machine.training.evaluate.leakage import evaluate_leakage_artists

if __name__ == "__main__":
    artists_evaluation = evaluate_leakage_artists()
    print(artists_evaluation)
