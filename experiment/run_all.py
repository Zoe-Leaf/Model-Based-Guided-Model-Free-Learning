import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import experiment_1_behavior
import experiment_2_fitting
import experiment_3_bayesian_model_selection


def main():
    print("\nMB-guided MF evaluation")
    print("1 - behavior comparison")
    print("2 - empirical fitting")
    print("3 - Bayesian model selection")
    print("all - run everything")

    choice = input("\nSelect experiments: ").strip().lower()

    experiments_to_run = []

    if choice == 'all':
        experiments_to_run = [1, 2, 3]
    else:
        try:
            experiments_to_run = [int(x.strip()) for x in choice.split(',')]
        except:
            print("Invalid input, running all.")
            experiments_to_run = [1, 2, 3]

    if 1 in experiments_to_run:
        print("\n[1] behavior comparison")
        try:
            experiment_1_behavior.main()
        except Exception as e:
            import traceback
            print(f"Experiment 1 failed: {e}")
            traceback.print_exc()

    if 2 in experiments_to_run:
        print("\n[2] empirical fitting")
        try:
            experiment_2_fitting.main()
        except Exception as e:
            import traceback
            print(f"Experiment 2 failed: {e}")
            traceback.print_exc()

    if 3 in experiments_to_run:
        print("\n[3] Bayesian model selection")
        try:
            experiment_3_bayesian_model_selection.main()
        except Exception as e:
            import traceback
            print(f"Experiment 3 failed: {e}")
            traceback.print_exc()

    print("\nDone. Outputs live in experiment/results/")


if __name__ == "__main__":
    main()
