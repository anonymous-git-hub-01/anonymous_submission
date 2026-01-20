from config.default_config import GLOBAL_CONFIG, EXPERIMENTS
from utils.seed import set_seed
from engine.experiment import run_all_experiments

def main():
    set_seed(GLOBAL_CONFIG["SEEDS"][0])
    run_all_experiments(EXPERIMENTS, GLOBAL_CONFIG)

if __name__ == "__main__":
    main()
