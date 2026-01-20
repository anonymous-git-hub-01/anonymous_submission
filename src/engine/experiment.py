import os
import json
import torch

from ..data.dataloaders import get_dataloaders
from ..models.wrapper import FrozenBackboneWrapper
from ..models.backbones import get_feature_hw
from ..analysis.visualizations import (
    analyze_mask_distribution,
    evaluate_robustness_granular,
    save_visual_panels,
    compare_and_visualize_improvements,
    analyze_failure_modes,
)
from .train import train_engine


def run_single_experiment(cfg, run_id, global_cfg):
    print(f"\n{'='*40}\nRunning Experiment: {run_id}\nConfig: {cfg}\n{'='*40}")

    device = global_cfg["DEVICE"]

    # 1) Feature-map/patch compatibility (architecture-aware)
    Hf, Wf = get_feature_hw(cfg["arch"], device, cfg["input_size"], wrapper_cls=FrozenBackboneWrapper)
    if (Hf % cfg["patch_size"] != 0) or (Wf % cfg["patch_size"] != 0):
        print(f"!!! SKIPPING: arch={cfg['arch']} feature={Hf}x{Wf} not divisible by patch={cfg['patch_size']}")
        return None

    # 2) Data
    train_dl, test_dl, n_cls = get_dataloaders(
        global_cfg["DATASET_NAME"],
        global_cfg["DATA_ROOT"],
        cfg["input_size"],
        global_cfg["BATCH_SIZE"],
    )

    # Class names for visualization
    class_names = None
    ds = test_dl.dataset
    if hasattr(ds, "classes"):
        class_names = ds.classes
    elif hasattr(ds, "_classes"):
        class_names = ds._classes

    # 3) TRAIN ENERGY MODEL
    model_energy = FrozenBackboneWrapper(
        cfg["arch"], n_cls, use_energy=True,
        patch_size=cfg["patch_size"],
        lambda_u=global_cfg["LAMBDA"],
        gamma_p=global_cfg["GAMMA"],
        temperature=global_cfg["TEMP"],
    ).to(device)

    opt = torch.optim.AdamW(model_energy.parameters(), lr=global_cfg["LR"], weight_decay=global_cfg["WEIGHT_DECAY"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=global_cfg["EPOCHS"])

    energy_history = train_engine(
        model_energy, train_dl, test_dl, opt, scheduler,
        device, global_cfg["EPOCHS"], name=f"Energy[{cfg['arch']}]"
    )

    # 4) TRAIN BASELINE MODEL
    model_base = FrozenBackboneWrapper(cfg["arch"], n_cls, use_energy=False).to(device)
    opt_base = torch.optim.AdamW(model_base.parameters(), lr=global_cfg["LR"], weight_decay=global_cfg["WEIGHT_DECAY"])
    scheduler_base = torch.optim.lr_scheduler.CosineAnnealingLR(opt_base, T_max=global_cfg["EPOCHS"])

    baseline_history = train_engine(
        model_base, train_dl, test_dl, opt_base, scheduler_base,
        device, global_cfg["EPOCHS"], name=f"Baseline[{cfg['arch']}]"
    )

    # 5) ANALYZE & SAVE
    out_dir = os.path.join(global_cfg["RESULTS_DIR"], run_id)
    os.makedirs(out_dir, exist_ok=True)

    dist_path = os.path.join(out_dir, "mask_dist.png")
    mean_keep = analyze_mask_distribution(model_energy, test_dl, device, dist_path)

    curve_path = os.path.join(out_dir, "robustness_curve.png")
    steps, acc_e, acc_r = evaluate_robustness_granular(model_energy, test_dl, device, curve_path)

    print("   -> Generating Visual Panels...")
    save_visual_panels(model_energy, test_dl, device, out_dir)

    compare_and_visualize_improvements(
        model_base, model_energy, test_dl, device,
        out_dir=os.path.join(out_dir, "improvements"),
        class_names=class_names,
    )

    analyze_failure_modes(
        model_energy, test_dl, device,
        out_dir=os.path.join(out_dir, "failures"),
        class_names=class_names,
    )

    return {
        "config": cfg,
        "feature_hw": [int(Hf), int(Wf)],
        "energy_model": {
            "mean_keep_prob_final": mean_keep,
            "robustness_curve": {"steps": steps, "acc_energy": acc_e, "acc_random": acc_r},
            "history": energy_history,
        },
        "baseline_model": {
            "history": baseline_history
        },
    }


def run_all_experiments(experiments, global_cfg):
    all_results = {}
    for exp_cfg in experiments:
        run_id = f"{exp_cfg['arch']}_in{exp_cfg['input_size']}_patch{exp_cfg['patch_size']}"
        try:
            res = run_single_experiment(exp_cfg, run_id, global_cfg)
            if res is not None:
                all_results[run_id] = res
        except Exception as e:
            print(f"Error in {run_id}: {e}")
            import traceback
            traceback.print_exc()

    with open(global_cfg["JSON_PATH"], "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nDone! Results saved to {global_cfg['JSON_PATH']}")
    return all_results
