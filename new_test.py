import sys
import time
from pathlib import Path

import pandas as pd
import torch
from rdkit import Chem

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from models.sel_vae_gen import build_selvaegen
from utils.data_tools import (create_dataloaders, load_fingerprint_pca, load_tokenizer,
                            reset_loader_epoch, shared_drug_ids)
from utils.experiment_tools import (SUCCESS_THRESHOLD, MeanOracle, cold_targets,
                                    collect_runs, complete_blocks, describe_arms,
                                    env_seeds, experiment_dir, finish_run,
                                    generate_libraries, load_oracle, max_atoms,
                                    measured_no_bond_weight, plot_metric_boxes,
                                    record_run, reference_molecules,
                                    run_dir, run_training_concurrently, save_config,
                                    score_libraries, setup_compute, token_swap,
                                    training_smiles)
from utils.losses import build_interaction_similarities
from utils.metrics import Metrics
from utils.selectivity import build_objective

DATASET = "kiba"
EXPERIMENT = "new_test_similarity"
SEEDS = env_seeds("NEW_TEST_SEEDS", range(5))

CONCURRENT_MODELS = 4
EPOCHS = 150
PATIENCE = 30
BATCH_SIZE = 256
GROUPS_PER_BATCH = 16
GRAD_CLIP = 50.0
PANEL_SIZE = 3
FREEZE_PRIOR_EPOCHS = 10
FREEZE_PANEL = False

N_GENERATED = 256
N_REFERENCE = 2000
N_PANEL_TARGETS = None
N_EVAL_TARGETS = None

REPORTING_ORACLES = ["GraphDTAOracle", "GSDTAOracle", "BaselineOracle"]

SELVAEGEN_USE_SELFIES = True
SELVAEGEN_BRANCH_FLAGS = dict(gnn_encoder=False, seq_encoder=True,
                                gnn_decoder=False, seq_decoder=True)

BASE_PARAMS = dict(
    learning_rate=1e-4,
    weight_decay=1e-5,
    fusion_dim=512,
    seq_layers=4,
    seq_heads=8,
    seq_ff_dim=1024,
    seq_dropout=0.1,
    panel_size=PANEL_SIZE,
    w_seq=4.0,
    w_graph=1.0,
    w_kl_mean=0.02,
    w_kl_var=1.0,
    w_affinity=1.0,
    w_selectivity=1.0,
    w_distributional=1.0,
    w_drug_sim=0.0,
    w_protein_sim=0.0,
    affinity_rank_margin=10.0,
    selectivity_rank_margin=10.0,
    direction_weight=0.5,
    distribution_mean_margin=10.0,
    distribution_effect_margin=2.0,
)

SIMILARITY_METRICS = ("tanimoto", "cosine")
SIMILARITY_WEIGHTS = (10e-6, 10e-4, 10e-2, 1.0)


def build_arms_spec():
    specs = {
        "RegularVAE": dict(
            metric="none",
            weight=0.0,
            overrides=dict(
                w_affinity=0.0,
                w_selectivity=0.0,
                w_distributional=0.0,
                w_drug_sim=0.0,
                w_protein_sim=0.0,
            ),
        ),
        "SelVAEGen": dict(
            metric="none",
            weight=0.0,
            overrides=dict(
                w_drug_sim=0.0,
                w_protein_sim=0.0,
            ),
        ),
    }
    for metric in SIMILARITY_METRICS:
        for weight in SIMILARITY_WEIGHTS:
            label = f"SelVAEGen_{metric}_{weight:g}"
            specs[label] = dict(
                metric=metric,
                weight=weight,
                overrides=dict(w_drug_sim=weight, w_protein_sim=weight),
            )
    return specs


ARM_SPECS = build_arms_spec()
MODELS = list(ARM_SPECS.keys())

OPTIMIZER_KEYS = ("learning_rate", "weight_decay")
MODEL_KEYS = ("fusion_dim", "seq_layers", "seq_heads", "seq_ff_dim", "seq_dropout")
OBJECTIVE_KEYS = ("panel_size",)


def split_params(params):
    optimizer = {k: params[k] for k in OPTIMIZER_KEYS if k in params}
    model = {k: params[k] for k in MODEL_KEYS if k in params}
    objective = {k: params[k] for k in OBJECTIVE_KEYS if k in params}
    loss = {k: v for k, v in params.items() if k not in OPTIMIZER_KEYS + MODEL_KEYS + OBJECTIVE_KEYS}
    return optimizer, model, objective, loss


def build_arm_model(spec, tokenizer, loader, train_table, val_table, nodes, seed, device, no_bond_weight, sim_cache):
    params = {**BASE_PARAMS, **spec["overrides"]}
    _, model_params, objective_params, loss_params = split_params(params)

    metric = spec["metric"] if spec["metric"] in sim_cache else "tanimoto"
    criterion = build_objective(
        train_table, loader.protein_embs, len(loader.drug_token_table),
        len(loader.protein_table), pad_id=tokenizer.pad_id, seed=seed, device=device,
        freeze_panel=FREEZE_PANEL, val_table=val_table,
        similarity_metric=metric, similarity_threshold=SUCCESS_THRESHOLD[DATASET],
        no_bond_weight=no_bond_weight, **objective_params, **loss_params)

    drug_sim, protein_sim = sim_cache[metric]
    criterion.criterion.set_similarity_matrices(drug_sim, protein_sim)

    model = build_selvaegen(
        tokenizer, loader.protein_embs.shape[1], nodes, loader.drug_token_table.shape[1],
        criterion=criterion, fingerprint_dim=loader.fingerprint_table.shape[1],
        **SELVAEGEN_BRANCH_FLAGS, **model_params).to(device)

    optimizer_params, _, _, _ = split_params(params)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=optimizer_params["learning_rate"],
        weight_decay=optimizer_params["weight_decay"],
    )
    return model, optimizer


def write_analysis(frame, output):
    if frame.empty:
        return

    frame = complete_blocks(frame, "model")
    describe_arms(frame, "model", output / "summary.csv")
    plot_metric_boxes(frame, "model", output / "figures", order=MODELS)

    done = frame.groupby("seed")["model"].nunique()
    complete = int((done >= len(MODELS)).sum())
    print(f"  analysis refreshed: {len(frame)} runs, {complete} complete seeds of {len(SEEDS)}")


def main():
    device = setup_compute()
    seeds = list(SEEDS)
    output = experiment_dir(DATASET, EXPERIMENT)
    records, finished = collect_runs(output, ("seed", "model"), valid={"seed": seeds})
    save_config(output, sys.modules[__name__], dataset=DATASET)

    pending = {(seed, name) for seed in seeds for name in MODELS if not finished(seed=seed, model=name)}
    if not pending:
        frame = pd.DataFrame(records)
        write_analysis(frame, output)
        return frame

    tokenizer = load_tokenizer(DATASET, use_selfies=SELVAEGEN_USE_SELFIES)
    shared = shared_drug_ids(DATASET, [tokenizer])
    metrics = Metrics()
    oracles = {name: load_oracle(DATASET, name) for name in REPORTING_ORACLES}
    oracles["MeanOracle"] = MeanOracle(list(oracles.values())).to(device).eval()
    fingerprint_pca = load_fingerprint_pca(DATASET)

    for seed in seeds:
        due = [name for name in MODELS if (seed, name) in pending]
        if not due:
            continue

        (train_loader, val_loader, test_loader), (train_table, val_table, _) = create_dataloaders(
            DATASET, tokenizer=tokenizer, batch_size=BATCH_SIZE, train_frac=0.8,
            val_frac=0.1, test_frac=0.1, random_state=seed, device=device,
            groups_per_batch=GROUPS_PER_BATCH, restrict_drug_ids=shared)

        n_drugs = len(train_loader.drug_token_table)
        n_proteins = len(train_loader.protein_table)
        sim_cache = {
            metric: tuple(
                mat.to(device)
                for mat in build_interaction_similarities(
                    train_table, n_drugs, n_proteins,
                    metric=metric, threshold=SUCCESS_THRESHOLD[DATASET],
                )
            )
            for metric in SIMILARITY_METRICS
        }

        panel_ids = cold_targets(test_loader)
        if N_PANEL_TARGETS is not None:
            panel_ids = panel_ids[:N_PANEL_TARGETS]

        reference = reference_molecules(train_loader, N_REFERENCE)
        known = training_smiles(train_loader)
        activations = metrics.chemnet_activations([Chem.MolToSmiles(mol) for mol in reference if mol is not None])
        nodes = max_atoms(train_loader, val_loader)
        no_bond_weight = measured_no_bond_weight(train_loader)

        for group in [due[i:i + CONCURRENT_MODELS] for i in range(0, len(due), CONCURRENT_MODELS)]:
            arms, built = [], {}
            for name in group:
                torch.manual_seed(seed)
                spec = ARM_SPECS[name]
                model, optimizer = build_arm_model(
                    spec, tokenizer, train_loader, train_table, val_table,
                    nodes, seed, device, no_bond_weight, sim_cache)

                print(f"\n{DATASET} | seed {seed} | {name} | {sum(p.numel() for p in model.parameters()):,} parameters")

                def start(epoch, model=model):
                    model.set_protein_prior_trainable(epoch > FREEZE_PRIOR_EPOCHS)
                    model.criterion.set_epoch(epoch)

                arms.append({
                    "label": name,
                    "model": model,
                    "optimizer": optimizer,
                    "scheduler": None,
                    "on_epoch_start": start,
                    "on_epoch_end": lambda _epoch: None,
                    "prepare": token_swap(train_loader.drug_token_table),
                    "diagnostics": model.criterion.geometry,
                })
                built[name] = dict(model=model, optimizer=optimizer)

            reset_loader_epoch(train_loader)
            started = time.perf_counter()
            trained = run_training_concurrently(
                arms, train_loader, val_loader, EPOCHS, grad_clip=GRAD_CLIP,
                patience=PATIENCE, label=f"{DATASET} seed{seed} ")

            written = {}
            for name in group:
                directory = run_dir(DATASET, EXPERIMENT, f"seed{seed}_{name}")
                written[name] = (directory, finish_run(
                    trained[name][0], built[name]["model"],
                    time.perf_counter() - started, directory,
                    grad_clip=GRAD_CLIP, state=trained[name][1]))

            for name in group:
                spec = ARM_SPECS[name]
                model = built[name]["model"]
                history, _, best_epoch, best_loss = trained[name]
                directory, summary = written[name]

                try:
                    libraries = generate_libraries(
                        model, test_loader,
                        panel_ids if N_EVAL_TARGETS is None else panel_ids[:N_EVAL_TARGETS],
                        n_generated=N_GENERATED, seed=seed, device=device,
                        size_loader=train_loader)
                    scores = score_libraries(
                        libraries, tokenizer, test_loader, metrics, oracles, panel_ids,
                        reference, fingerprint_pca=fingerprint_pca,
                        success_threshold=SUCCESS_THRESHOLD[DATASET],
                        reference_activations=activations, device=device,
                        save_to=directory, known_smiles=known)
                except Exception as error:
                    print(f"  seed{seed} {name}: scoring failed -- {type(error).__name__}: {error}", flush=True)
                    continue

                records.append({
                    "dataset": DATASET,
                    "seed": seed,
                    "split_seed": seed,
                    "evaluation_split": "test",
                    "model": name,
                    "similarity_metric": spec["metric"],
                    "similarity_weight": spec["weight"],
                    "best_epoch": best_epoch,
                    "best_val_loss": best_loss,
                    **summary,
                    **history[best_epoch - 1],
                    **scores,
                })
                record_run(directory, records[-1])
                records, finished = collect_runs(output, ("seed", "model"), valid={"seed": seeds})

            for made in built.values():
                made["model"] = made["optimizer"] = None
            arms.clear()
            torch.cuda.empty_cache()

        write_analysis(pd.DataFrame(records), output)

    frame = pd.DataFrame(records)
    if not frame.empty:
        print("\n=== KIBA similarity ablation summary ===")
        for metric in ("delta_score", "directional_consistency", "success_rate"):
            picked = [col for col in (f"seq_{o}_{metric}" for o in REPORTING_ORACLES + ["MeanOracle"]) if col in frame]
            if picked:
                print(f"\n{metric}:")
                print(frame.groupby("model")[picked].mean().reindex(MODELS).to_string(float_format=lambda v: f"{v:.4f}"))

    return frame


if __name__ == "__main__":
    main()