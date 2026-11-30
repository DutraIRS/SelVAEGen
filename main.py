from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import inspect
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch

ROOT_DIR = Path(__file__).resolve().parent
if not (ROOT_DIR / "models").exists():
    ROOT_DIR = ROOT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.sel_vae_gen import build_selvaegen
from utils import data_tools
from utils.chemical_tools import compute_fingerprints, safe_smiles, to_mols
from utils.data_tools import create_dataloaders, load_tokenizer, reset_loader_epoch
from utils.experiment_tools import (
    finish_run,
    generate_libraries,
    max_atoms,
    measured_no_bond_weight,
    run_training_concurrently,
    setup_compute,
    token_swap,
)
from utils.selectivity import build_objective

DEFAULT_BRANCH_FLAGS = {
    "gnn_encoder": False,
    "seq_encoder": True,
    "gnn_decoder": False,
    "seq_decoder": True,
}

DEFAULT_PARAMS = {
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "fusion_dim": 512,
    "seq_layers": 4,
    "seq_heads": 8,
    "seq_ff_dim": 1024,
    "seq_dropout": 0.1,
    "panel_size": 3,
    "w_seq": 4.0,
    "w_graph": 1.0,
    "w_kl_mean": 0.02,
    "w_kl_var": 1.0,
    "w_affinity": 1.0,
    "w_selectivity": 1.0,
    "w_distributional": 1.0,
    "affinity_rank_margin": 10.0,
    "selectivity_rank_margin": 10.0,
    "direction_weight": 0.5,
    "distribution_mean_margin": 10.0,
    "distribution_effect_margin": 2.0,
}

OPTIMIZER_KEYS = ("learning_rate", "weight_decay")
MODEL_KEYS = ("fusion_dim", "seq_layers", "seq_heads", "seq_ff_dim", "seq_dropout")
OBJECTIVE_KEYS = ("panel_size",)
REQUIRED_PROTEIN_COLUMNS = {"protein_id", "target_sequence"}
SEQUENCE_COLUMN_CANDIDATES = ("target_sequence", "sequence", "protein_sequence", "seq", "aa_seq")
DRUG_ID_COLUMNS = ("drug_id", "compound_id", "ligand_id", "chembl_id", "id")
SMILES_COLUMN_CANDIDATES = ("smiles", "canonical_smiles", "drug_smiles", "isomeric_smiles", "lig_smiles")

DIM_TO_ENCODER = {
    320: "facebook/esm2_t6_8M_UR50D",
    480: "facebook/esm2_t12_35M_UR50D",
    640: "facebook/esm2_t30_150M_UR50D",
    960: "esmc_300m",
    1152: "esmc_600m",
    1280: "facebook/esm2_t33_650M_UR50D",
    2560: "facebook/esm2_t36_3B_UR50D",
}

SHORT_TO_HF_ENCODER = {
    "esm2_t6_8M": "facebook/esm2_t6_8M_UR50D",
    "esm2_t6_8M_UR50D": "facebook/esm2_t6_8M_UR50D",
    "esm2_t12_35M": "facebook/esm2_t12_35M_UR50D",
    "esm2_t12_35M_UR50D": "facebook/esm2_t12_35M_UR50D",
    "esm2_t30_150M": "facebook/esm2_t30_150M_UR50D",
    "esm2_t30_150M_UR50D": "facebook/esm2_t30_150M_UR50D",
    "esm2_t33_650M": "facebook/esm2_t33_650M_UR50D",
    "esm2_t33_650M_UR50D": "facebook/esm2_t33_650M_UR50D",
    "esm2_t36_3B": "facebook/esm2_t36_3B_UR50D",
    "esm2_t36_3B_UR50D": "facebook/esm2_t36_3B_UR50D",
}

ProteinEncoder = Callable[[list[str]], torch.Tensor]


@dataclass
class SelVAEGenConfig:
    use_selfies: bool = True
    fp_dim: int = 512
    batch_size: int = 256
    groups_per_batch: int = 16
    epochs: int = 150
    patience: int = 30
    grad_clip: float = 50.0
    freeze_prior_epochs: int = 10
    freeze_panel: bool = False
    train_frac: float = 0.8
    val_frac: float = 0.1
    test_frac: float = 0.1
    seed: int = 0
    encoder_model: str | None = None
    branch_flags: dict[str, bool] = field(default_factory=lambda: dict(DEFAULT_BRANCH_FLAGS))
    params: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_PARAMS))


class DefaultSequenceEmbedder:
    def __init__(self, expected_dim = None, device = None, model_name = None, batch_size = 16):
        self.expected_dim = expected_dim
        self.device = setup_compute() if device is None else torch.device(device)
        resolved_name = model_name or (DIM_TO_ENCODER.get(expected_dim) if expected_dim is not None else None)
        self.model_name = SHORT_TO_HF_ENCODER.get(resolved_name, resolved_name) if resolved_name else None
        self.batch_size = batch_size
        self._backend = None
        self._model = None
        self._tokenizer = None

    def _resolve_repo_encoder(self):
        for attr in ("embed_sequences", "encode_protein_sequences", "encode_proteins", "compute_protein_embeddings"):
            fn = getattr(data_tools, attr, None)
            if callable(fn):
                return fn
        return None

    def _init_backbone(self):
        if self._backend is not None:
            return

        if self.model_name is None:
            raise ValueError(
                f"No default protein encoder registered for embedding dimension {self.expected_dim}. "
                "Specify `encoder_model` in SelVAEGenConfig or pass a custom `protein_encoder` callable."
            )

        if self.model_name.startswith("esmc_"):
            from esm.models.esmc import ESMC
            from esm.sdk.api import ESMProtein, LogitsConfig

            self._model = ESMC.from_pretrained(self.model_name).to(self.device).eval()
            self._esm_protein_cls = ESMProtein
            self._esm_logits_cfg = LogitsConfig(sequence=True, return_embeddings=True)
            self._backend = "esmc"
            return

        from transformers import AutoModel, AutoTokenizer

        hf_id = self.model_name if "/" in self.model_name else f"facebook/{self.model_name}"
        self._tokenizer = AutoTokenizer.from_pretrained(hf_id)
        self._model = AutoModel.from_pretrained(hf_id).to(self.device).eval()
        self._backend = "hf"

    @torch.no_grad()
    def __call__(self, sequences):
        cleaned = [seq.strip().upper() for seq in sequences]
        if any(not seq for seq in cleaned):
            raise ValueError("Encountered empty `target_sequence` entry.")

        repo_fn = self._resolve_repo_encoder()
        if repo_fn is not None:
            embs = torch.as_tensor(repo_fn(cleaned), dtype=torch.float32)
            self._validate_shape(embs, len(cleaned))
            return embs

        self._init_backbone()
        chunks = []

        if self._backend == "esmc":
            for seq in cleaned:
                protein = self._esm_protein_cls(sequence=seq)
                tensor = self._model.encode(protein)
                out = self._model.logits(tensor, self._esm_logits_cfg)
                residue_embs = out.embeddings[:, 1:-1, :].mean(dim=1)
                chunks.append(residue_embs.detach().cpu().to(torch.float32))
        else:
            for start in range(0, len(cleaned), self.batch_size):
                batch = cleaned[start : start + self.batch_size]
                encoded = self._tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                ).to(self.device)
                hidden = self._model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].clone()
                mask[:, 0] = 0
                lengths = encoded["attention_mask"].sum(dim=1) - 1
                mask[torch.arange(len(batch), device=self.device), lengths.clamp(min=0)] = 0
                weights = mask.unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
                chunks.append(pooled.detach().cpu().to(torch.float32))

        embs = torch.cat(chunks, dim=0)
        self._validate_shape(embs, len(cleaned))
        return embs

    def _validate_shape(self, embs, expected_rows):
        if embs.ndim != 2 or embs.shape[0] != expected_rows:
            raise ValueError(f"Protein embedding row mismatch: expected {expected_rows}, got {tuple(embs.shape)}.")
        if self.expected_dim is not None and embs.shape[1] != self.expected_dim:
            raise ValueError(
                f"Protein embedding shape mismatch: expected ({expected_rows}, {self.expected_dim}), "
                f"got {tuple(embs.shape)}."
            )


class _SequenceBatchLoader:
    def __init__(self, base_loader, embeddings, protein_table):
        self._base = base_loader
        if embeddings.ndim == 1:
            embeddings = embeddings.unsqueeze(0)
        self.protein_embs = embeddings.to(
            device=base_loader.protein_embs.device,
            dtype=base_loader.protein_embs.dtype,
        )
        self.protein_table = protein_table.reset_index(drop=True)

    def __getattr__(self, name):
        return getattr(self._base, name)


@dataclass
class SelVAEGenModel:
    net: Any
    tokenizer: Any
    train_loader: Any
    val_loader: Any
    test_loader: Any
    dataset: str
    config: SelVAEGenConfig
    device: torch.device
    architecture: dict[str, Any]
    protein_encoder: ProteinEncoder
    history: list[dict[str, Any]] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("nan")

    def _embed_table(self, df):
        missing = REQUIRED_PROTEIN_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"Input table is missing required columns {sorted(missing)}. "
                f"Expected columns: {sorted(REQUIRED_PROTEIN_COLUMNS)}."
            )
        if df.empty:
            raise ValueError("Input protein table is empty.")

        clean_df = df[["protein_id", "target_sequence"]].copy()
        clean_df["protein_id"] = clean_df["protein_id"].astype(str).str.strip()
        clean_df["target_sequence"] = clean_df["target_sequence"].astype(str).str.strip()

        embeddings = self.protein_encoder(clean_df["target_sequence"].tolist())
        loader = _SequenceBatchLoader(self.test_loader, embeddings, clean_df)
        return loader, clean_df["protein_id"].tolist()

    @torch.no_grad()
    def generate_for(self, protein, num_drugs = 64, seed = None, valid_only = True, unique = True):
        """Generate candidate SMILES conditioned on target proteins.

        Accepts:
        - `str` / `Path` pointing to a CSV with columns `protein_id,target_sequence` -> returns `pd.DataFrame`
        - `pd.DataFrame` with columns `protein_id,target_sequence` -> returns `pd.DataFrame`
        - `str` raw amino-acid sequence -> returns `list[str]`
        - `torch.Tensor` / `np.ndarray` precomputed embedding -> returns `list[str]`
        """
        self.net.eval()
        gen_seed = self.config.seed if seed is None else seed

        if isinstance(protein, pd.DataFrame) or _is_csv_path(protein):
            df = protein if isinstance(protein, pd.DataFrame) else _read_protein_csv(protein)
            eval_loader, protein_ids = self._embed_table(df)
            target_indices = list(range(len(protein_ids)))

            libraries = generate_libraries(
                self.net,
                eval_loader,
                target_indices,
                n_generated=num_drugs,
                seed=gen_seed,
                device=self.device,
                size_loader=self.train_loader,
            )
            per_target_raw = _extract_libraries_by_target(libraries, len(protein_ids), self.tokenizer)

            rows = []
            for pid, raw_mols in zip(protein_ids, per_target_raw):
                cleaned = _postprocess_smiles(raw_mols, valid_only=valid_only, unique=unique)
                for smi in cleaned:
                    rows.append({"protein_id": pid, "smiles": smi})
            return pd.DataFrame(rows, columns=["protein_id", "smiles"])

        if isinstance(protein, str):
            seq = protein.strip()
            if not seq:
                raise ValueError("Provided amino-acid sequence is empty.")
            emb = self.protein_encoder([seq])
            eval_loader = _SequenceBatchLoader(
                self.test_loader,
                emb,
                pd.DataFrame({"protein_id": ["query_target"], "target_sequence": [seq]}),
            )
            libraries = generate_libraries(
                self.net,
                eval_loader,
                [0],
                n_generated=num_drugs,
                seed=gen_seed,
                device=self.device,
                size_loader=self.train_loader,
            )
            raw_mols = _extract_libraries_by_target(libraries, 1, self.tokenizer)[0]
            return _postprocess_smiles(raw_mols, valid_only=valid_only, unique=unique)

        if isinstance(protein, (torch.Tensor, np.ndarray)):
            emb = torch.as_tensor(protein, dtype=torch.float32)
            eval_loader = _SequenceBatchLoader(
                self.test_loader,
                emb,
                pd.DataFrame({"protein_id": ["embedding_target"]}),
            )
            libraries = generate_libraries(
                self.net,
                eval_loader,
                [0],
                n_generated=num_drugs,
                seed=gen_seed,
                device=self.device,
                size_loader=self.train_loader,
            )
            raw_mols = _extract_libraries_by_target(libraries, 1, self.tokenizer)[0]
            return _postprocess_smiles(raw_mols, valid_only=valid_only, unique=unique)

        raise TypeError(f"Unsupported `protein` input type: {type(protein).__name__}.")

    def save(self, directory):
        """Persist model weights, configuration, and architecture metadata to a directory."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "dataset": self.dataset,
                "config": asdict(self.config),
                "architecture": self.architecture,
                "best_epoch": self.best_epoch,
                "best_val_loss": self.best_val_loss,
                "state_dict": self.net.state_dict(),
            },
            out_dir / "selvaegen_bundle.pt",
        )
        return out_dir

    @classmethod
    def load(cls, directory, device = None, protein_encoder = None):
        """Restore a saved SelVAEGenModel bundle from disk."""
        resolved_device = setup_compute() if device is None else torch.device(device)
        bundle_path = Path(directory) / "selvaegen_bundle.pt"
        payload = torch.load(bundle_path, map_location=resolved_device, weights_only=False)

        config = SelVAEGenConfig(**payload["config"])
        dataset = payload["dataset"]
        arch = payload["architecture"]
        prot_emb_model = arch.get("prot_emb_model") or _resolve_prot_emb_model(
            dataset, config.encoder_model, resolved_device
        )
        _ensure_drug_fingerprints(dataset, fp_dim=config.fp_dim)

        tokenizer = load_tokenizer(dataset, use_selfies=config.use_selfies)
        (train_loader, val_loader, test_loader), (train_table, val_table, _) = _build_dataloaders(
            dataset, tokenizer, config, resolved_device, prot_emb_model
        )

        _, model_params, objective_params, loss_params = _split_params(config.params)
        criterion = build_objective(
            train_table,
            train_loader.protein_embs,
            len(train_loader.drug_token_table),
            len(train_loader.protein_table),
            pad_id=tokenizer.pad_id,
            seed=config.seed,
            device=resolved_device,
            freeze_panel=config.freeze_panel,
            val_table=val_table,
            no_bond_weight=arch["no_bond_weight"],
            **objective_params,
            **loss_params,
        )
        net = build_selvaegen(
            tokenizer,
            arch["protein_dim"],
            arch["nodes"],
            arch["smiles_len"],
            criterion=criterion,
            fingerprint_dim=arch["fingerprint_dim"],
            **config.branch_flags,
            **model_params,
        ).to(resolved_device)
        net.load_state_dict(payload["state_dict"])
        net.eval()

        encoder = protein_encoder or DefaultSequenceEmbedder(
            expected_dim=arch["protein_dim"],
            device=resolved_device,
            model_name=config.encoder_model or prot_emb_model,
        )

        return cls(
            net=net,
            tokenizer=tokenizer,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            dataset=dataset,
            config=config,
            device=resolved_device,
            architecture=arch,
            protein_encoder=encoder,
            best_epoch=payload.get("best_epoch", 0),
            best_val_loss=payload.get("best_val_loss", float("nan")),
        )


def _dataset_dir(dataset):
    data_root = Path(getattr(data_tools, "DATA", ROOT_DIR / "data"))
    return data_root / dataset


def _extract_dataset_sequences(data_dir):
    proteins_csv = data_dir / "proteins.csv"
    if proteins_csv.exists():
        df = pd.read_csv(proteins_csv)
        for col in SEQUENCE_COLUMN_CANDIDATES:
            if col in df.columns:
                return df[col].astype(str).tolist()

    for candidate in sorted(data_dir.glob("*.csv")):
        df = pd.read_csv(candidate)
        for col in SEQUENCE_COLUMN_CANDIDATES:
            if col in df.columns:
                id_cols = [c for c in ("protein_id", "target_id", "uniprot_id", "id") if c in df.columns]
                if id_cols:
                    return df.drop_duplicates(subset=[id_cols[0]])[col].astype(str).tolist()
                return df[col].drop_duplicates().astype(str).tolist()

    return None


def _compute_dataset_fingerprints(smiles_series, indices = None, fp_dim = 512):
    n_rows = (int(max(indices)) + 1) if indices is not None and len(indices) > 0 else len(smiles_series)
    matrix = None
    row_iter = zip(indices, smiles_series) if indices is not None else enumerate(smiles_series)

    for row_idx, smi in row_iter:
        if not isinstance(smi, str) or not smi.strip():
            continue
        try:
            fp = compute_fingerprints(smi.strip(), fp_dim=fp_dim, device="cpu")
        except ValueError:
            continue

        if matrix is None:
            matrix = torch.zeros((n_rows, int(fp.numel())), dtype=torch.float32)
        matrix[int(row_idx)] = fp

    if matrix is None:
        matrix = torch.zeros((n_rows, 3 * fp_dim + 167), dtype=torch.float32)

    return matrix


def _ensure_drug_fingerprints(dataset, fp_dim = 512):
    """Ensure `data/<dataset>/drug_fingerprints.pt` exists, computing fingerprints via `chemical_tools` if needed."""
    data_dir = _dataset_dir(dataset)
    fp_path = data_dir / "drug_fingerprints.pt"
    if fp_path.exists():
        return fp_path

    drugs_csv = data_dir / "drugs.csv"
    if drugs_csv.exists():
        df = pd.read_csv(drugs_csv)
        smi_col = next((c for c in SMILES_COLUMN_CANDIDATES if c in df.columns), None)
        if smi_col is not None:
            id_col = next(
                (c for c in DRUG_ID_COLUMNS if c in df.columns and pd.api.types.is_integer_dtype(df[c])),
                None,
            )
            indices = df[id_col].astype(int).tolist() if id_col is not None else None
            print(f"Precomputing drug fingerprints -> {fp_path}")
            tensor = _compute_dataset_fingerprints(df[smi_col].tolist(), indices=indices, fp_dim=fp_dim)
            torch.save(tensor, fp_path)
            return fp_path

    for candidate in sorted(data_dir.glob("*.csv")):
        df = pd.read_csv(candidate)
        smi_col = next((c for c in SMILES_COLUMN_CANDIDATES if c in df.columns), None)
        id_col = next(
            (c for c in DRUG_ID_COLUMNS if c in df.columns and pd.api.types.is_integer_dtype(df[c])),
            None,
        )
        if smi_col is not None and id_col is not None:
            dedup = df.drop_duplicates(subset=[id_col])
            print(f"Precomputing drug fingerprints -> {fp_path}")
            tensor = _compute_dataset_fingerprints(
                dedup[smi_col].tolist(),
                indices=dedup[id_col].astype(int).tolist(),
                fp_dim=fp_dim,
            )
            torch.save(tensor, fp_path)
            return fp_path

    raise FileNotFoundError(
        f"Missing {fp_path} and could not find a CSV with SMILES in {data_dir} to compute fingerprints."
    )


def _resolve_prot_emb_model(dataset, encoder_model, device, protein_encoder = None):
    """Find an existing `protein_embs_<model>.pt` file or compute & cache it from dataset sequences."""
    data_dir = _dataset_dir(dataset)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    existing_files = sorted(data_dir.glob("protein_embs_*.pt"))
    existing_models = [p.stem[len("protein_embs_"):] for p in existing_files]

    if encoder_model is not None:
        key = encoder_model.split("/")[-1]
        if (data_dir / f"protein_embs_{encoder_model}.pt").exists():
            return encoder_model
        if (data_dir / f"protein_embs_{key}.pt").exists():
            return key
        target_key = key
        hf_or_esmc_name = encoder_model
    else:
        if "esmc_600m" in existing_models:
            return "esmc_600m"
        if existing_models:
            chosen = existing_models[0]
            print(f"Using available protein embeddings: protein_embs_{chosen}.pt")
            return chosen
        target_key = "esmc_300m"
        hf_or_esmc_name = "esmc_300m"

    target_path = data_dir / f"protein_embs_{target_key}.pt"
    sequences = _extract_dataset_sequences(data_dir)
    if not sequences:
        available_msg = (
            f"Available embedding files in {data_dir}: {[p.name for p in existing_files]}"
            if existing_files
            else f"No protein_embs_*.pt files or protein sequence CSVs were found in {data_dir}."
        )
        raise FileNotFoundError(f"Missing protein embeddings file: {target_path}. {available_msg}")

    print(f"Precomputing protein embeddings ({hf_or_esmc_name}) -> {target_path}")
    embedder = protein_encoder or DefaultSequenceEmbedder(
        expected_dim=None,
        device=device,
        model_name=hf_or_esmc_name,
    )
    embs = embedder(sequences).cpu()
    torch.save(embs, target_path)
    return target_key


def _build_dataloaders(dataset, tokenizer, config, device, prot_emb_model):
    """Call `create_dataloaders`, relaxing interaction-count filters if a small dataset yields 0 rows."""
    loaders, tables = create_dataloaders(
        dataset,
        tokenizer=tokenizer,
        batch_size=config.batch_size,
        train_frac=config.train_frac,
        val_frac=config.val_frac,
        test_frac=config.test_frac,
        random_state=config.seed,
        device=device,
        groups_per_batch=config.groups_per_batch,
        restrict_drug_ids=None,
        prot_emb_model=prot_emb_model,
    )
    train_table = tables[0]
    if len(train_table) > 0:
        return loaders, tables

    sig = inspect.signature(create_dataloaders)
    relaxed_kwargs = {}
    for param_name, param in sig.parameters.items():
        if param_name.startswith("min_") and isinstance(param.default, int) and param.default > 1:
            relaxed_kwargs[param_name] = 1

    if relaxed_kwargs:
        print(f"Dataset '{dataset}' had 0 rows after default filters; retrying with {relaxed_kwargs}")
        loaders, tables = create_dataloaders(
            dataset,
            tokenizer=tokenizer,
            batch_size=config.batch_size,
            train_frac=config.train_frac,
            val_frac=config.val_frac,
            test_frac=config.test_frac,
            random_state=config.seed,
            device=device,
            groups_per_batch=config.groups_per_batch,
            restrict_drug_ids=None,
            prot_emb_model=prot_emb_model,
            **relaxed_kwargs,
        )
        train_table = tables[0]

    if len(train_table) == 0:
        raise RuntimeError(
            f"Dataset '{dataset}' produced 0 training interactions after filtering. "
            f"Verify that `data/{dataset}` contains the full interaction table."
        )

    return loaders, tables


def _is_csv_path(value):
    if isinstance(value, Path):
        return True
    if isinstance(value, str):
        stripped = value.strip()
        return stripped.lower().endswith(".csv") or Path(stripped).is_file()
    return False


def _read_protein_csv(path):
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Protein CSV file not found: {csv_path}")
    return pd.read_csv(csv_path)


def _split_params(params):
    optimizer = {k: params[k] for k in OPTIMIZER_KEYS if k in params}
    model = {k: params[k] for k in MODEL_KEYS if k in params}
    objective = {k: params[k] for k in OBJECTIVE_KEYS if k in params}
    loss = {
        k: v
        for k, v in params.items()
        if k not in OPTIMIZER_KEYS + MODEL_KEYS + OBJECTIVE_KEYS
    }
    return optimizer, model, objective, loss


def _extract_libraries_by_target(libraries, num_targets, tokenizer):
    """Normalize output structures from `generate_libraries` into one raw SMILES list per target."""
    branch_data = libraries
    if isinstance(libraries, dict):
        for preferred_branch in ("seq", "joint", "gnn"):
            if preferred_branch in libraries:
                branch_data = libraries[preferred_branch]
                break
        else:
            branch_data = next(iter(libraries.values()))

    per_target_items = []
    if isinstance(branch_data, dict):
        for idx in range(num_targets):
            if idx not in branch_data:
                raise KeyError(f"Target index {idx} missing from generated libraries.")
            per_target_items.append(branch_data[idx])
    elif isinstance(branch_data, (torch.Tensor, np.ndarray)):
        arr = branch_data.detach().cpu().tolist() if isinstance(branch_data, torch.Tensor) else branch_data.tolist()
        per_target_items = arr
    elif isinstance(branch_data, (list, tuple)):
        per_target_items = list(branch_data)
    else:
        raise TypeError(f"Unexpected container type returned by generate_libraries: {type(branch_data).__name__}")

    decoded_per_target = []
    for items in per_target_items:
        if isinstance(items, torch.Tensor):
            items = items.detach().cpu().tolist()
        elif isinstance(items, np.ndarray):
            items = items.tolist()

        smiles_list = []
        for item in items:
            smiles_list.append(item if isinstance(item, str) else tokenizer.decode(item))
        decoded_per_target.append(smiles_list)

    return decoded_per_target


def _postprocess_smiles(molecules, valid_only = True, unique = True):
    """Validate and optionally deduplicate canonical SMILES strings."""
    candidates = (
        [safe_smiles(mol, canonical=True) for mol in to_mols(molecules)]
        if valid_only
        else list(molecules)
    )
    results = []
    seen = set()

    for canonical in candidates:
        if not canonical:
            continue
        if unique:
            if canonical in seen:
                continue
            seen.add(canonical)
        results.append(canonical)

    return results


def train_selvaegen(dataset, config = None, save_dir = None, device = None, protein_encoder = None):
    cfg = SelVAEGenConfig() if config is None else config
    resolved_device = setup_compute() if device is None else torch.device(device)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    prot_emb_model = _resolve_prot_emb_model(
        dataset,
        encoder_model=cfg.encoder_model,
        device=resolved_device,
        protein_encoder=protein_encoder,
    )
    _ensure_drug_fingerprints(dataset, fp_dim=cfg.fp_dim)

    tokenizer = load_tokenizer(dataset, use_selfies=cfg.use_selfies)
    (train_loader, val_loader, test_loader), (train_table, val_table, _) = _build_dataloaders(
        dataset, tokenizer, cfg, resolved_device, prot_emb_model
    )

    protein_dim = int(train_loader.protein_embs.shape[1])
    smiles_len = int(train_loader.drug_token_table.shape[1])
    fingerprint_dim = int(train_loader.fingerprint_table.shape[1])
    nodes = int(max_atoms(train_loader, val_loader))
    no_bond_weight = float(measured_no_bond_weight(train_loader))

    optimizer_params, model_params, objective_params, loss_params = _split_params(cfg.params)
    criterion = build_objective(
        train_table,
        train_loader.protein_embs,
        len(train_loader.drug_token_table),
        len(train_loader.protein_table),
        pad_id=tokenizer.pad_id,
        seed=cfg.seed,
        device=resolved_device,
        freeze_panel=cfg.freeze_panel,
        val_table=val_table,
        no_bond_weight=no_bond_weight,
        **objective_params,
        **loss_params,
    )
    net = build_selvaegen(
        tokenizer,
        protein_dim,
        nodes,
        smiles_len,
        criterion=criterion,
        fingerprint_dim=fingerprint_dim,
        **cfg.branch_flags,
        **model_params,
    ).to(resolved_device)

    optimizer = torch.optim.AdamW(
        net.parameters(),
        lr=optimizer_params["learning_rate"],
        weight_decay=optimizer_params["weight_decay"],
    )

    def on_epoch_start(epoch):
        net.set_protein_prior_trainable(epoch > cfg.freeze_prior_epochs)
        net.criterion.set_epoch(epoch)

    arm = {
        "label": "SelVAEGen",
        "model": net,
        "optimizer": optimizer,
        "scheduler": None,
        "on_epoch_start": on_epoch_start,
        "on_epoch_end": lambda _epoch: None,
        "prepare": token_swap(train_loader.drug_token_table),
        "diagnostics": net.criterion.geometry,
    }

    reset_loader_epoch(train_loader)
    started = time.perf_counter()
    trained = run_training_concurrently(
        [arm],
        train_loader,
        val_loader,
        cfg.epochs,
        grad_clip=cfg.grad_clip,
        patience=cfg.patience,
        label=f"{dataset} seed{cfg.seed} ",
    )
    history, best_state, best_epoch, best_loss = trained["SelVAEGen"]
    elapsed = time.perf_counter() - started

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()

    architecture = {
        "protein_dim": protein_dim,
        "nodes": nodes,
        "smiles_len": smiles_len,
        "fingerprint_dim": fingerprint_dim,
        "no_bond_weight": no_bond_weight,
        "prot_emb_model": prot_emb_model,
    }
    encoder = protein_encoder or DefaultSequenceEmbedder(
        expected_dim=protein_dim,
        device=resolved_device,
        model_name=cfg.encoder_model or prot_emb_model,
    )
    wrapper = SelVAEGenModel(
        net=net,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        dataset=dataset,
        config=cfg,
        device=resolved_device,
        architecture=architecture,
        protein_encoder=encoder,
        history=history,
        best_epoch=best_epoch,
        best_val_loss=best_loss,
    )

    if save_dir is not None:
        out_path = Path(save_dir)
        finish_run(
            history,
            net,
            elapsed,
            out_path,
            grad_clip=cfg.grad_clip,
            state=best_state,
        )
        wrapper.save(out_path)

    return wrapper


def load_selvaegen(directory, device = None, protein_encoder = None):
    """Load a trained SelVAEGenModel from a checkpoint directory."""
    return SelVAEGenModel.load(directory, device=device, protein_encoder=protein_encoder)


def generate_for(model, protein, num_drugs = 64, seed = None, valid_only = True, unique = True):
    """Generate candidate molecules for target proteins using a trained SelVAEGenModel."""
    return model.generate_for(
        protein=protein,
        num_drugs=num_drugs,
        seed=seed,
        valid_only=valid_only,
        unique=unique,
    )


def _parse_args():
    parser = argparse.ArgumentParser(description="Train and sample from SelVAEGen.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_cmd = subparsers.add_parser("train", help="Train SelVAEGen on a dataset.")
    train_cmd.add_argument("--dataset", required=True, help="Dataset name (e.g., kiba, bindingdb, papyrus, davis).")
    train_cmd.add_argument("--save-dir", required=True, help="Output directory for checkpoints and training logs.")
    train_cmd.add_argument("--epochs", type=int, default=150)
    train_cmd.add_argument("--patience", type=int, default=30)
    train_cmd.add_argument("--batch-size", type=int, default=256)
    train_cmd.add_argument("--seed", type=int, default=0)
    train_cmd.add_argument("--smiles", action="store_true", help="Use SMILES instead of SELFIES.")
    train_cmd.add_argument(
        "--encoder-model",
        default=None,
        help="Optional protein PLM identifier (e.g., esmc_300m, facebook/esm2_t33_650M_UR50D).",
    )

    gen_cmd = subparsers.add_parser("generate", help="Generate molecules for target proteins.")
    gen_cmd.add_argument("--checkpoint", required=True, help="Directory saved by train.")
    target_group = gen_cmd.add_mutually_exclusive_group(required=True)
    target_group.add_argument(
        "--proteins",
        help="Path to CSV containing `protein_id,target_sequence` columns.",
    )
    target_group.add_argument(
        "--sequence",
        help="Single raw amino-acid sequence string.",
    )
    gen_cmd.add_argument("--num-drugs", type=int, default=64)
    gen_cmd.add_argument("--seed", type=int, default=None)
    gen_cmd.add_argument(
        "--output",
        default=None,
        help="Output CSV path when using --proteins, or newline-delimited SMILES path when using --sequence.",
    )

    return parser.parse_args()


def main():
    args = _parse_args()

    if args.command == "train":
        config = SelVAEGenConfig(
            use_selfies=not args.smiles,
            batch_size=args.batch_size,
            epochs=args.epochs,
            patience=args.patience,
            seed=args.seed,
            encoder_model=args.encoder_model,
        )
        model = train_selvaegen(args.dataset, config=config, save_dir=args.save_dir)
        print(f"Training complete. Best epoch: {model.best_epoch} | Best val loss: {model.best_val_loss:.4f}")
        return

    if args.command == "generate":
        model = load_selvaegen(args.checkpoint)
        if args.proteins is not None:
            result_df = generate_for(model, protein=args.proteins, num_drugs=args.num_drugs, seed=args.seed)
            assert isinstance(result_df, pd.DataFrame)
            if args.output:
                out_path = Path(args.output)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                result_df.to_csv(out_path, index=False)
            else:
                print(result_df.to_csv(index=False), end="")
        else:
            molecules = generate_for(model, protein=args.sequence, num_drugs=args.num_drugs, seed=args.seed)
            assert isinstance(molecules, list)
            if args.output:
                out_path = Path(args.output)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text("\n".join(molecules) + "\n", encoding="utf-8")
            else:
                for smi in molecules:
                    print(smi)


if __name__ == "__main__":
    main()