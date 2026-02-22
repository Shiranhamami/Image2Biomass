import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'
os.environ['USE_TF'] = '0'  
os.environ['USE_TORCH'] = '1'

import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

from transformers import AutoModel

# -----------------------------
# Config
# -----------------------------

CSV_PATH = "/kaggle/input/csiro-biomass/train.csv"

RANDOM_SEED = 27
IMG_SIZE = 518  # Native DINOv3 resolution (was 288)
BATCH_SIZE = 8   # Reduced due to larger image size

EPOCHS_STAGE1 = 10
EPOCHS_STAGE2 = 15

LR_STAGE1 = 3e-4
LR_STAGE2 = 1.5e-5

NUM_WORKERS = 2
N_FOLDS = 5
LAMBDA_HEIGHT = 0.05

TARGETS = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]
TARGET_WEIGHTS = {
    "Dry_Green_g": 0.1,
    "Dry_Dead_g": 0.1,
    "Dry_Clover_g": 0.1,
    "GDM_g": 0.2,
    "Dry_Total_g": 0.5,
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# DINOv3 (DINOv2 with registers) from Facebook/Hugging Face
# facebook/dinov2-with-registers-large = DINOv3-ViT-Large (1024 dim, 4 register tokens)
DINOV3_MODEL_PATH = "/kaggle/input/donov3-csiro-weights"  # Your uploaded DINOv3 model
DINOV3_NUM_REGISTERS = 4  # DINOv3 has 4 register tokens (CLS + 4 regs + patches)

# -----------------------------
# Utils
# -----------------------------

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def extract_image_id(sample_id: str) -> str:
    if "__" in sample_id:
        return sample_id.split("__")[0]
    return sample_id

def weighted_r2(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float:
    w = weights
    y_bar = np.sum(w * y_true) / np.sum(w)
    ss_res = np.sum(w * ((y_true - y_pred) ** 2))
    ss_tot = np.sum(w * ((y_true - y_bar) ** 2))
    return float(1.0 - (ss_res / (ss_tot + 1e-12)))

# -----------------------------
# Data
# -----------------------------

def pivot_long_to_wide(df_long: pd.DataFrame) -> pd.DataFrame:
    df = df_long.copy()
    df["image_id"] = df["sample_id"].apply(extract_image_id)

    # biomass targets 
    wide = df.pivot_table(
        index=["image_id", "image_path"],
        columns="target_name",
        values="target",
        aggfunc="mean"
    ).reset_index()

    for t in TARGETS:
        if t not in wide.columns:
            wide[t] = np.nan

    # Height (auxiliary task)
    height_df = (
        df[["image_id", "Height_Ave_cm"]]
        .dropna()
        .groupby("image_id", as_index=False)
        .mean()
    )

    # Merge height into wide table
    wide = wide.merge(height_df, on="image_id", how="inner")

    # Drop rows with missing targets or height
    wide = wide.dropna(subset=TARGETS + ["Height_Ave_cm"])

    return wide


def compute_target_stats(df: pd.DataFrame, targets: List[str]) -> Dict:
    stats = {}
    for t in targets:
        stats[t] = {
            'mean': df[t].mean(),
            'std': df[t].std() + 1e-8
        }
    return stats

def normalize_targets(values: np.ndarray, stats: Dict, targets: List[str]) -> np.ndarray:
    normalized = np.zeros_like(values)
    for i, t in enumerate(targets):
        normalized[i] = (values[i] - stats[t]['mean']) / stats[t]['std']
    return normalized

def denormalize_targets(values: np.ndarray, stats: Dict, targets: List[str]) -> np.ndarray:
    denormalized = np.zeros_like(values)
    for i, t in enumerate(targets):
        denormalized[i] = values[i] * stats[t]['std'] + stats[t]['mean']
    return denormalized

class BiomassDataset(Dataset):
    def __init__(self, df: pd.DataFrame, target_stats: Dict,
                 image_col: str = "image_path",
                 targets: List[str] = TARGETS, train: bool = True):
        self.df = df.reset_index(drop=True)
        self.image_col = image_col
        self.targets = targets
        self.train = train
        self.target_stats = target_stats

        self.tfms_train = T.Compose([
            T.Resize((IMG_SIZE, IMG_SIZE)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.05),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        self.tfms_valid = T.Compose([
            T.Resize((IMG_SIZE, IMG_SIZE)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = row[self.image_col]
        img_path = "/kaggle/input/csiro-biomass/" + img_path

        with Image.open(img_path) as im:
            im = im.convert("RGB")

        x = self.tfms_train(im) if self.train else self.tfms_valid(im)

        raw_y = np.array([row[t] for t in self.targets], dtype=np.float32)
        norm_y = normalize_targets(raw_y, self.target_stats, self.targets)
        y = torch.tensor(norm_y, dtype=torch.float32)

        height = torch.tensor(row["Height_Ave_cm"], dtype=torch.float32)
        return x, y, height, row["image_id"]

# -----------------------------
# Loss
# -----------------------------

class WeightedR2Loss(nn.Module):
    """
    Weighted R² Loss matching Kaggle's competition metric.
    """
    def __init__(self, target_weights: torch.Tensor, means: torch.Tensor, 
                 stds: torch.Tensor, global_y_bar: float, eps: float = 1e-8):
        super().__init__()
        self.register_buffer("target_weights", target_weights)
        self.register_buffer("means", means)
        self.register_buffer("stds", stds)
        self.global_y_bar = global_y_bar
        self.eps = eps
    
    def forward(self, pred_norm: torch.Tensor, true_norm: torch.Tensor) -> torch.Tensor:
        # Denormalize to original scale
        pred = pred_norm * self.stds + self.means
        true = true_norm * self.stds + self.means
        
        # Expand weights for broadcasting [1, 5] -> matches [batch, 5]
        w = self.target_weights.unsqueeze(0)
        
        # Weighted residual sum of squares: Σ w_j * (y_j - ŷ_j)²
        ss_res = (w * (true - pred).pow(2)).sum()
        
        # Weighted total sum of squares: Σ w_j * (y_j - ȳ_w)²
        ss_tot = (w * (true - self.global_y_bar).pow(2)).sum()
        
        # R² = 1 - SS_res / SS_tot
        # Loss = 1 - R² = SS_res / SS_tot
        r2 = 1.0 - ss_res / (ss_tot + self.eps)
        
        # Clamp for stability (avoid extreme gradients)
        r2 = torch.clamp(r2, min=-1.0, max=0.999)
        
        return 1.0 - r2


def compute_global_y_bar(df: pd.DataFrame, targets: List[str], target_weights: Dict) -> float:
    """
    Compute the weighted global mean ȳ_w for the training fold.
    """
    total_weighted_sum = 0.0
    total_weight = 0.0
    
    for t in targets:
        w = target_weights[t]
        values = df[t].values
        total_weighted_sum += w * values.sum()
        total_weight += w * len(values)
    
    return total_weighted_sum / (total_weight + 1e-8)


# -----------------------------
# Model - DINOv3 Compatible
# -----------------------------

class DINOv3BiomassModel(nn.Module):
    def __init__(self, out_dim: int = 5, dino_model_path: str = None):
        super().__init__()

        if dino_model_path is None:
            dino_model_path = DINOV3_MODEL_PATH

        print(f"Loading DINOv3 from: {dino_model_path}")
        self.dino_model = AutoModel.from_pretrained(dino_model_path, trust_remote_code=True)

        # Get feature dimension - handle different config structures
        if hasattr(self.dino_model.config, 'hidden_size'):
            self.feat_dim = self.dino_model.config.hidden_size
        elif hasattr(self.dino_model.config, 'hidden_sizes'):
            self.feat_dim = self.dino_model.config.hidden_sizes[-1]
        elif hasattr(self.dino_model.config, 'embed_dim'):
            self.feat_dim = self.dino_model.config.embed_dim
        else:
            # Fallback: infer from forward pass
            print("Warning: Could not determine hidden size from config, inferring...")
            dummy_input = torch.randn(1, 3, 224, 224)
            with torch.no_grad():
                dummy_out = self.dino_model(pixel_values=dummy_input)
                if hasattr(dummy_out, 'last_hidden_state'):
                    self.feat_dim = dummy_out.last_hidden_state.shape[-1]
                else:
                    self.feat_dim = dummy_out[0].shape[-1]
            print(f"Inferred hidden size: {self.feat_dim}")

        print(f"DINOv3 Model Info:")
        print(f"  - Hidden size: {self.feat_dim}")
        if hasattr(self.dino_model.config, 'num_hidden_layers'):
            print(f"  - Num layers: {self.dino_model.config.num_hidden_layers}")

        # Simple regression head with more regularization
        self.head = nn.Sequential(
            nn.Linear(self.feat_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),  # Increased dropout
            nn.Linear(128, out_dim),
        )

        # Multitask head for height
        self.head_height = nn.Sequential(
            nn.Linear(self.feat_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),  # Added dropout
            nn.Linear(64, 1),
        )
        
        # Initialize weights
        self._init_weights()
        self.freeze_encoder()
    
    def _init_weights(self):
        """Initialize MLP weights"""
        for module in [self.head, self.head_height]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.LayerNorm):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

    def freeze_encoder(self):
        for param in self.dino_model.parameters():
            param.requires_grad = False

    def unfreeze_encoder_partial(self, num_layers: int = 2):
        self.freeze_encoder()
        
        encoder_layers = None
        
        if hasattr(self.dino_model, 'encoder') and hasattr(self.dino_model.encoder, 'layer'):
            encoder_layers = self.dino_model.encoder.layer
        elif hasattr(self.dino_model, 'encoder') and hasattr(self.dino_model.encoder, 'layers'):
            encoder_layers = self.dino_model.encoder.layers
        elif hasattr(self.dino_model, 'layer'):  # DINOv3 structure
            encoder_layers = self.dino_model.layer
        elif hasattr(self.dino_model, 'blocks'):
            encoder_layers = self.dino_model.blocks
        elif hasattr(self.dino_model, 'layers'):
            encoder_layers = self.dino_model.layers
        
        if encoder_layers is not None:
            total_blocks = len(encoder_layers)
            for i in range(total_blocks - num_layers, total_blocks):
                for param in encoder_layers[i].parameters():
                    param.requires_grad = True
            print(f"Unfroze last {num_layers} blocks (out of {total_blocks})")
        else:
            print("Warning: Could not find encoder layers to unfreeze")
            print(f"Available: {[a for a in dir(self.dino_model) if not a.startswith('_')]}")

        # Unfreeze final normalization
        for norm_attr in ['layernorm', 'norm', 'layer_norm', 'final_layer_norm']:
            if hasattr(self.dino_model, norm_attr):
                for param in getattr(self.dino_model, norm_attr).parameters():
                    param.requires_grad = True
                print(f"Unfroze {norm_attr}")
                break

    def forward(self, x):
        outputs = self.dino_model(pixel_values=x)
        
        # Handle different output formats
        if hasattr(outputs, 'last_hidden_state'):
            hidden = outputs.last_hidden_state
            num_skip = 1 + DINOV3_NUM_REGISTERS  
            patch_tokens = hidden[:, num_skip:, :]  
            features = patch_tokens.mean(dim=1)  
        elif hasattr(outputs, 'pooler_output'):
            features = outputs.pooler_output
        elif isinstance(outputs, torch.Tensor):
            if outputs.dim() == 3:
                num_skip = 1 + DINOV3_NUM_REGISTERS
                features = outputs[:, num_skip:, :].mean(dim=1)
            else:
                features = outputs
        elif isinstance(outputs, (tuple, list)):
            out = outputs[0]
            if out.dim() == 3:
                num_skip = 1 + DINOV3_NUM_REGISTERS
                features = out[:, num_skip:, :].mean(dim=1)
            elif out.dim() == 4: 
                features = out.mean(dim=[2, 3])
            else:
                features = out
        else:
            raise ValueError(f"Unexpected output format: {type(outputs)}")

        biomass = self.head(features)
        height = self.head_height(features)

        return biomass, height

# -----------------------------
# Train / Validate
# -----------------------------

def train_one_epoch(model, loader, optimizer, device, loss_fn, loss_height_fn):
    model.train()
    running = 0.0

    for x, y, height, _ in loader:
        x = x.to(device)
        y = y.to(device)
        height = height.to(device)

        optimizer.zero_grad()

        pred_biomass, pred_height = model(x)

        loss_main = loss_fn(pred_biomass, y)
        loss_height = loss_height_fn(pred_height.squeeze(-1), height)  # squeeze last dim only

        loss = loss_main + LAMBDA_HEIGHT * loss_height

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running += loss.item() * x.size(0)

    return running / len(loader.dataset)

@torch.no_grad()
def validate(model, loader, device, target_stats: Dict, loss_fn, loss_height_fn) -> Tuple[float, float, float]:
    """
    Returns: (r2, loss)
    """
    model.eval()

    all_true = []
    all_pred = []
    all_w = []
    running_loss = 0.0

    for x, y, height, _ in loader:
        x = x.to(device)
        y = y.to(device)
        height = height.to(device)

        pred_biomass, pred_height = model(x)

        # Calculate loss (same as training)
        loss_main = loss_fn(pred_biomass, y)
        loss_height = loss_height_fn(pred_height.squeeze(-1), height)  # squeeze last dim only
        loss = loss_main + LAMBDA_HEIGHT * loss_height
        running_loss += loss.item() * x.size(0)

        y_np = y.cpu().numpy()
        p_np = pred_biomass.cpu().numpy()

        for row_true, row_pred in zip(y_np, p_np):
            true_denorm = denormalize_targets(row_true, target_stats, TARGETS)
            pred_denorm = denormalize_targets(row_pred, target_stats, TARGETS)

            for name, t_idx in zip(TARGETS, range(len(TARGETS))):
                all_true.append(true_denorm[t_idx])
                all_pred.append(pred_denorm[t_idx])
                all_w.append(TARGET_WEIGHTS[name])

    all_true = np.array(all_true, dtype=np.float64)
    all_pred = np.array(all_pred, dtype=np.float64)
    all_w = np.array(all_w, dtype=np.float64)

    avg_loss = running_loss / len(loader.dataset)
    r2 = weighted_r2(all_true, all_pred, all_w)

    return r2, avg_loss

# -----------------------------
# Train Single Fold
# -----------------------------

def train_single_fold(train_df, valid_df, fold_num, device, dino_model_path):
    """
    Train a single fold and return the best model state + target stats
    """
    print(f"\n{'='*60}")
    print(f"Training Fold {fold_num}/{N_FOLDS}")
    print(f"{'='*60}")
    print(f"Train: {len(train_df)} images | Valid: {len(valid_df)} images")
    
    # Compute target stats on THIS fold's training data
    target_stats = compute_target_stats(train_df, TARGETS)
    
    # Create datasets
    ds_train = BiomassDataset(train_df, target_stats=target_stats, train=True)
    ds_valid = BiomassDataset(valid_df, target_stats=target_stats, train=False)

    dl_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True)
    dl_valid = DataLoader(ds_valid, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=True)

    # Create model
    model = DINOv3BiomassModel(out_dim=len(TARGETS), dino_model_path=dino_model_path).to(device)

    # Loss functions - use R² loss to directly optimize competition metric
    target_weights_tensor = torch.tensor(
        [TARGET_WEIGHTS[t] for t in TARGETS],
        dtype=torch.float32,
        device=device
    )
    
    # Compute global y_bar for R² loss
    global_y_bar = compute_global_y_bar(train_df, TARGETS, TARGET_WEIGHTS)
    
    # Create tensors for denormalization in R² loss
    means_tensor = torch.tensor(
        [target_stats[t]['mean'] for t in TARGETS],
        dtype=torch.float32,
        device=device
    )
    stds_tensor = torch.tensor(
        [target_stats[t]['std'] for t in TARGETS],
        dtype=torch.float32,
        device=device
    )
    
    # Use WeightedR2Loss - directly optimizes competition metric
    loss_fn = WeightedR2Loss(
        target_weights=target_weights_tensor,
        means=means_tensor,
        stds=stds_tensor,
        global_y_bar=global_y_bar
    )
    loss_height_fn = nn.MSELoss()

    # ============================================
    # STAGE 1: Train regression head only
    # ============================================
    print(f"\nStage 1: Training head (DINOv3 frozen)")
    
    model.freeze_encoder()
    optimizer = torch.optim.AdamW(
        list(model.head.parameters()) + list(model.head_height.parameters()),
        lr=LR_STAGE1,
        weight_decay=1e-2  # Increased weight decay for regularization
    )

    best_r2_stage1 = -1e9
    best_state_stage1 = None
    patience = 5
    patience_counter = 0
    for epoch in range(1, EPOCHS_STAGE1 + 1):
        train_loss = train_one_epoch(model, dl_train, optimizer, device, loss_fn, loss_height_fn)
        train_r2, _ = validate(model, dl_train, device, target_stats, loss_fn, loss_height_fn)
        valid_r2, valid_loss = validate(model, dl_valid, device, target_stats, loss_fn, loss_height_fn)

        gap = train_r2 - valid_r2
        print(f"  [S1 Epoch {epoch:2d}/{EPOCHS_STAGE1}] "
              f"Train: loss={train_loss:.4f} R²={train_r2:.4f} "
              f"Valid: loss={valid_loss:.4f} R²={valid_r2:.4f} | R² Gap={gap:+.4f}")

        if valid_r2 > best_r2_stage1:
            best_r2_stage1 = valid_r2
            best_state_stage1 = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping Stage 1 at epoch {epoch}")
                break


    print(f"  Stage 1 Best Valid R²: {best_r2_stage1:.4f}")

    # ============================================
    # STAGE 2: Fine-tune encoder (SKIP if EPOCHS_STAGE2=0)
    # ============================================
    if EPOCHS_STAGE2 > 0:
        print(f"\nStage 2: Fine-tuning (unfreezing last 2 layers)")
        
        # Load best from stage 1
        model.load_state_dict(best_state_stage1)
        model.unfreeze_encoder_partial(num_layers=2)

        encoder_params = [p for p in model.dino_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW([
            {'params': encoder_params, 'lr': LR_STAGE2, 'weight_decay': 0.01},
            {'params': model.head.parameters(), 'lr': LR_STAGE2 * 10, 'weight_decay': 0.01},
            {'params': model.head_height.parameters(), 'lr': LR_STAGE2 * 10, 'weight_decay': 0.01},
        ])

        best_r2_stage2 = best_r2_stage1
        best_state_stage2 = best_state_stage1
        patience_counter = 0

        
        for epoch in range(1, EPOCHS_STAGE2 + 1):
            train_loss = train_one_epoch(model, dl_train, optimizer, device, loss_fn, loss_height_fn)
            train_r2, _ = validate(model, dl_train, device, target_stats, loss_fn, loss_height_fn)
            valid_r2, valid_loss = validate(model, dl_valid, device, target_stats, loss_fn, loss_height_fn)

            gap = train_r2 - valid_r2
            print(f"  [S2 Epoch {epoch:2d}/{EPOCHS_STAGE2}] "
                  f"Train: loss={train_loss:.4f} R²={train_r2:.4f} "
                  f"Valid: loss={valid_loss:.4f} R²={valid_r2:.4f} | Gap={gap:+.4f}")

            if valid_r2 > best_r2_stage2:
                best_r2_stage2 = valid_r2
                best_state_stage2 = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping Stage 2 at epoch {epoch}")
                    break
            

        print(f"  Stage 2 Best Valid R²: {best_r2_stage2:.4f}")

        # Use best overall model
        if best_r2_stage2 > best_r2_stage1:
            final_r2 = best_r2_stage2
            final_state = best_state_stage2
        else:
            final_r2 = best_r2_stage1
            final_state = best_state_stage1
    else:
        print("\nSkipping Stage 2 (EPOCHS_STAGE2=0)")
        final_r2 = best_r2_stage1
        final_state = best_state_stage1

    print(f"\n  Final Fold {fold_num} Valid R²: {final_r2:.4f}")
    
    return final_state, target_stats, final_r2

# -----------------------------
# Submission with Ensemble
# -----------------------------

@torch.no_grad()
def make_ensemble_submission(fold_models_and_stats, test_csv, output_csv, device):

    """
    Create submission by averaging predictions from all fold models with TTA (original, hflip, vflip, hvflip)
    """
    print(f"\n{'='*60}")
    print("Creating Ensemble Submission with TTA")
    print(f"{'='*60}")

    # Define TTA transforms
    base_tfm = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    def tfm_original(im):
        return base_tfm(im)
    def tfm_hflip(im):
        return base_tfm(T.functional.hflip(im))
    def tfm_vflip(im):
        return base_tfm(T.functional.vflip(im))
    def tfm_hvflip(im):
        return base_tfm(T.functional.vflip(T.functional.hflip(im)))
    tta_transforms = [
        (tfm_original, "original"),
        (tfm_hflip, "hflip"),
        (tfm_vflip, "vflip"),
        (tfm_hvflip, "hvflip"),
    ]
    print(f"Using {len(tta_transforms)} TTA augmentations: {[name for _, name in tta_transforms]}")

    df = pd.read_csv(test_csv)

    # Cache predictions per image
    cache = {}
    models = []

    for model_state, target_stats in fold_models_and_stats:
        model = DINOv3BiomassModel(
            out_dim=len(TARGETS),
            dino_model_path=DINOV3_MODEL_PATH
        ).to(device)

        model.load_state_dict(model_state)
        model.eval()

        models.append((model, target_stats))

    for _, row in df.iterrows():
        sample_id = row["sample_id"]
        image_path = "/kaggle/input/csiro-biomass/" + row["image_path"]
        image_id = sample_id.split("__")[0]

        # Predict only once per image
        if image_id not in cache:
            with Image.open(image_path) as im:
                im = im.convert("RGB")

            # Ensemble: average predictions from all folds + all TTA
            all_preds = []
            for model, target_stats in models:
                for tfm_fn, _ in tta_transforms:
                    x = tfm_fn(im).unsqueeze(0).to(device)
                    preds_norm, _ = model(x)
                    preds_norm = preds_norm.cpu().numpy().ravel()
                    preds = denormalize_targets(preds_norm, target_stats, TARGETS)
                    all_preds.append(preds)
            # Average predictions across all folds and TTA
            avg_preds = np.mean(all_preds, axis=0)
            avg_preds = np.clip(avg_preds, 0, None)
            cache[image_id] = avg_preds

    # Build submission
    rows = []
    for _, row in df.iterrows():
        sample_id = row["sample_id"]
        image_id, target_name = sample_id.split("__")
        target_index = TARGETS.index(target_name)
        rows.append({"sample_id": sample_id, "target": float(cache[image_id][target_index])})

    sub = pd.DataFrame(rows)
    sub.to_csv(output_csv, index=False)
    print(f"Saved ensemble submission to {output_csv} | rows={len(sub)}")

# -----------------------------
# Main with stratified group split
# -----------------------------

from sklearn.model_selection import GroupKFold

def main():
    set_seed(RANDOM_SEED)
    df_long = pd.read_csv(CSV_PATH)
    df_wide = pivot_long_to_wide(df_long)
    
    # Add Date and State from original data
    df_long["image_id"] = df_long["sample_id"].apply(extract_image_id)
    date_state = df_long.groupby("image_id")[["Sampling_Date", "State"]].first().reset_index()
    df_wide = df_wide.merge(date_state, on="image_id", how="left")
    
    # Create group for GroupKFold
    df_wide["group"] = df_wide["Sampling_Date"] + "_" + df_wide["State"]
    print(f"Unique groups: {df_wide['group'].nunique()}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino_model_path = DINOV3_MODEL_PATH  # Using DINOv3 from Hugging Face
    
    gkf = GroupKFold(n_splits=N_FOLDS)
    
    # Store all splits first, then iterate in reverse order (5, 4, 3, 2, 1)
    all_splits = list(gkf.split(df_wide, groups=df_wide["group"]))
    
    fold_results = {}  # Use dict to store by fold number
    fold_models_and_stats = {}
    
    # Train folds in reverse order: 5, 4, 3, 2, 1
    for fold_num in [5, 4, 3, 2, 1]:
        train_idx, valid_idx = all_splits[fold_num - 1]  # 0-indexed
        train_df = df_wide.iloc[train_idx].reset_index(drop=True)
        valid_df = df_wide.iloc[valid_idx].reset_index(drop=True)
        
        model_state, target_stats, fold_r2 = train_single_fold(
            train_df, valid_df, fold_num, device, dino_model_path
        )
        
        fold_models_and_stats[fold_num] = (model_state, target_stats)
        fold_results[fold_num] = fold_r2
    
    # Summary
    print(f"\n{'='*60}")
    print("K-Fold Cross-Validation Results")
    print(f"{'='*60}")
    for i in range(1, N_FOLDS + 1):
        print(f"Fold {i}: R² = {fold_results[i]:.4f}")
    all_r2 = list(fold_results.values())
    print(f"\nMean R²: {np.mean(all_r2):.4f} ± {np.std(all_r2):.4f}")
    print(f"{'='*60}")
    
    # Create ensemble submission - convert dict to list in correct order
    fold_models_list = [fold_models_and_stats[i] for i in range(1, N_FOLDS + 1)]
    test_csv = "/kaggle/input/csiro-biomass/test.csv"
    make_ensemble_submission(fold_models_list, test_csv, "submission.csv", device)

if __name__ == "__main__":
    main()