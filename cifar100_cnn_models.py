"""
CIFAR-100 Classification | ESCOM — Redes Neuronales y Aprendizaje Profundo
Motor de Entrenamiento + Arquitecturas CNN desde Cero (Bloque 1)

Requiere : cifar100_base_pipeline.py en el mismo directorio.
Hardware : GPU recomendada. Tiempos estimados en Colab T4:
             CNN 1 (~120 épocas) ≈ 15-20 min
             CNN 2 (~200 épocas) ≈ 30-40 min
             CNN 3 (~200 épocas) ≈ 35-45 min
Framework: PyTorch >= 2.0, torchvision >= 0.15
"""

# =============================================================================
# 0. IMPORTACIONES
# =============================================================================
import os
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# ---------- Importar pipeline base ----------
try:
    from cifar100_base_pipeline import (
        set_seed, DEVICE, SEED, NUM_CLASSES, BATCH_SIZE_CNN,
        build_dataloaders_cnn,
        experiments_cnn,
        render_table_cnn,
        best_experiment,
        count_trainable_params,
        count_total_params,
    )
    print("[✓] cifar100_base_pipeline importado correctamente.")
except ImportError as exc:
    print(f"[ERROR] {exc}")
    print("  ► En Colab: %run cifar100_base_pipeline.py  (antes de este archivo)")
    raise SystemExit(1)

CHECKPOINTS_DIR = "./checkpoints"
PLOTS_DIR       = "./plots"
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,       exist_ok=True)


# =============================================================================
# 1. EARLY STOPPING
# =============================================================================

class EarlyStopping:
    """
    Detiene el entrenamiento si val_acc no mejora en `patience` épocas.

    Args:
        patience     : épocas sin mejora antes de detener.
        min_delta    : mejora mínima para considerarse como tal (default 0).
        restore_best : al detenerse, restaura los pesos de la mejor época.
        verbose      : imprime el contador de paciencia cada época.

    Uso:
        es = EarlyStopping(patience=25, restore_best=True)
        for epoch in range(N):
            ...
            es(val_acc, model)
            if es.early_stop:
                break
    """
    def __init__(
        self,
        patience:     int   = 25,
        min_delta:    float = 0.0,
        restore_best: bool  = True,
        verbose:      bool  = False,
    ):
        self.patience     = patience
        self.min_delta    = min_delta
        self.restore_best = restore_best
        self.verbose      = verbose
        self.reset()

    def reset(self) -> None:
        self.best_score   = None
        self.counter      = 0
        self.early_stop   = False
        self.best_weights = None

    def __call__(self, score: float, model: nn.Module) -> None:
        """Llamar con la métrica de validación (mayor = mejor) al final de cada época."""
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score   = score
            self.counter      = 0
            if self.restore_best:
                self.best_weights = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            if self.verbose:
                print(f"    [EarlyStopping] Paciencia: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
                if self.restore_best and self.best_weights is not None:
                    model.load_state_dict(self.best_weights)


# =============================================================================
# 2. MIXUP (augmentation a nivel de batch)
# =============================================================================

def mixup_data(
    x:      torch.Tensor,
    y:      torch.Tensor,
    alpha:  float = 0.2,
    device: torch.device = None,
) -> tuple:
    """
    Genera pares mezclados según la política Mixup (Zhang et al., 2017).
    λ ~ Beta(alpha, alpha); mixed_x = λ·x_i + (1−λ)·x_j.

    Returns:
        (mixed_x, y_a, y_b, lam)
    """
    device = device or x.device
    lam    = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx    = torch.randperm(x.size(0), device=device)
    return lam * x + (1.0 - lam) * x[idx], y, y[idx], lam


def mixup_criterion(
    criterion: nn.Module,
    logits:    torch.Tensor,
    y_a:       torch.Tensor,
    y_b:       torch.Tensor,
    lam:       float,
) -> torch.Tensor:
    """Pérdida Mixup: combinación convexa de dos cross-entropies."""
    return lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)


# =============================================================================
# 3. ENTRENAMIENTO DE UNA ÉPOCA
# =============================================================================

def train_one_epoch(
    model:     nn.Module,
    loader:    torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device:    torch.device,
    scaler,                         # GradScaler o None
    use_mixup: bool  = False,
    alpha:     float = 0.2,
) -> tuple:
    """
    Entrena el modelo durante una época completa.

    Características:
      • AMP (Automatic Mixed Precision) mediante GradScaler.
      • Mixup augmentation opcional.
      • Gradient clipping (max_norm=1.0) para estabilidad.

    Returns:
        (avg_loss, accuracy_percent)  — accuracy aproximada con Mixup.
    """
    model.train()
    running_loss = 0.0
    correct      = 0
    total        = 0
    use_amp      = scaler is not None

    for imgs, labels in loader:
        imgs   = imgs.to(device,   non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        if use_mixup:
            imgs, y_a, y_b, lam = mixup_data(imgs, labels, alpha=alpha, device=device)

        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(imgs)
            loss   = (
                mixup_criterion(criterion, logits, y_a, y_b, lam)
                if use_mixup else criterion(logits, labels)
            )

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        with torch.no_grad():
            _, preds = logits.max(1)
            ref = y_a if use_mixup else labels
            correct += preds.eq(ref).sum().item()
        total += imgs.size(0)

    return running_loss / total, 100.0 * correct / total


# =============================================================================
# 4. EVALUACIÓN (sin gradientes)
# =============================================================================

@torch.no_grad()
def evaluate(
    model:     nn.Module,
    loader:    torch.utils.data.DataLoader,
    criterion: nn.Module,
    device:    torch.device,
) -> tuple:
    """
    Evalúa el modelo sobre un DataLoader (modo eval, sin DA, sin gradientes).

    Returns:
        (avg_loss, accuracy_percent)
    """
    model.eval()
    running_loss = 0.0
    correct      = 0
    total        = 0

    for imgs, labels in loader:
        imgs   = imgs.to(device,   non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(imgs)
        loss   = criterion(logits, labels)

        running_loss += loss.item() * imgs.size(0)
        _, preds = logits.max(1)
        correct  += preds.eq(labels).sum().item()
        total    += imgs.size(0)

    return running_loss / total, 100.0 * correct / total


# =============================================================================
# 5. BUCLE DE ENTRENAMIENTO COMPLETO
# =============================================================================

def train_model(
    model:           nn.Module,
    train_loader:    torch.utils.data.DataLoader,
    val_loader:      torch.utils.data.DataLoader,
    optimizer:       torch.optim.Optimizer,
    scheduler,
    criterion:       nn.Module,
    n_epochs:        int,
    device:          torch.device,
    checkpoint_path: str   = None,
    use_amp:         bool  = True,
    use_mixup:       bool  = False,
    mixup_alpha:     float = 0.2,
    early_stopping:  EarlyStopping = None,
    print_every:     int   = 10,
) -> tuple:
    """
    Bucle de entrenamiento completo con seguimiento de métricas.

    Features:
      • AMP para velocidad en GPU (ignorado en CPU).
      • Mixup augmentation opcional.
      • Checkpoint del mejor modelo por val_acc.
      • EarlyStopping con restauración del mejor estado.
      • Historial completo de métricas por época.

    Returns:
        (history_dict, best_val_acc, best_epoch)
    """
    history = {
        "train_loss": [], "val_loss":  [],
        "train_acc":  [], "val_acc":   [],
        "lr":         [],
    }
    best_val_acc = 0.0
    best_epoch   = 0

    # ---- GradScaler para AMP ----
    if use_amp and device.type == "cuda":
        try:
            scaler = torch.amp.GradScaler("cuda")     # PyTorch >= 2.0
        except TypeError:
            scaler = torch.cuda.amp.GradScaler()       # Fallback
    else:
        scaler = None

    print(f"\n{'='*64}")
    print(f"  ENTRENAMIENTO | {n_epochs} épocas | "
          f"AMP: {'✓' if scaler else '✗'} | Mixup: {'✓' if use_mixup else '✗'}")
    print(f"{'='*64}")

    t_start = time.time()

    for epoch in range(1, n_epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]

        tr_loss, tr_acc   = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            scaler=scaler, use_mixup=use_mixup, alpha=mixup_alpha,
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        # ---- Scheduler ----
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        elif scheduler is not None:
            scheduler.step()

        # ---- Historia ----
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        # ---- Checkpoint ----
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch   = epoch
            if checkpoint_path:
                torch.save(
                    {
                        "epoch":                epoch,
                        "model_state_dict":     model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_acc":              val_acc,
                        "val_loss":             val_loss,
                    },
                    checkpoint_path,
                )

        # ---- Log ----
        if epoch % print_every == 0 or epoch in (1, n_epochs):
            elapsed = (time.time() - t_start) / 60
            print(
                f"  É.{epoch:3d}/{n_epochs} | LR:{current_lr:.1e} | "
                f"Loss T:{tr_loss:.4f} V:{val_loss:.4f} | "
                f"Acc  T:{tr_acc:.1f}% V:{val_acc:.1f}% | "
                f"Mejor:{best_val_acc:.1f}%(é.{best_epoch}) | {elapsed:.1f}min"
            )

        # ---- Early Stopping ----
        if early_stopping is not None:
            early_stopping(val_acc, model)
            if early_stopping.early_stop:
                print(f"\n  [EarlyStopping] Detenido en época {epoch}.")
                break

    total_min = (time.time() - t_start) / 60
    print(f"\n  [✓] Fin. Mejor val acc: {best_val_acc:.2f}% "
          f"(época {best_epoch}) | {total_min:.1f} min total")
    return history, best_val_acc, best_epoch


# =============================================================================
# 6. CLASES DE CIFAR-100 (etiquetas finas, orden oficial del dataset)
# =============================================================================

CIFAR100_CLASSES = [
    "apple", "aquarium_fish", "baby", "bear", "beaver",
    "bed", "bee", "beetle", "bicycle", "bottle",
    "bowl", "boy", "bridge", "bus", "butterfly",
    "camel", "can", "castle", "caterpillar", "cattle",
    "chair", "chimpanzee", "clock", "cloud", "cockroach",
    "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox",
    "girl", "hamster", "house", "kangaroo", "keyboard",
    "lamp", "lawn_mower", "leopard", "lion", "lizard",
    "lobster", "man", "maple_tree", "motorcycle", "mountain",
    "mouse", "mushroom", "oak_tree", "orange", "orchid",
    "otter", "palm_tree", "pear", "pickup_truck", "pine_tree",
    "plain", "plate", "poppy", "porcupine", "possum",
    "rabbit", "raccoon", "ray", "road", "rocket",
    "rose", "sea", "seal", "shark", "shrew",
    "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper", "table",
    "tank", "telephone", "television", "tiger", "tractor",
    "train", "trout", "tulip", "turtle", "wardrobe",
    "whale", "willow_tree", "wolf", "woman", "worm",
]
assert len(CIFAR100_CLASSES) == 100


# =============================================================================
# 7. VISUALIZACIONES
# =============================================================================

def plot_training_history(
    history:    dict,
    model_name: str,
    save_path:  str = None,
) -> None:
    """
    Genera 3 subplots: Loss, Accuracy y Learning Rate por época.
    Marca la mejor época de validación en el gráfico de Accuracy.
    Guarda la figura si se proporciona `save_path`.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Historial de Entrenamiento — {model_name}",
                 fontsize=14, fontweight="bold")

    # --- Loss ---
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], color="#2196F3", label="Train", lw=1.8)
    ax.plot(epochs, history["val_loss"],   color="#F44336", label="Val",   lw=1.8, ls="--")
    ax.set_title("Cross-Entropy Loss"); ax.set_xlabel("Época"); ax.set_ylabel("Loss")
    ax.legend(); ax.grid(True, alpha=0.3)

    # --- Accuracy ---
    ax = axes[1]
    ax.plot(epochs, history["train_acc"], color="#2196F3", label="Train", lw=1.8)
    ax.plot(epochs, history["val_acc"],   color="#F44336", label="Val",   lw=1.8, ls="--")
    best_ep  = int(np.argmax(history["val_acc"])) + 1
    best_acc = max(history["val_acc"])
    ax.axvline(best_ep, color="#F44336", ls=":", alpha=0.7)
    ax.annotate(
        f" Mejor val\n {best_acc:.1f}% (é.{best_ep})",
        xy=(best_ep, best_acc), fontsize=8, color="#C62828",
    )
    ax.set_title("Accuracy (%)"); ax.set_xlabel("Época"); ax.set_ylabel("Acc (%)")
    ax.legend(); ax.grid(True, alpha=0.3)

    # --- Learning Rate ---
    ax = axes[2]
    ax.semilogy(epochs, history["lr"], color="#4CAF50", lw=1.8)
    ax.set_title("Learning Rate (log)"); ax.set_xlabel("Época"); ax.set_ylabel("LR")
    ax.grid(True, alpha=0.3, which="both")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [Plot] → {save_path}")
    plt.show(); plt.close()


@torch.no_grad()
def plot_confusion_matrix(
    model:       nn.Module,
    loader:      torch.utils.data.DataLoader,
    device:      torch.device,
    model_name:  str,
    class_names: list = None,
    save_path:   str  = None,
) -> np.ndarray:
    """
    Produce dos visualizaciones para el reporte:
      1. Heatmap 100×100 de la matriz de confusión.
      2. Gráfico de barras de accuracy por clase (ordenado).

    Imprime también las 10 clases con mayor tasa de error.

    Returns:
        cm: np.ndarray shape (100, 100)
    """
    class_names = class_names or [str(i) for i in range(NUM_CLASSES)]
    model.eval()
    all_preds, all_labels = [], []

    for imgs, labels in loader:
        logits = model(imgs.to(device, non_blocking=True))
        _, preds = logits.max(1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels, all_preds)

    # ---- Figura 1: Heatmap ----
    fig, ax = plt.subplots(figsize=(22, 20))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues", aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    ticks = np.arange(0, NUM_CLASSES, 10)
    ax.set_xticks(ticks); ax.set_xticklabels(ticks, fontsize=8)
    ax.set_yticks(ticks); ax.set_yticklabels(ticks, fontsize=8)
    ax.set_xlabel("Clase predicha", fontsize=12)
    ax.set_ylabel("Clase real",     fontsize=12)
    ax.set_title(f"Matriz de Confusión — {model_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [Plot] → {save_path}")
    plt.show(); plt.close()

    # ---- Figura 2: Accuracy por clase ----
    per_class_acc = 100.0 * cm.diagonal() / cm.sum(axis=1).clip(min=1)
    sorted_idx    = np.argsort(per_class_acc)
    colors        = [plt.cm.RdYlGn(v / 100) for v in per_class_acc[sorted_idx]]

    fig, ax = plt.subplots(figsize=(10, 22))
    ax.barh(range(NUM_CLASSES), per_class_acc[sorted_idx], color=colors, edgecolor="none")
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_yticklabels([class_names[i] for i in sorted_idx], fontsize=7)
    ax.axvline(per_class_acc.mean(), color="#C62828", ls="--",
               label=f"Promedio: {per_class_acc.mean():.1f}%")
    ax.set_xlabel("Accuracy (%)"); ax.set_xlim(0, 108)
    ax.set_title(f"Accuracy por Clase — {model_name}", fontsize=13, fontweight="bold")
    ax.legend(); ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    if save_path:
        bar_path = save_path.replace(".png", "_per_class.png")
        plt.savefig(bar_path, dpi=150, bbox_inches="tight")
        print(f"  [Plot] → {bar_path}")
    plt.show(); plt.close()

    # ---- Top-10 clases con mayor error ----
    print(f"\n  Clases con menor accuracy ({model_name}):")
    for rank, idx in enumerate(sorted_idx[:10], 1):
        confused_with = np.argsort(cm[idx])[::-1]
        confused_with = confused_with[confused_with != idx][0]
        print(
            f"    {rank:2d}. {class_names[idx]:<22s} "
            f"{per_class_acc[idx]:5.1f}%  "
            f"(confundida con: {class_names[confused_with]})"
        )

    return cm


# =============================================================================
# 8. BLOQUE COMPARTIDO: ConvBNReLU
# =============================================================================

class ConvBNReLU(nn.Sequential):
    """
    Bloque atómico: Conv2d(bias=False) → BatchNorm2d → ReLU.
    Usado en CNN 1 y CNN 2.
    """
    def __init__(
        self,
        in_c:        int,
        out_c:       int,
        kernel_size: int = 3,
        stride:      int = 1,
        padding:     int = 1,
    ):
        super().__init__(
            nn.Conv2d(in_c, out_c, kernel_size,
                      stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )


# =============================================================================
# 9. CNN 1 — VGG-LIKE BASELINE
# =============================================================================

class CNN1_Baseline(nn.Module):
    """
    CNN 1 — Baseline VGG-like para CIFAR-100.

    Propósito: línea base sin skip connections ni GAP. Permite medir el
    impacto de las mejoras introducidas en CNN 2 y CNN 3.

    Spatial flow (resolución → resolución):
        [B, 3, 32,32] → Block1+MaxPool → [B, 64, 16,16]
                       → Block2+MaxPool → [B,128,  8, 8]
                       → Block3+MaxPool → [B,256,  4, 4]
                       → Flatten        → [B, 4096]
                       → Dropout + FC   → [B,  512]
                       → Dropout + FC   → [B,  100]

    Parámetros: ~9.8M
    """
    def __init__(self, num_classes: int = 100):
        super().__init__()
        self.block1 = nn.Sequential(
            ConvBNReLU(3,   64),
            ConvBNReLU(64,  64),
            nn.MaxPool2d(2, 2),      # 32 → 16
            nn.Dropout2d(0.10),
        )
        self.block2 = nn.Sequential(
            ConvBNReLU(64,  128),
            ConvBNReLU(128, 128),
            nn.MaxPool2d(2, 2),      # 16 → 8
            nn.Dropout2d(0.10),
        )
        self.block3 = nn.Sequential(
            ConvBNReLU(128, 256),
            ConvBNReLU(256, 256),
            nn.MaxPool2d(2, 2),      # 8 → 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias,   0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.classifier(x)


# =============================================================================
# 10. CNN 2 — DEEP + GLOBAL AVERAGE POOLING
# =============================================================================

class CNN2_DeepGAP(nn.Module):
    """
    CNN 2 — Modelo más profundo con Global Average Pooling (GAP).

    Mejoras respecto a CNN 1:
      ① Cuarto bloque convolucional (512 filtros).
      ② GAP reemplaza Flatten+FC grande: reduce ~8M params y overfitting.
      ③ MaxPool solo en bloques 1-3; bloque 4 opera en resolución 4×4.
      ④ SGD+Nesterov+CosineAnnealingLR en lugar de Adam.
      ⑤ Augmentation más agresivo.

    Spatial flow:
        [B, 3, 32,32] → B1+Pool → [B, 64,16,16]
                       → B2+Pool → [B,128, 8, 8]
                       → B3+Pool → [B,256, 4, 4]
                       → B4      → [B,512, 4, 4]  (sin pool)
                       → GAP     → [B,512, 1, 1]
                       → Flat+FC → [B, 100]

    Parámetros: ~10.3M
    """
    def __init__(self, num_classes: int = 100):
        super().__init__()
        self.block1 = nn.Sequential(
            ConvBNReLU(3,    64),
            ConvBNReLU(64,   64),
            nn.MaxPool2d(2, 2),      # 32 → 16
            nn.Dropout2d(0.05),
        )
        self.block2 = nn.Sequential(
            ConvBNReLU(64,  128),
            ConvBNReLU(128, 128),
            nn.MaxPool2d(2, 2),      # 16 → 8
            nn.Dropout2d(0.10),
        )
        self.block3 = nn.Sequential(
            ConvBNReLU(128, 256),
            ConvBNReLU(256, 256),
            nn.MaxPool2d(2, 2),      # 8 → 4
            nn.Dropout2d(0.10),
        )
        self.block4 = nn.Sequential(
            ConvBNReLU(256, 512),
            ConvBNReLU(512, 512),
            # Sin MaxPool: conservamos la feature map 4×4
        )
        self.gap        = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias,   0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.gap(x)
        return self.classifier(x)


# =============================================================================
# 11. CNN 3 — RESNET-LIKE CON SKIP CONNECTIONS
# =============================================================================

class ResidualBlock(nn.Module):
    """
    Bloque residual básico para CIFAR (He et al., 2016).

    Estructura: Conv3×3 → BN → ReLU → Conv3×3 → BN → (+shortcut) → ReLU

    Si hay cambio de dimensión (stride > 1 o canales distintos), el shortcut
    usa una proyección 1×1 con BN para igualar la forma.
    """
    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        stride:       int = 1,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3,
            stride=stride, padding=1, bias=False,
        )
        self.bn1  = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3,
            stride=1, padding=1, bias=False,
        )
        self.bn2  = nn.BatchNorm2d(out_channels)

        # Proyección en shortcut cuando cambian canales o resolución
        needs_projection = (stride != 1) or (in_channels != out_channels)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if needs_projection else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class CNN3_ResNet(nn.Module):
    """
    CNN 3 — Arquitectura ResNet para CIFAR-100 (inspirada en ResNet-20).

    Decisiones de diseño clave:
      ① Stem 3×3 sin MaxPool: conserva la resolución 32×32 inicial
         (fundamental en imágenes pequeñas donde los MaxPools destruyen info).
      ② Solo 2 downsampling via stride=2 (32→16→8), no con MaxPool.
      ③ Skip connections: permiten mayor profundidad sin degradación del gradiente.
      ④ GAP al final: clasifica desde feature maps 8×8 con ~2.8M params.
      ⑤ Zero-init de la última BN de cada ResBlock (estabiliza el entrenamiento
         inicial; ver "Bag of Tricks for Training Deep Networks", He et al. 2018).
      ⑥ Entrenamiento con Mixup + label smoothing + CosineAnnealingLR.

    Spatial flow:
        [B, 3, 32,32] → Stem   → [B, 64, 32,32]
                       → Stage1 → [B, 64, 32,32]  (2×ResBlock, sin downsample)
                       → Stage2 → [B,128, 16,16]  (stride=2 en primer bloque)
                       → Stage3 → [B,256,  8, 8]  (stride=2 en primer bloque)
                       → GAP   → [B,256]
                       → FC    → [B,100]

    Parámetros: ~2.8M (compacto → menor riesgo de overfitting en CIFAR)
    """
    def __init__(self, num_classes: int = 100):
        super().__init__()

        # Stem: Conv3×3 sin downsampling ni MaxPool
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # Etapa 1: misma resolución, sin cambio de canales
        self.stage1 = nn.Sequential(
            ResidualBlock(64,  64),
            ResidualBlock(64,  64),
        )

        # Etapa 2: downsampling 32→16 en el primer bloque
        self.stage2 = nn.Sequential(
            ResidualBlock(64,  128, stride=2),
            ResidualBlock(128, 128),
        )

        # Etapa 3: downsampling 16→8 en el primer bloque
        self.stage3 = nn.Sequential(
            ResidualBlock(128, 256, stride=2),
            ResidualBlock(256, 256),
        )

        self.gap        = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias,   0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

        # Zero-init de la última BN de cada ResBlock (zero-init residual trick)
        for m in self.modules():
            if isinstance(m, ResidualBlock):
                nn.init.constant_(m.bn2.weight, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.gap(x)
        return self.classifier(x)


# =============================================================================
# 12. CONSTRUCTORES DE OPTIMIZADOR, SCHEDULER Y CRITERION
# =============================================================================

def build_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    """Instancia el optimizador según el diccionario de configuración."""
    name = config["optimizer"]
    lr   = config["lr"]
    wd   = config.get("weight_decay", 1e-4)
    if name == "Adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    elif name == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    elif name == "SGD":
        return torch.optim.SGD(
            model.parameters(), lr=lr,
            momentum=config.get("momentum", 0.9),
            weight_decay=wd,
            nesterov=config.get("nesterov", True),
        )
    raise ValueError(f"Optimizador desconocido: '{name}'")


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict):
    """Instancia el scheduler de LR según el diccionario de configuración."""
    name   = config["scheduler"]
    params = config.get("scheduler_params", {})
    if name == "CosineAnnealingLR":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, **params)
    elif name == "ReduceLROnPlateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **params)
    elif name == "MultiStepLR":
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, **params)
    elif name in (None, "None"):
        return None
    raise ValueError(f"Scheduler desconocido: '{name}'")


def build_criterion(config: dict) -> nn.Module:
    """CrossEntropyLoss con label smoothing opcional (PyTorch >= 1.10)."""
    return nn.CrossEntropyLoss(label_smoothing=config.get("label_smoothing", 0.0))


# =============================================================================
# 13. CONFIGURACIONES DE LOS 3 EXPERIMENTOS CNN
# =============================================================================

CNN1_CONFIG = {
    # --- Arquitectura ---
    "model_name":    "CNN 1 — VGG-like Baseline",
    "architecture":  "3×ConvBlock[64→128→256] + MaxPool×3 + Flatten + FC(4096→512→100)",
    "n_conv_blocks": 3,
    "filters":       "64, 128, 256",
    "kernel_size":   "3×3",
    "pooling":       "MaxPool2D(2×2) tras cada bloque",
    "activation":    "ReLU",
    "batch_norm":    True,
    "dropout":       True,
    "dropout_rate":  0.3,
    "skip_connections": False,
    # --- Optimización ---
    "optimizer":      "Adam",
    "lr":             1e-3,
    "weight_decay":   1e-4,
    "scheduler":      "ReduceLROnPlateau",
    "scheduler_params": {
        "mode": "min", "factor": 0.5, "patience": 10, "min_lr": 1e-6
    },
    # --- Entrenamiento ---
    "batch_size":    128,
    "epochs":        120,
    "augmentation":  "basic",
    "use_mixup":     False,
    "label_smoothing": 0.0,
    "early_stopping_patience": 30,
    "print_every":   20,
}

CNN2_CONFIG = {
    # --- Arquitectura ---
    "model_name":    "CNN 2 — Deep + GAP",
    "architecture":  "4×ConvBlock[64→128→256→512] + MaxPool×3 + GAP + FC(512→100)",
    "n_conv_blocks": 4,
    "filters":       "64, 128, 256, 512",
    "kernel_size":   "3×3",
    "pooling":       "MaxPool2D(2×2) en bloques 1-3; GAP al final",
    "activation":    "ReLU",
    "batch_norm":    True,
    "dropout":       True,
    "dropout_rate":  0.4,
    "skip_connections": False,
    # --- Optimización ---
    "optimizer":    "SGD",
    "lr":           0.1,
    "momentum":     0.9,
    "nesterov":     True,
    "weight_decay": 5e-4,
    "scheduler":    "CosineAnnealingLR",
    "scheduler_params": {"T_max": 200, "eta_min": 1e-6},
    # --- Entrenamiento ---
    "batch_size":    128,
    "epochs":        200,
    "augmentation":  "standard",
    "use_mixup":     False,
    "label_smoothing": 0.0,
    "early_stopping_patience": 35,
    "print_every":   25,
}

CNN3_CONFIG = {
    # --- Arquitectura ---
    "model_name":    "CNN 3 — ResNet-like (Skip Connections)",
    "architecture":  "Stem(64) + Stage1(64×2) + Stage2(128×2,s=2) + Stage3(256×2,s=2) + GAP + FC(100)",
    "n_conv_blocks": 7,    # stem + 2 por stage × 3 stages
    "filters":       "64 → 128 → 256",
    "kernel_size":   "3×3 (conv) + 1×1 (shortcut projection)",
    "pooling":       "Stride=2 en ResBlock (sin MaxPool); GAP final",
    "activation":    "ReLU",
    "batch_norm":    True,
    "dropout":       True,
    "dropout_rate":  0.3,
    "skip_connections": True,
    # --- Optimización ---
    "optimizer":    "SGD",
    "lr":           0.1,
    "momentum":     0.9,
    "nesterov":     True,
    "weight_decay": 5e-4,
    "scheduler":    "CosineAnnealingLR",
    "scheduler_params": {"T_max": 200, "eta_min": 1e-6},
    # --- Entrenamiento ---
    "batch_size":    128,
    "epochs":        200,
    "augmentation":  "strong",
    "use_mixup":     True,
    "mixup_alpha":   0.2,
    "label_smoothing": 0.1,
    "early_stopping_patience": 35,
    "print_every":   25,
}

# Registro centralizado: clave → (clase_modelo, config)
CNN_REGISTRY: dict = {
    "CNN_1": (CNN1_Baseline, CNN1_CONFIG),
    "CNN_2": (CNN2_DeepGAP,  CNN2_CONFIG),
    "CNN_3": (CNN3_ResNet,   CNN3_CONFIG),
}


# =============================================================================
# 14. RUNNER DE EXPERIMENTOS CNN
# =============================================================================

def run_cnn_experiment(
    experiment_key: str,
    use_amp:        bool = True,
) -> dict:
    """
    Ejecuta un experimento CNN de principio a fin:
      1. Construye DataLoaders con el nivel de augmentation del config.
      2. Instancia el modelo con semilla fijada y muestra estadísticas.
      3. Construye optimizador, scheduler y criterion desde el config.
      4. Llama a train_model() con EarlyStopping.
      5. Carga el mejor checkpoint y evalúa en test (UNA sola vez).
      6. Actualiza experiments_cnn con todos los resultados para el reporte.
      7. Genera y guarda los plots de historial y matriz de confusión.

    Args:
        experiment_key : "CNN_1", "CNN_2" o "CNN_3"
        use_amp        : activar AMP (recomendado en GPU; ignorado en CPU)

    Returns:
        history dict con listas de train/val loss y acc por época.

    Ejemplo de uso en Colab:
        history_cnn1 = run_cnn_experiment("CNN_1")
        history_cnn2 = run_cnn_experiment("CNN_2")
        history_cnn3 = run_cnn_experiment("CNN_3")
    """
    if experiment_key not in CNN_REGISTRY:
        raise ValueError(
            f"Clave inválida: '{experiment_key}'. "
            f"Opciones: {list(CNN_REGISTRY)}"
        )

    model_class, config = CNN_REGISTRY[experiment_key]
    exp        = experiments_cnn[experiment_key]
    model_id   = exp["model_id"]
    chk_path   = os.path.join(CHECKPOINTS_DIR, f"{experiment_key}_best.pth")
    plt_prefix = os.path.join(PLOTS_DIR,       experiment_key)

    print(f"\n{'#'*64}")
    print(f"#  EXPERIMENTO: {model_id}  —  {config['model_name']}")
    print(f"{'#'*64}")

    # ---- DataLoaders ----
    train_loader, val_loader, test_loader = build_dataloaders_cnn(
        augmentation=config["augmentation"],
        batch_size=config["batch_size"],
    )

    # ---- Modelo ----
    set_seed(SEED)
    model = model_class(num_classes=NUM_CLASSES).to(DEVICE)
    tp = count_total_params(model)
    trp = count_trainable_params(model)
    print(f"  Parámetros: {tp:,} total | {trp:,} entrenables")

    # ---- Optimización ----
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    criterion = build_criterion(config)
    es = EarlyStopping(
        patience=config["early_stopping_patience"],
        restore_best=True,
        verbose=False,
    )

    # ---- Entrenamiento ----
    history, best_val_acc, best_epoch = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        n_epochs=config["epochs"],
        device=DEVICE,
        checkpoint_path=chk_path,
        use_amp=use_amp,
        use_mixup=config.get("use_mixup", False),
        mixup_alpha=config.get("mixup_alpha", 0.2),
        early_stopping=es,
        print_every=config["print_every"],
    )

    # ---- Cargar mejor checkpoint ----
    ckpt = torch.load(chk_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"\n  [✓] Checkpoint cargado (época {ckpt['epoch']}, "
          f"val acc {ckpt['val_acc']:.2f}%)")

    # ---- Evaluación final (sin label smoothing para métricas correctas) ----
    criterion_eval = nn.CrossEntropyLoss()
    test_loss,  test_acc  = evaluate(model, test_loader,  criterion_eval, DEVICE)
    val_loss_f, val_acc_f = evaluate(model, val_loader,   criterion_eval, DEVICE)
    train_acc_final  = history["train_acc"][-1]
    train_loss_final = history["train_loss"][-1]

    print(f"\n  ┌─── RESULTADOS FINALES — {model_id} ──────────────")
    print(f"  │  Train acc  : {train_acc_final:.2f}%")
    print(f"  │  Val   acc  : {val_acc_f:.2f}%  (mejor época: {best_epoch})")
    print(f"  │  Test  acc  : {test_acc:.2f}%")
    umbral = "✅ Supera umbral (≥50%)" if test_acc >= 50.0 else "⚠️  Bajo umbral (<50%)"
    print(f"  └─── {umbral}")

    # ---- Actualizar diccionario del experimento (Tablas del reporte) ----
    exp.update({
        "architecture":      config["architecture"],
        "n_conv_blocks":     config["n_conv_blocks"],
        "filters_per_block": config["filters"],
        "kernel_size":       config["kernel_size"],
        "pooling":           config["pooling"],
        "activation":        config["activation"],
        "skip_connections":  config["skip_connections"],
        "batch_norm":        config["batch_norm"],
        "dropout":           config["dropout"],
        "dropout_rate":      config["dropout_rate"],
        "weight_decay":      config["weight_decay"],
        "optimizer":         config["optimizer"],
        "lr":                config["lr"],
        "batch_size":        config["batch_size"],
        "epochs":            len(history["train_loss"]),    # épocas reales (puede parar antes)
        "scheduler":         config["scheduler"],
        "data_augmentation": config["augmentation"],
        "acc_train":         round(train_acc_final,  2),
        "acc_val":           round(val_acc_f,         2),
        "acc_test":          round(test_acc,          2),
        "loss_train_final":  round(train_loss_final,  4),
        "loss_val_best":     round(val_loss_f,         4),
        "notes": (
            f"Mejor época: {best_epoch} | "
            f"Épocas totales: {len(history['train_loss'])} | "
            f"Mixup: {config.get('use_mixup', False)} | "
            f"Label smooth: {config.get('label_smoothing', 0.0)}"
        ),
    })

    # ---- Plots ----
    print("\n  Generando gráficas...")
    plot_training_history(
        history, model_name=model_id,
        save_path=f"{plt_prefix}_history.png",
    )
    plot_confusion_matrix(
        model, test_loader, DEVICE,
        model_name=model_id,
        class_names=CIFAR100_CLASSES,
        save_path=f"{plt_prefix}_cm.png",
    )

    return history


# =============================================================================
# 15. BLOQUE PRINCIPAL
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 64)
    print("  CIFAR-100 | Bloque 1 — CNN Entrenadas desde Cero")
    print("=" * 64)
    print(
        "\n  Para entrenar un modelo individualmente:\n"
        "    history = run_cnn_experiment('CNN_1')\n"
        "    history = run_cnn_experiment('CNN_2')\n"
        "    history = run_cnn_experiment('CNN_3')\n"
        "\n  Para ejecutar los 3 en secuencia, descomenta las líneas siguientes.\n"
    )

    # ---------- Descomenta los experimentos que quieras correr ----------
    # h1 = run_cnn_experiment("CNN_1", use_amp=True)
    # h2 = run_cnn_experiment("CNN_2", use_amp=True)
    # h3 = run_cnn_experiment("CNN_3", use_amp=True)

    # ---------- Reporte final al terminar los 3 ----------
    # print("\n\n" + "=" * 64)
    # print("  TABLA 1 — RESUMEN CNN DESDE CERO")
    # print("=" * 64)
    # print(render_table_cnn(experiments_cnn))
    # best = best_experiment(experiments_cnn)
    # print(f"\n  Mejor CNN: {best['model_id']} → Test acc: {best['acc_test']:.2f}%")
    # ----------------------------------------------------------------

    print("[Modo script] Sin experimentos ejecutados. Importa el módulo o")
    print("              usa run_cnn_experiment('CNN_X') directamente.")
