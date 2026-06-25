"""
CIFAR-100 | ESCOM — Bloque 2: Transfer Learning + Fine-Tuning
Modelos: EfficientNet-B0 · ResNet-50 · ConvNeXt-Tiny

Requiere (ejecutar en orden en Colab):
    %run cifar100_base_pipeline.py
    %run cifar100_cnn_models.py
    %run cifar100_tl_models.py

Tiempos estimados en T4:
    TL/FT 1 (EfficientNet-B0) : ~35-45 min
    TL/FT 2 (ResNet-50)        : ~50-60 min
    TL/FT 3 (ConvNeXt-Tiny)   : ~40-50 min
"""

# =============================================================================
# 0. IMPORTACIONES
# =============================================================================
import os
import torch
import torch.nn as nn
import torchvision.models as tvm
import matplotlib.pyplot as plt

# ---------- Pipeline base ----------
try:
    from cifar100_base_pipeline import (
        set_seed, DEVICE, SEED, NUM_CLASSES,
        build_dataloaders_tl,
        experiments_tl,
        render_table_tl,
        best_experiment,
        count_trainable_params,
        count_total_params,
    )
    print("[✓] cifar100_base_pipeline importado.")
except ImportError as e:
    print(f"[ERROR] {e}\n  ► Ejecuta primero: %run cifar100_base_pipeline.py")
    raise SystemExit(1)

# ---------- Motor de entrenamiento (Bloque 1) ----------
try:
    from cifar100_cnn_models import (
        train_model,
        evaluate,
        EarlyStopping,
        plot_confusion_matrix,
        CIFAR100_CLASSES,
        build_criterion,
    )
    print("[✓] cifar100_cnn_models importado.")
except ImportError as e:
    print(f"[ERROR] {e}\n  ► Ejecuta primero: %run cifar100_cnn_models.py")
    raise SystemExit(1)

CHECKPOINTS_DIR = "./checkpoints"
PLOTS_DIR       = "./plots"
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,       exist_ok=True)


# =============================================================================
# 1. CABEZA DE CLASIFICACIÓN ESTÁNDAR
# =============================================================================

def build_classifier_head(in_features: int, num_classes: int = 100) -> nn.Sequential:
    """
    Cabeza de clasificación para TL/FT:
    Dropout(0.3) → FC(in_features→512) → ReLU → BN(512) → Dropout(0.5) → FC(512→100)

    Justificación:
    - Dropout antes de la primera FC: regulariza antes de la reducción de dimensión.
    - BN después de ReLU: estabiliza la distribución de activaciones.
    - Dos capas: más capacidad que una sola FC, sin ser tan profunda como para overfitting.
    """
    return nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(512),
        nn.Dropout(p=0.5),
        nn.Linear(512, num_classes),
    )


# =============================================================================
# 2. UTILIDADES DE CONGELADO / DESCONGELADO
# =============================================================================

def freeze_all_except_head(model: nn.Module, head_attr: str) -> None:
    """
    Congela todos los parámetros del modelo EXCEPTO los de `head_attr`.

    Args:
        model    : modelo PyTorch con backbone + head.
        head_attr: nombre del atributo de la cabeza, ej. "classifier" o "fc".
    """
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(head_attr)


def unfreeze_by_prefix(model: nn.Module, prefixes: list[str]) -> None:
    """
    Descongela los parámetros cuyo nombre comienza con alguno de los prefijos.
    Los demás parámetros ya congelados quedan sin cambio.

    Args:
        model   : modelo PyTorch.
        prefixes: lista de prefijos, ej. ["features.6", "features.7", "features.8"].
    """
    for name, param in model.named_parameters():
        for prefix in prefixes:
            if name.startswith(prefix):
                param.requires_grad = True
                break


def print_trainable_summary(model: nn.Module, title: str = "") -> None:
    """Imprime un resumen de parámetros entrenables vs totales."""
    total     = count_total_params(model)
    trainable = count_trainable_params(model)
    frozen    = total - trainable
    if title:
        print(f"  [{title}]")
    print(f"    Total:      {total:>12,}")
    print(f"    Entrenables:{trainable:>12,}  ({100*trainable/total:.1f}%)")
    print(f"    Congelados: {frozen:>12,}  ({100*frozen/total:.1f}%)")


# =============================================================================
# 3. OPTIMIZER CON DISCRIMINATIVE LEARNING RATES
# =============================================================================

def build_disc_optimizer(
    model:          nn.Module,
    head_prefix:    str,
    late_prefixes:  list[str],
    lr_head:        float,
    lr_late:        float,
    lr_early:       float,
    weight_decay:   float = 1e-4,
) -> torch.optim.AdamW:
    """
    Construye AdamW con tres grupos de LR diferenciados:

      Grupo 1 — Cabeza (head_prefix)        : lr_head   (ej. 1e-4)
      Grupo 2 — Capas tardías del backbone  : lr_late   (ej. 1e-5)
      Grupo 3 — Capas tempranas del backbone: lr_early  (ej. 1e-6)

    Motivación (evitar olvido catastrófico):
    • Las capas tempranas aprenden características genéricas (bordes, texturas)
      compartidas entre ImageNet y CIFAR-100 → LR muy bajo para no destruirlas.
    • Las capas tardías aprenden características más específicas que necesitan
      adaptarse → LR moderado.
    • La cabeza es nueva y necesita converger desde cero → LR más alto.

    Solo los parámetros con requires_grad=True son incluidos en los grupos.
    """
    assigned   = set()
    head_params  = []
    late_params  = []
    early_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(head_prefix):
            head_params.append(param)
            assigned.add(name)
        else:
            for prefix in late_prefixes:
                if name.startswith(prefix):
                    late_params.append(param)
                    assigned.add(name)
                    break

    for name, param in model.named_parameters():
        if param.requires_grad and name not in assigned:
            early_params.append(param)

    groups = [{"params": head_params, "lr": lr_head}]
    if late_params:
        groups.append({"params": late_params, "lr": lr_late})
    if early_params:
        groups.append({"params": early_params, "lr": lr_early})

    print(f"  Grupos Discriminative LR:")
    print(f"    Head        : {len(head_params):4d} tensores → LR {lr_head:.0e}")
    if late_params:
        print(f"    Backbone (tardío): {len(late_params):4d} tensores → LR {lr_late:.0e}")
    if early_params:
        print(f"    Backbone (temprano): {len(early_params):4d} tensores → LR {lr_early:.0e}")

    return torch.optim.AdamW(groups, weight_decay=weight_decay)


# =============================================================================
# 4. CONSTRUCTORES DE MODELOS PREENTRENADOS
# =============================================================================

def build_model_for_tl(config: dict) -> tuple[nn.Module, int]:
    """
    Carga el modelo preentrenado en ImageNet, reemplaza la cabeza de
    clasificación por una adaptada a CIFAR-100 y lo mueve al DEVICE.

    Mantiene toda la arquitectura del backbone intacta para aprovechar
    al máximo las características preentrenadas.

    Returns:
        (model, in_features) — modelo listo y dimensión del vector de features.
    """
    base = config["base_model"]

    # ---- EfficientNet-B0 ----
    if base == "EfficientNet-B0":
        weights = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1
        model   = tvm.efficientnet_b0(weights=weights)
        in_feat = model.classifier[1].in_features          # 1280
        model.classifier = build_classifier_head(in_feat, NUM_CLASSES)

    # ---- ResNet-50 ----
    elif base == "ResNet-50":
        weights = tvm.ResNet50_Weights.IMAGENET1K_V2       # V2: más preciso que V1
        model   = tvm.resnet50(weights=weights)
        in_feat = model.fc.in_features                     # 2048
        model.fc = build_classifier_head(in_feat, NUM_CLASSES)

    # ---- ConvNeXt-Tiny ----
    elif base == "ConvNeXt-Tiny":
        weights = tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        model   = tvm.convnext_tiny(weights=weights)
        in_feat = model.classifier[2].in_features          # 768
        # Conservamos LayerNorm2d y Flatten preentrenados; añadimos nuestra cabeza
        model.classifier = nn.Sequential(
            model.classifier[0],                           # LayerNorm2d (pretrained)
            model.classifier[1],                           # Flatten     (pretrained)
            *build_classifier_head(in_feat, NUM_CLASSES),  # Nuestra cabeza
        )

    else:
        raise ValueError(f"Modelo base desconocido: '{base}'")

    total = count_total_params(model)
    print(f"  Modelo: {base} ({total:,} params totales) | Fuente: {weights}")
    return model.to(DEVICE), in_feat


# =============================================================================
# 5. VISUALIZACIÓN: HISTORIA COMBINADA TL + FT
# =============================================================================

def plot_tl_ft_history(
    history_tl: dict,
    history_ft: dict,
    model_name: str,
    save_path:  str = None,
) -> None:
    """
    Genera las curvas de entrenamiento TL+FT en una sola figura con:
    • Línea vertical verde que separa la etapa TL de la FT.
    • Etiquetas "TL" y "FT" sobre cada zona.
    • Loss, Accuracy y LR en subplots separados.
    """
    n_tl = len(history_tl["train_loss"])
    n_ft = len(history_ft["train_loss"])

    # Concatenar historias
    c_loss_tr = history_tl["train_loss"] + history_ft["train_loss"]
    c_loss_va = history_tl["val_loss"]   + history_ft["val_loss"]
    c_acc_tr  = history_tl["train_acc"]  + history_ft["train_acc"]
    c_acc_va  = history_tl["val_acc"]    + history_ft["val_acc"]
    c_lr      = history_tl["lr"]         + history_ft["lr"]
    epochs    = range(1, n_tl + n_ft + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Historial TL + FT — {model_name}", fontsize=14, fontweight="bold")

    data = [
        ("Cross-Entropy Loss", c_loss_tr, c_loss_va, False),
        ("Accuracy (%)",       c_acc_tr,  c_acc_va,  False),
        ("Learning Rate",      c_lr,      None,      True),
    ]

    for ax, (title, train_data, val_data, log_scale) in zip(axes, data):
        ax.plot(epochs, train_data, color="#2196F3", label="Train", lw=1.8)
        if val_data:
            ax.plot(epochs, val_data, color="#F44336", label="Val", lw=1.8, ls="--")
            best_ep  = max(range(n_tl, n_tl + n_ft), key=lambda i: c_acc_va[i]) + 1
            best_acc = max(c_acc_va[n_tl:])
            if title == "Accuracy (%)":
                ax.annotate(
                    f" Mejor FT\n {best_acc:.1f}%(é.{best_ep})",
                    xy=(best_ep, best_acc), fontsize=8, color="#C62828",
                )

        # Separador TL → FT
        ax.axvline(n_tl + 0.5, color="#4CAF50", ls="--", lw=1.5, alpha=0.8, label="TL→FT")

        # Etiquetas de zona usando coordenadas de ejes (y=0.97 = top)
        ax.text(n_tl * 0.5,         0.97, "◀ TL", transform=ax.get_xaxis_transform(),
                ha="center", va="top", color="#4CAF50", fontsize=8)
        ax.text(n_tl + n_ft * 0.5,  0.97, "FT ▶", transform=ax.get_xaxis_transform(),
                ha="center", va="top", color="#4CAF50", fontsize=8)

        if log_scale:
            ax.set_yscale("log")
        ax.set_title(title); ax.set_xlabel("Época")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [Plot] → {save_path}")
    plt.show(); plt.close()


# =============================================================================
# 6. CONFIGURACIONES DE LOS 3 EXPERIMENTOS TL/FT
# =============================================================================

TL1_CONFIG = {
    # --- Modelo base ---
    "base_model": "EfficientNet-B0",
    "weights":    "IMAGENET1K_V1",
    "input_size": 224,
    "head_attr":  "classifier",
    # --- Etapa TL (base congelada) ---
    "frozen_desc": "features[0-8] — stem + todos los bloques MBConv",
    "lr_tl":       1e-3,
    "epochs_tl":   15,
    "es_patience_tl": 8,
    # --- Etapa FT (descongelado parcial) ---
    "unfreeze_prefixes": ["features.6", "features.7", "features.8"],
    "unfrozen_desc":     "features[6-8] — 3 últimos MBConv blocks + head conv",
    "lr_ft_head":        1e-4,
    "lr_ft_backbone":    1e-5,
    "epochs_ft":         35,
    "es_patience_ft":    12,
    # --- Común ---
    "batch_size":      64,
    "weight_decay":    1e-4,
    "label_smoothing": 0.1,
    "augmentation":    "standard",
}

TL2_CONFIG = {
    # --- Modelo base ---
    "base_model": "ResNet-50",
    "weights":    "IMAGENET1K_V2",
    "input_size": 224,
    "head_attr":  "fc",
    # --- Etapa TL ---
    "frozen_desc": "conv1+bn1+layer1+layer2+layer3+layer4 — backbone completo",
    "lr_tl":       1e-3,
    "epochs_tl":   15,
    "es_patience_tl": 8,
    # --- Etapa FT ---
    "unfreeze_prefixes": ["layer3", "layer4"],
    "unfrozen_desc":     "layer3+layer4 — últimos 9 bloques bottleneck (15/16 capas profundas)",
    "lr_ft_head":        1e-4,
    "lr_ft_backbone":    1e-5,
    "epochs_ft":         30,
    "es_patience_ft":    12,
    # --- Común ---
    "batch_size":      64,
    "weight_decay":    1e-4,
    "label_smoothing": 0.1,
    "augmentation":    "standard",
}

TL3_CONFIG = {
    # --- Modelo base ---
    "base_model": "ConvNeXt-Tiny",
    "weights":    "IMAGENET1K_V1",
    "input_size": 224,
    "head_attr":  "classifier",
    # --- Etapa TL ---
    "frozen_desc": "features[0-7] — stem + 4 stages ConvNeXt",
    "lr_tl":       1e-3,
    "epochs_tl":   15,
    "es_patience_tl": 8,
    # --- Etapa FT ---
    "unfreeze_prefixes": ["features.6", "features.7"],
    "unfrozen_desc":     "features[6-7] — último downsample + stage 4 (3 bloques ConvNeXt)",
    "lr_ft_head":        1e-4,
    "lr_ft_backbone":    1e-5,
    "epochs_ft":         35,
    "es_patience_ft":    12,
    # --- Común ---
    "batch_size":      64,
    "weight_decay":    1e-4,
    "label_smoothing": 0.1,
    "augmentation":    "standard",
}

TL_REGISTRY: dict = {
    "TL_1": TL1_CONFIG,
    "TL_2": TL2_CONFIG,
    "TL_3": TL3_CONFIG,
}


# =============================================================================
# 7. RUNNER PRINCIPAL: run_tl_experiment()
# =============================================================================

def run_tl_experiment(
    experiment_key: str,
    use_amp:        bool = True,
) -> tuple[dict, dict]:
    """
    Ejecuta un experimento TL+FT completo en dos etapas:

      ETAPA 1 — Transfer Learning (base congelada):
        Solo la cabeza de clasificación entrena. LR alto (1e-3).
        Warm-up rápido que lleva la cabeza a un estado razonable antes de FT.

      ETAPA 2 — Fine-Tuning (últimas capas descongeladas):
        Se descongelan los últimos N bloques del backbone.
        Discriminative LR: head > late_backbone >> early_backbone.
        Protege las representaciones genéricas de capas tempranas.

    Args:
        experiment_key : "TL_1", "TL_2" o "TL_3"
        use_amp        : AMP para velocidad en GPU (recomendado)

    Returns:
        (history_tl, history_ft)

    Ejemplo:
        h_tl1, h_ft1 = run_tl_experiment("TL_1")
        h_tl2, h_ft2 = run_tl_experiment("TL_2")
        h_tl3, h_ft3 = run_tl_experiment("TL_3")
    """
    if experiment_key not in TL_REGISTRY:
        raise ValueError(f"Clave inválida: '{experiment_key}'. Opciones: {list(TL_REGISTRY)}")

    config  = TL_REGISTRY[experiment_key]
    exp     = experiments_tl[experiment_key]
    model_id = exp["model_id"]
    chk_tl  = os.path.join(CHECKPOINTS_DIR, f"{experiment_key}_tl_best.pth")
    chk_ft  = os.path.join(CHECKPOINTS_DIR, f"{experiment_key}_ft_best.pth")
    plt_pfx = os.path.join(PLOTS_DIR,       experiment_key)

    print(f"\n{'#'*64}")
    print(f"#  EXPERIMENTO: {model_id}  —  {config['base_model']}")
    print(f"{'#'*64}")

    # ---- DataLoaders ----
    train_loader, val_loader, test_loader = build_dataloaders_tl(
        input_size=config["input_size"],
        batch_size=config["batch_size"],
    )

    # ---- Modelo ----
    set_seed(SEED)
    model, in_features = build_model_for_tl(config)
    criterion          = build_criterion(config)
    criterion_eval     = nn.CrossEntropyLoss()  # sin label smoothing para evaluación

    # ──────────────────────────────────────────────────────────────────
    #  ETAPA 1: TRANSFER LEARNING — base congelada, solo cabeza entrena
    # ──────────────────────────────────────────────────────────────────
    print(f"\n  {'─'*58}")
    print(f"  ETAPA 1/2: Transfer Learning (base congelada)")
    print(f"  {'─'*58}")
    print(f"  Congelado: {config['frozen_desc']}")

    freeze_all_except_head(model, config["head_attr"])
    print_trainable_summary(model, "Etapa TL")
    n_trainable_tl = count_trainable_params(model)

    optimizer_tl = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config["lr_tl"],
        weight_decay=config["weight_decay"],
    )
    scheduler_tl = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_tl, T_max=config["epochs_tl"], eta_min=1e-6,
    )
    es_tl = EarlyStopping(patience=config["es_patience_tl"], restore_best=True)

    history_tl, best_val_tl, best_epoch_tl = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer_tl,
        scheduler=scheduler_tl,
        criterion=criterion,
        n_epochs=config["epochs_tl"],
        device=DEVICE,
        checkpoint_path=chk_tl,
        use_amp=use_amp,
        use_mixup=False,
        early_stopping=es_tl,
        print_every=3,
    )

    acc_train_tl = history_tl["train_acc"][-1]
    acc_val_tl   = best_val_tl
    print(f"\n  Resultados TL: Train {acc_train_tl:.2f}% | Val {acc_val_tl:.2f}%")

    # ──────────────────────────────────────────────────────────────────
    #  ETAPA 2: FINE-TUNING — últimas capas descongeladas, Disc. LR
    # ──────────────────────────────────────────────────────────────────
    print(f"\n  {'─'*58}")
    print(f"  ETAPA 2/2: Fine-Tuning (capas descongeladas)")
    print(f"  {'─'*58}")
    print(f"  Descongelado: {config['unfrozen_desc']}")

    # Cargar mejor checkpoint TL como punto de partida del FT
    ckpt = torch.load(chk_tl, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])

    # Descongelar capas tardías del backbone
    unfreeze_by_prefix(model, config["unfreeze_prefixes"])
    print_trainable_summary(model, "Etapa FT")
    n_trainable_ft = count_trainable_params(model)

    optimizer_ft = build_disc_optimizer(
        model=model,
        head_prefix=config["head_attr"],
        late_prefixes=config["unfreeze_prefixes"],
        lr_head=config["lr_ft_head"],
        lr_late=config["lr_ft_backbone"],
        lr_early=config["lr_ft_backbone"] * 0.1,
        weight_decay=config["weight_decay"],
    )
    scheduler_ft = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_ft, T_max=config["epochs_ft"], eta_min=1e-7,
    )
    es_ft = EarlyStopping(patience=config["es_patience_ft"], restore_best=True)

    history_ft, best_val_ft, best_epoch_ft = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer_ft,
        scheduler=scheduler_ft,
        criterion=criterion,
        n_epochs=config["epochs_ft"],
        device=DEVICE,
        checkpoint_path=chk_ft,
        use_amp=use_amp,
        use_mixup=False,
        early_stopping=es_ft,
        print_every=5,
    )

    # ---- Cargar mejor checkpoint FT ----
    ckpt_ft = torch.load(chk_ft, map_location=DEVICE)
    model.load_state_dict(ckpt_ft["model_state_dict"])

    # ---- Evaluación final (una sola vez sobre test) ----
    test_loss,  test_acc  = evaluate(model, test_loader, criterion_eval, DEVICE)
    val_loss_f, val_acc_f = evaluate(model, val_loader,  criterion_eval, DEVICE)
    train_acc_final  = history_ft["train_acc"][-1]
    train_loss_final = history_ft["train_loss"][-1]

    mejora_ft = val_acc_f - acc_val_tl
    print(f"\n  ┌─── RESULTADOS FINALES — {model_id} ──────────────")
    print(f"  │  Val TL  : {acc_val_tl:.2f}%  (base congelada)")
    print(f"  │  Val FT  : {val_acc_f:.2f}%  (+{mejora_ft:.2f}% con Fine-Tuning)")
    print(f"  │  Train   : {train_acc_final:.2f}%")
    print(f"  │  Test    : {test_acc:.2f}%")
    umbral = "✅ Supera umbral (≥75%)" if test_acc >= 75.0 else "⚠️  Bajo umbral (<75%)"
    print(f"  └─── {umbral}")

    # ---- Actualizar diccionario del experimento ----
    exp.update({
        "base_model":       config["base_model"],
        "pretrained_source": f"torchvision {config['weights']}",
        "input_size":       config["input_size"],
        "frozen_layers":    config["frozen_desc"],
        "unfrozen_layers":  config["unfrozen_desc"],
        "classifier_head":  f"Dropout(0.3)→FC({in_features}→512)→ReLU→BN→Dropout(0.5)→FC(512→100)",
        "n_trainable_tl":   n_trainable_tl,
        "n_trainable_ft":   n_trainable_ft,
        "n_total_params":   count_total_params(model),
        "optimizer":        "AdamW",
        "lr_tl":            config["lr_tl"],
        "lr_ft":            config["lr_ft_head"],
        "lr_strategy_ft":   (
            f"Discriminative: "
            f"head={config['lr_ft_head']:.0e}, "
            f"backbone_tardío={config['lr_ft_backbone']:.0e}, "
            f"backbone_temprano={config['lr_ft_backbone']*0.1:.0e}"
        ),
        "batch_size":       config["batch_size"],
        "epochs_tl":        len(history_tl["train_acc"]),
        "epochs_ft":        len(history_ft["train_acc"]),
        "scheduler_tl":     f"CosineAnnealingLR(T_max={config['epochs_tl']})",
        "scheduler_ft":     f"CosineAnnealingLR(T_max={config['epochs_ft']})",
        "weight_decay":     config["weight_decay"],
        "data_augmentation": config["augmentation"],
        "acc_train_tl":     round(acc_train_tl,   2),
        "acc_val_tl":       round(acc_val_tl,      2),
        "acc_train":        round(train_acc_final, 2),
        "acc_val":          round(val_acc_f,        2),
        "acc_test":         round(test_acc,         2),
        "loss_train_final": round(train_loss_final, 4),
        "loss_val_best":    round(val_loss_f,        4),
        "notes": (
            f"TL: {acc_val_tl:.2f}% val → FT: {val_acc_f:.2f}% val "
            f"(+{mejora_ft:.2f}%). "
            f"Mejor FT época: {best_epoch_ft}. "
            f"Descongelado: {config['unfrozen_desc']}"
        ),
    })

    # ---- Plots ----
    print("\n  Generando gráficas...")
    plot_tl_ft_history(
        history_tl, history_ft, model_name=model_id,
        save_path=f"{plt_pfx}_history.png",
    )
    plot_confusion_matrix(
        model, test_loader, DEVICE,
        model_name=model_id,
        class_names=CIFAR100_CLASSES,
        save_path=f"{plt_pfx}_cm.png",
    )

    return history_tl, history_ft


# =============================================================================
# 8. BLOQUE PRINCIPAL
# =============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 64)
    print("  CIFAR-100 | Bloque 2 — Transfer Learning + Fine-Tuning")
    print("=" * 64)
    print(
        "\n  Para entrenar un modelo individualmente:\n"
        "    h_tl, h_ft = run_tl_experiment('TL_1')   # EfficientNet-B0\n"
        "    h_tl, h_ft = run_tl_experiment('TL_2')   # ResNet-50\n"
        "    h_tl, h_ft = run_tl_experiment('TL_3')   # ConvNeXt-Tiny\n\n"
        "  Ver tabla TL/FT al terminar los 3:\n"
        "    print(render_table_tl(experiments_tl))\n"
    )
    print("[Modo script] Importa el módulo o usa run_tl_experiment('TL_X').")
