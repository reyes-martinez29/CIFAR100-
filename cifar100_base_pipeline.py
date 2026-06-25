# =============================================================================
# CIFAR-100 Classification | ESCOM — Redes Neuronales y Aprendizaje Profundo
# FASE 2: Pipeline de Datos Reproducible
# FASE 3: Plantillas de Registro y Reporte
#
# Autor  : (tu nombre)
# Fecha  : (fecha de entrega)
# Framework: PyTorch >= 2.0 | torchvision >= 0.15
# Hardware : GPU recomendada (Colab T4/A100)
# Seed   : 42
# =============================================================================

# ----------------------------
# 0. IMPORTACIONES
# ----------------------------
import os
import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split

# =============================================================================
# FASE 2 — SECCIÓN 2.1: REPRODUCIBILIDAD
# =============================================================================

SEED = 42

def set_seed(seed: int = SEED) -> None:
    """
    Fija TODAS las fuentes de aleatoriedad del entorno de ejecución.
    Debe llamarse UNA VEZ al inicio de cualquier notebook/script.
    
    - random      : funciones built-in de Python
    - numpy       : operaciones numéricas
    - torch       : operaciones CPU
    - torch.cuda  : operaciones GPU (todas las GPUs disponibles)
    - PYTHONHASHSEED : reproducibilidad de hashes de strings
    - cudnn.deterministic : garantiza operaciones conv reproducibles
    - cudnn.benchmark     : desactivar para reproducibilidad (sacrifica velocidad)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)               # multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"[✓] Semilla aleatoria fijada en: {seed}")

set_seed(SEED)


# =============================================================================
# FASE 2 — SECCIÓN 2.2: CONFIGURACIÓN DEL DISPOSITIVO
# =============================================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[✓] Dispositivo de cómputo: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"    GPU : {torch.cuda.get_device_name(0)}")
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"    VRAM: {vram:.1f} GB")
else:
    print("    ADVERTENCIA: sin GPU. El entrenamiento será lento.")


# =============================================================================
# FASE 2 — SECCIÓN 2.3: CONSTANTES GLOBALES
# =============================================================================

# ---------- Estadísticas de normalización ----------
# Para CNN desde cero: se usan las estadísticas reales de CIFAR-100
# (precalculadas sobre el conjunto de entrenamiento completo)
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD  = (0.2675, 0.2565, 0.2761)

# Para Transfer Learning: se usan las estadísticas de ImageNet,
# ya que los pesos preentrenados asumen esa distribución de entrada.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# ---------- Configuración de datos ----------
DATA_ROOT       = "./data"
VAL_RATIO       = 0.10     # 10 % del train → validación (estratificado)
NUM_CLASSES     = 100

# ---------- Hiperparámetros de DataLoader ----------
BATCH_SIZE_CNN  = 128       # Para modelos CNN desde cero (imágenes 32×32)
BATCH_SIZE_TL   = 64        # Para TL/FT (imágenes 224×224, mayor costo de memoria)
NUM_WORKERS     = 0         # Ajustar según núcleos disponibles (0 en Colab suele ir bien)

# ---------- Tamaño de entrada para TL ----------
TL_INPUT_SIZE   = 224       # Estándar ImageNet; ajusta a 128 si la VRAM es limitada


# =============================================================================
# FASE 2 — SECCIÓN 2.4: CLASE AUXILIAR SubsetWithTransform
# =============================================================================

class SubsetWithTransform(Dataset):
    """
    Wrapper que aplica una transformación específica a un subconjunto de índices
    de un dataset base (que debe tener transform=None para devolver PIL Images).

    Motivación: torch.utils.data.Subset hereda el transform del dataset padre,
    lo que impide usar augmentation en train y solo normalización en val/test
    sobre la misma partición. Esta clase resuelve ese problema limpiamente.

    Uso:
        base = CIFAR100(transform=None)
        train_set = SubsetWithTransform(base, train_idx, transform=transform_train)
        val_set   = SubsetWithTransform(base, val_idx,   transform=transform_val)
    """
    def __init__(
        self,
        base_dataset: Dataset,
        indices: np.ndarray,
        transform: transforms.Compose = None,
    ):
        self.base_dataset = base_dataset
        self.indices      = indices
        self.transform    = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        img, label = self.base_dataset[self.indices[idx]]
        if self.transform is not None:
            img = self.transform(img)
        return img, label


# =============================================================================
# FASE 2 — SECCIÓN 2.5: TRANSFORMACIONES DE DATA AUGMENTATION
# =============================================================================

# ---------------------------------------------------------------------------
# CNN DESDE CERO — Tres niveles de augmentation (uno por modelo)
# ---------------------------------------------------------------------------

# CNN 1 — Baseline: augmentation mínimo para ver el comportamiento base
transform_train_cnn_basic = transforms.Compose([
    transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
])

# CNN 2 — Estándar: incluye ColorJitter + RandomErasing
transform_train_cnn_standard = transforms.Compose([
    transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    # RandomErasing actúa sobre tensores; escala pequeña para no destruir info en 32×32
    transforms.RandomErasing(p=0.5, scale=(0.02, 0.20), ratio=(0.3, 3.3), value=0),
])

# CNN 3 — Fuerte: AutoAugment (política CIFAR10 adaptable a CIFAR-100) + Erasing
# Nota: AutoAugment requiere torchvision >= 0.11
transform_train_cnn_strong = transforms.Compose([
    transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.AutoAugment(policy=transforms.AutoAugmentPolicy.CIFAR10),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    transforms.RandomErasing(p=0.5, scale=(0.02, 0.15), ratio=(0.3, 3.3), value=0),
])

# Transformación compartida para validación y test — SIN augmentation
transform_val_test_cnn = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
])

# ---------------------------------------------------------------------------
# TRANSFER LEARNING / FINE-TUNING — Normalización ImageNet + resize a 224×224
# ---------------------------------------------------------------------------

transform_train_tl = transforms.Compose([
    # Redimensionamos ligeramente mayor para dar margen al crop aleatorio
    transforms.Resize(int(TL_INPUT_SIZE * 1.15)),
    transforms.RandomCrop(TL_INPUT_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
    transforms.RandomRotation(degrees=15),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    transforms.RandomErasing(p=0.4, scale=(0.02, 0.20), ratio=(0.3, 3.3), value=0),
])

transform_val_test_tl = transforms.Compose([
    transforms.Resize(TL_INPUT_SIZE),
    transforms.CenterCrop(TL_INPUT_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


# =============================================================================
# FASE 2 — SECCIÓN 2.6: DESCARGA Y CONSTRUCCIÓN DE DATALOADERS
# =============================================================================

def _build_base_and_test(
    test_transform: transforms.Compose,
) -> tuple:
    """
    Descarga CIFAR-100 (si no está en DATA_ROOT) y devuelve:
      - base_dataset : dataset completo de train con transform=None (PIL Images)
      - test_dataset : dataset de test con test_transform aplicado
      - targets      : array numpy con las etiquetas de train (para split estratificado)
    """
    os.makedirs(DATA_ROOT, exist_ok=True)

    # Dataset base de train SIN transform → devuelve PIL Images
    base_dataset = torchvision.datasets.CIFAR100(
        root=DATA_ROOT, train=True, download=True, transform=None
    )
    test_dataset = torchvision.datasets.CIFAR100(
        root=DATA_ROOT, train=False, download=True, transform=test_transform
    )
    targets = np.array(base_dataset.targets)
    return base_dataset, test_dataset, targets


def build_dataloaders_cnn(
    augmentation: str = "standard",
    batch_size: int = BATCH_SIZE_CNN,
    num_workers: int = NUM_WORKERS,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Construye los DataLoaders para CNN desde cero con imágenes 32×32.

    Args:
        augmentation: "basic" | "standard" | "strong"  (elige el transform de train)
        batch_size  : tamaño de batch (default 128)
        num_workers : workers del DataLoader

    Returns:
        (train_loader, val_loader, test_loader)
    """
    aug_map = {
        "basic":    transform_train_cnn_basic,
        "standard": transform_train_cnn_standard,
        "strong":   transform_train_cnn_strong,
    }
    assert augmentation in aug_map, f"augmentation debe ser uno de: {list(aug_map)}"
    train_transform = aug_map[augmentation]

    base_dataset, test_dataset, targets = _build_base_and_test(transform_val_test_cnn)

    # Partición estratificada: respeta la distribución de las 100 clases
    train_idx, val_idx = train_test_split(
        np.arange(len(targets)),
        test_size=VAL_RATIO,
        stratify=targets,
        random_state=SEED,
    )

    train_set = SubsetWithTransform(base_dataset, train_idx, transform=train_transform)
    val_set   = SubsetWithTransform(base_dataset, val_idx,   transform=transform_val_test_cnn)

    g = torch.Generator()
    g.manual_seed(SEED)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
        worker_init_fn=lambda wid: np.random.seed(SEED + wid),
        generator=g,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    print(
        f"[CNN DataLoaders | aug={augmentation}] "
        f"Train: {len(train_set):,} | Val: {len(val_set):,} | Test: {len(test_dataset):,}"
    )
    return train_loader, val_loader, test_loader


def build_dataloaders_tl(
    input_size: int = TL_INPUT_SIZE,
    batch_size: int = BATCH_SIZE_TL,
    num_workers: int = NUM_WORKERS,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Construye los DataLoaders para Transfer Learning con imágenes
    redimensionadas a `input_size × input_size`.

    Normalización: estadísticas de ImageNet (requeridas por modelos preentrenados).

    Args:
        input_size  : tamaño al que se redimensionan las imágenes (default 224)
        batch_size  : tamaño de batch (default 64; reducir a 32 si hay OOM)
        num_workers : workers del DataLoader

    Returns:
        (train_loader, val_loader, test_loader)
    """
    # Construimos transforms con el input_size especificado
    _train_tl = transforms.Compose([
        transforms.Resize(int(input_size * 1.15)),
        transforms.RandomCrop(input_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.4, scale=(0.02, 0.20), ratio=(0.3, 3.3), value=0),
    ])
    _val_tl = transforms.Compose([
        transforms.Resize(input_size),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    base_dataset, test_dataset, targets = _build_base_and_test(_val_tl)

    train_idx, val_idx = train_test_split(
        np.arange(len(targets)),
        test_size=VAL_RATIO,
        stratify=targets,
        random_state=SEED,
    )

    train_set = SubsetWithTransform(base_dataset, train_idx, transform=_train_tl)
    val_set   = SubsetWithTransform(base_dataset, val_idx,   transform=_val_tl)

    # Reconstruimos test_dataset con el transform correcto para este input_size
    test_dataset = torchvision.datasets.CIFAR100(
        root=DATA_ROOT, train=False, download=False, transform=_val_tl
    )

    g = torch.Generator()
    g.manual_seed(SEED)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
        worker_init_fn=lambda wid: np.random.seed(SEED + wid),
        generator=g,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    print(
        f"[TL DataLoaders | size={input_size}] "
        f"Train: {len(train_set):,} | Val: {len(val_set):,} | Test: {len(test_dataset):,}"
    )
    return train_loader, val_loader, test_loader


# =============================================================================
# FASE 2 — SECCIÓN 2.7: VERIFICACIÓN RÁPIDA DE SHAPES Y NORMALIZACIÓN
# =============================================================================

def verify_dataloaders(verbose: bool = True) -> None:
    """
    Descarga datos y verifica shapes de batches CNN y TL.
    Útil para confirmar que el pipeline funciona antes de entrenar.
    """
    print("\n--- Verificación CNN DataLoaders ---")
    tl_cnn, vl_cnn, tel_cnn = build_dataloaders_cnn(augmentation="standard", batch_size=64)
    imgs, labels = next(iter(tl_cnn))
    assert imgs.shape == (64, 3, 32, 32), f"Shape incorrecto: {imgs.shape}"
    assert labels.shape == (64,)
    assert labels.max() < NUM_CLASSES
    if verbose:
        print(f"  Batch train CNN → imgs: {imgs.shape}  labels: {labels.shape}")
        print(f"  Rango píxeles (normalizado): [{imgs.min():.2f}, {imgs.max():.2f}]")

    print("\n--- Verificación TL DataLoaders ---")
    tl_tl, vl_tl, tel_tl = build_dataloaders_tl(input_size=224, batch_size=16)
    imgs_tl, labels_tl = next(iter(tl_tl))
    assert imgs_tl.shape == (16, 3, 224, 224), f"Shape incorrecto: {imgs_tl.shape}"
    if verbose:
        print(f"  Batch train TL  → imgs: {imgs_tl.shape}  labels: {labels_tl.shape}")
        print(f"  Rango píxeles (normalizado): [{imgs_tl.min():.2f}, {imgs_tl.max():.2f}]")

    print("\n[✓] Pipeline de datos verificado correctamente.")


# =============================================================================
# FASE 3 — SECCIÓN 3.1: PLANTILLAS DE REGISTRO DE EXPERIMENTOS
# =============================================================================

def empty_experiment_cnn(model_id: str) -> dict:
    """
    Devuelve un diccionario vacío con TODOS los campos requeridos por la
    Tabla 1 del trabajo (CNN desde cero). Llenar tras cada experimento.

    Campos obligatorios para la tabla:
        Modelo | Arquitectura | DA | BatchNorm | Dropout | Optimizador |
        LR | Batch | Épocas | Acc.train | Acc.val | Acc.test
    """
    return {
        # --- Identificación ---
        "model_id":         model_id,   # "CNN 1", "CNN 2", "CNN 3"
        # --- Arquitectura ---
        "architecture":     "",         # ej. "5×ConvBlock[64→512] + GAP + FC(100)"
        "n_conv_blocks":    None,       # int: número de bloques convolucionales
        "filters_per_block":"",         # ej. "[64, 128, 256, 512]"
        "kernel_size":      "",         # ej. "3×3"
        "pooling":          "",         # ej. "MaxPool2D(2×2)" | "Stride Conv" | "GAP"
        "activation":       "",         # ej. "ReLU" | "GELU"
        "skip_connections": False,      # bool: usa residual/skip connections
        # --- Regularización ---
        "batch_norm":       False,      # bool
        "dropout":          False,      # bool
        "dropout_rate":     None,       # float, ej. 0.4 | None si no aplica
        "weight_decay":     None,       # float, ej. 1e-4
        # --- Optimización ---
        "optimizer":        "",         # ej. "SGD+momentum(0.9)" | "AdamW"
        "lr":               None,       # float: learning rate inicial
        "batch_size":       None,       # int
        "epochs":           None,       # int
        "scheduler":        "",         # ej. "CosineAnnealingLR" | "ReduceLROnPlateau" | "None"
        # --- Data Augmentation ---
        "data_augmentation":"",         # ej. "RandomCrop, HFlip, ColorJitter, RandomErasing"
        # --- Resultados ---
        "acc_train":        None,       # float [0-100], epoch con mejor val
        "acc_val":          None,       # float [0-100], mejor accuracy en val
        "acc_test":         None,       # float [0-100], EVALUADO UNA SOLA VEZ al final
        "loss_train_final": None,       # float: loss de entrenamiento (última época)
        "loss_val_best":    None,       # float: loss de validación en mejor época
        # --- Observaciones ---
        "notes":            "",         # señales de overfitting/underfitting, etc.
    }


def empty_experiment_tl(model_id: str) -> dict:
    """
    Devuelve un diccionario vacío con TODOS los campos requeridos por la
    Tabla 2 del trabajo (Transfer Learning + Fine-Tuning). Llenar tras cada experimento.

    Campos obligatorios para la tabla:
        Modelo | Base | Input | Congeladas | Descongeladas | Opt. |
        LR TL | LR FT | Batch | Ep.TL | Ep.FT | Acc.train | Acc.val | Acc.test
    """
    return {
        # --- Identificación ---
        "model_id":           model_id, # "TL/FT 1", "TL/FT 2", "TL/FT 3"
        # --- Modelo base ---
        "base_model":         "",       # ej. "EfficientNet-B0" | "ResNet-50"
        "pretrained_source":  "",       # ej. "torchvision ImageNet-1k (IMAGENET1K_V1)"
        "input_size":         None,     # int: tamaño de entrada, ej. 224
        # --- Capas ---
        "frozen_layers":      "",       # descripción capas congeladas en etapa TL
        "unfrozen_layers":    "",       # descripción capas descongeladas en etapa FT
        "classifier_head":    "",       # ej. "GAP→Dropout(0.3)→FC(512)→ReLU→BN→Dropout(0.5)→FC(100)"
        "n_trainable_tl":     None,     # int: parámetros entrenables en etapa TL
        "n_trainable_ft":     None,     # int: parámetros entrenables en etapa FT
        "n_total_params":     None,     # int: parámetros totales del modelo
        # --- Optimización ---
        "optimizer":          "",       # ej. "AdamW"
        "lr_tl":              None,     # float: LR en etapa Transfer Learning
        "lr_ft":              None,     # float: LR base en etapa Fine-Tuning
        "lr_strategy_ft":     "",       # ej. "Discriminative LR (×0.1 por bloque)" | "LR uniforme"
        "batch_size":         None,     # int (mismo para TL y FT)
        "epochs_tl":          None,     # int: épocas de Transfer Learning
        "epochs_ft":          None,     # int: épocas de Fine-Tuning
        "scheduler_tl":       "",       # ej. "CosineAnnealingLR(T_max=15)"
        "scheduler_ft":       "",       # ej. "CosineAnnealingLR(T_max=30)"
        # --- Regularización y DA ---
        "weight_decay":       None,     # float
        "data_augmentation":  "",       # ej. "Resize(256)→RandomCrop(224), HFlip, ColorJitter, RandomErasing"
        # --- Resultados ---
        "acc_train_tl":       None,     # float: acc train al FINAL de etapa TL
        "acc_val_tl":         None,     # float: acc val al FINAL de etapa TL
        "acc_train":          None,     # float: acc train al FINAL de etapa FT (o TL si no hay FT)
        "acc_val":            None,     # float: mejor acc val (toda la experimentación)
        "acc_test":           None,     # float: EVALUADO UNA SOLA VEZ al final
        "loss_train_final":   None,     # float
        "loss_val_best":      None,     # float
        # --- Observaciones ---
        "notes":              "",       # qué capas se descongelaron y por qué, señales de OVF
    }


# Inicialización de los 6 registros de experimentos
experiments_cnn: dict[str, dict] = {
    "CNN_1": empty_experiment_cnn("CNN 1"),
    "CNN_2": empty_experiment_cnn("CNN 2"),
    "CNN_3": empty_experiment_cnn("CNN 3"),
}

experiments_tl: dict[str, dict] = {
    "TL_1": empty_experiment_tl("TL/FT 1"),
    "TL_2": empty_experiment_tl("TL/FT 2"),
    "TL_3": empty_experiment_tl("TL/FT 3"),
}


# =============================================================================
# FASE 3 — SECCIÓN 3.2: FUNCIONES DE GENERACIÓN DE TABLAS MARKDOWN
# =============================================================================

def _fmt(val, fmt: str = ".2f", suffix: str = "%", none_str: str = "—") -> str:
    """Helper: formatea un valor numérico o devuelve none_str si es None."""
    if val is None:
        return none_str
    return f"{val:{fmt}}{suffix}"

def _bool_mark(val) -> str:
    """Helper: True → ✓, False → ✗, None → —"""
    if val is None:
        return "—"
    return "✓" if val else "✗"


def render_table_cnn(experiments: dict) -> str:
    """
    Genera la Tabla 1 obligatoria para CNN desde cero en formato Markdown.
    Copia y pega la salida directamente en tu reporte.
    """
    header = (
        "| Modelo | Arquitectura resumida | DA | BatchNorm | Dropout | "
        "Optimizador | LR | Batch | Épocas | Acc. train | Acc. val | Acc. test |\n"
        "|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|"
    )
    rows = []
    for e in experiments.values():
        da  = _bool_mark(bool(e["data_augmentation"]))
        bn  = _bool_mark(e["batch_norm"])
        dr  = f"✓ ({e['dropout_rate']})" if e["dropout"] else "✗"
        lr  = _fmt(e["lr"], ".0e", "", "—")
        row = (
            f"| **{e['model_id']}** "
            f"| {e['architecture'] or '—'} "
            f"| {da} | {bn} | {dr} "
            f"| {e['optimizer'] or '—'} "
            f"| {lr} "
            f"| {e['batch_size'] or '—'} "
            f"| {e['epochs'] or '—'} "
            f"| {_fmt(e['acc_train'])} "
            f"| {_fmt(e['acc_val'])} "
            f"| {_fmt(e['acc_test'])} |"
        )
        rows.append(row)
    return header + "\n" + "\n".join(rows)


def render_table_tl(experiments: dict) -> str:
    """
    Genera la Tabla 2 obligatoria para TL/FT en formato Markdown.
    """
    header = (
        "| Modelo | Base | Input | Congeladas | Descongeladas | Opt. | LR TL | LR FT | "
        "Batch | Ep. TL | Ep. FT | Acc. train | Acc. val | Acc. test |\n"
        "|:---|:---|:---:|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|"
    )
    rows = []
    for e in experiments.values():
        row = (
            f"| **{e['model_id']}** "
            f"| {e['base_model'] or '—'} "
            f"| {e['input_size'] or '—'} "
            f"| {e['frozen_layers'] or '—'} "
            f"| {e['unfrozen_layers'] or '—'} "
            f"| {e['optimizer'] or '—'} "
            f"| {_fmt(e['lr_tl'], '.0e', '', '—')} "
            f"| {_fmt(e['lr_ft'], '.0e', '', '—')} "
            f"| {e['batch_size'] or '—'} "
            f"| {e['epochs_tl'] or '—'} "
            f"| {e['epochs_ft'] or '—'} "
            f"| {_fmt(e['acc_train'])} "
            f"| {_fmt(e['acc_val'])} "
            f"| {_fmt(e['acc_test'])} |"
        )
        rows.append(row)
    return header + "\n" + "\n".join(rows)


def render_table_comparison(best_cnn: dict, best_tl: dict) -> str:
    """
    Genera la Tabla 3 de Comparación Final entre el mejor CNN y el mejor TL/FT.
    """
    header = (
        "| Mejor Modelo | Estrategia | Acc. train | Acc. val | Acc. test | "
        "Umbral requerido | ¿Supera el umbral? |\n"
        "|:---|:---|:---:|:---:|:---:|:---:|:---:|"
    )
    def threshold_mark(acc, threshold):
        if acc is None:
            return "⚠️ Sin datos"
        return f"✅ Sí ({acc:.2f}% ≥ {threshold}%)" if acc >= threshold else f"❌ No ({acc:.2f}% < {threshold}%)"

    rows = [
        (f"| **{best_cnn['model_id']}** | CNN desde cero "
         f"| {_fmt(best_cnn['acc_train'])} "
         f"| {_fmt(best_cnn['acc_val'])} "
         f"| {_fmt(best_cnn['acc_test'])} "
         f"| 50% | {threshold_mark(best_cnn['acc_test'], 50.0)} |"),
        (f"| **{best_tl['model_id']}** | Transfer Learning + Fine-Tuning "
         f"| {_fmt(best_tl['acc_train'])} "
         f"| {_fmt(best_tl['acc_val'])} "
         f"| {_fmt(best_tl['acc_test'])} "
         f"| 75% | {threshold_mark(best_tl['acc_test'], 75.0)} |"),
    ]
    return header + "\n" + "\n".join(rows)


# =============================================================================
# FASE 3 — SECCIÓN 3.3: UTILIDADES DE SELECCIÓN Y REPORTE COMPLETO
# =============================================================================

def best_experiment(experiments: dict) -> dict:
    """
    Retorna el experimento con mayor Acc. test entre los que ya tienen datos.
    Si ninguno tiene datos, retorna el primero (vacío).
    """
    valid = {k: v for k, v in experiments.items() if v.get("acc_test") is not None}
    if not valid:
        return list(experiments.values())[0]
    return max(valid.values(), key=lambda x: x["acc_test"])


def count_trainable_params(model: nn.Module) -> int:
    """Cuenta los parámetros entrenables de un modelo PyTorch."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_params(model: nn.Module) -> int:
    """Cuenta todos los parámetros (entrenables + congelados) de un modelo."""
    return sum(p.numel() for p in model.parameters())


def print_full_report() -> None:
    """
    Imprime las tres tablas obligatorias del trabajo en formato Markdown.
    Ejecutar después de completar los 6 experimentos.
    """
    sep = "=" * 72
    print(f"\n{sep}")
    print("TABLA 1: CNN ENTRENADAS DESDE CERO")
    print(sep)
    print(render_table_cnn(experiments_cnn))

    print(f"\n{sep}")
    print("TABLA 2: TRANSFER LEARNING + FINE-TUNING")
    print(sep)
    print(render_table_tl(experiments_tl))

    print(f"\n{sep}")
    print("TABLA 3: COMPARACIÓN FINAL")
    print(sep)
    best_cnn = best_experiment(experiments_cnn)
    best_tl  = best_experiment(experiments_tl)
    print(render_table_comparison(best_cnn, best_tl))
    print(f"{sep}\n")


# =============================================================================
# FASE 3 — SECCIÓN 3.4: EJEMPLO DE LLENADO (descomenta al tener resultados)
# =============================================================================

# experiments_cnn["CNN_1"].update({
#     "architecture":      "3×ConvBlock[64→128→256] + GAP + FC(100)",
#     "n_conv_blocks":     3,
#     "filters_per_block": "[64, 128, 256]",
#     "kernel_size":       "3×3",
#     "pooling":           "MaxPool2D(2×2)",
#     "activation":        "ReLU",
#     "skip_connections":  False,
#     "batch_norm":        True,
#     "dropout":           True,
#     "dropout_rate":      0.3,
#     "weight_decay":      1e-4,
#     "optimizer":         "Adam",
#     "lr":                1e-3,
#     "batch_size":        128,
#     "epochs":            100,
#     "scheduler":         "ReduceLROnPlateau(factor=0.5, patience=10)",
#     "data_augmentation": "RandomCrop(32,p=4), HFlip",
#     "acc_train":         68.4,
#     "acc_val":           47.2,
#     "acc_test":          46.9,
#     "loss_train_final":  1.02,
#     "loss_val_best":     1.78,
#     "notes":             "Overfitting claro: gap train-val ~21%. Baseline para CNN 2 y 3.",
# })

# experiments_tl["TL_1"].update({
#     "base_model":         "EfficientNet-B0",
#     "pretrained_source":  "torchvision IMAGENET1K_V1",
#     "input_size":         224,
#     "frozen_layers":      "Stem + features[0-5] (todos los bloques MBConv)",
#     "unfrozen_layers":    "features[6-8] + head (FT)",
#     "classifier_head":    "GAP→Dropout(0.3)→FC(512)→ReLU→BN→Dropout(0.5)→FC(100)",
#     "n_trainable_tl":     530_916,
#     "n_trainable_ft":     2_891_476,
#     "n_total_params":     5_330_564,
#     "optimizer":          "AdamW",
#     "lr_tl":              1e-3,
#     "lr_ft":              1e-4,
#     "lr_strategy_ft":     "Discriminative LR: 1e-5 bloques tempranos, 1e-4 bloques tardíos",
#     "batch_size":         64,
#     "epochs_tl":          15,
#     "epochs_ft":          30,
#     "scheduler_tl":       "CosineAnnealingLR(T_max=15)",
#     "scheduler_ft":       "CosineAnnealingLR(T_max=30)",
#     "weight_decay":       1e-4,
#     "data_augmentation":  "Resize(257)→RandomCrop(224), HFlip, ColorJitter, RandomErasing",
#     "acc_train":          84.1,
#     "acc_val":            80.5,
#     "acc_test":           80.3,
#     "loss_train_final":   0.52,
#     "loss_val_best":      0.71,
#     "notes":              "FT mejoró +8.2% sobre etapa TL congelada (72.1% val).",
# })


# =============================================================================
# BLOQUE PRINCIPAL — Ejecución directa
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*72)
    print("VERIFICACIÓN DEL PIPELINE DE DATOS (FASE 2)")
    print("="*72)
    verify_dataloaders(verbose=True)

    print("\n" + "="*72)
    print("REPORTE DE EXPERIMENTOS (FASE 3) — Estado actual: tablas vacías")
    print("="*72)
    print_full_report()
    print("Llena los experimentos con .update({...}) y vuelve a ejecutar.")
