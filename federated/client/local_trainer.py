"""Local client training for supervised HFL.

Design choices for the first working version:
- use only numeric columns so every client shares the same feature dimension
- drop label/type/src_ip from features
- do a simple local train/val split by time order
- return state_dict + local metrics + sample count
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from federated.client.partition import temporal_slice_per_device
from federated.client.sequences import rows_to_supervised_sequences
from federated.models.gru import TabularSequenceGRU
from federated.models.lstm import TabularSequenceLSTM
from federated.models.mlp import TabularMLP

# Local model tags that operate on (batch, seq_len, n_features) tensors and
# share the gradient-clipping / class-balanced-sampling code paths.
SEQUENCE_LOCAL_MODELS = frozenset({"lstm", "gru"})

# Default max-norm for sequence-model gradient clipping. RNNs can produce
# occasional exploding-gradient batches under non-IID partitions; we expose
# this as a CLI knob (``--seq-grad-clip``) because the right value is
# dataset/architecture dependent: ``1.0`` is conservative (textbook), ``5.0``
# matches the PyTorch tutorials for word-level LSTMs, and ``0.0`` disables
# clipping entirely (recovers the pre-Phase-3 behaviour). Phase-4
# calibration on realistic per-IP partitions showed ``1.0`` to be net
# negative vs. no clipping at the same round count, so the public default
# is ``0.0`` and clipping is opt-in.
SEQ_GRAD_CLIP_MAX_NORM_DEFAULT: float = 0.0

if TYPE_CHECKING:  # pragma: no cover
    import torch
    from torch import nn
    from torch.utils.data import DataLoader


DEFAULT_DROP_COLS = {"label", "type", "src_ip"}


@dataclass
class LocalTrainResult:
    client_id: str
    n_train_samples: int
    n_val_samples: int
    feature_names: List[str]
    state_dict: Dict[str, Any]
    train_loss_last_epoch: float
    val_loss: float
    val_accuracy: float
    val_f1: float
    pos_weight_raw_value: float | None = None
    pos_weight_value: float | None = None
    pos_weight_was_capped: bool = False

@dataclass
class ClientTestBundle:
    client_id: str
    X_test: np.ndarray
    y_test: np.ndarray
    n_test_samples: int


def select_numeric_feature_columns(
    df: pd.DataFrame,
    drop_cols: set[str] | None = None,
) -> List[str]:
    drop_cols = drop_cols or DEFAULT_DROP_COLS
    numeric_cols = df.select_dtypes(include=["number", "bool"]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in drop_cols]
    if not feature_cols:
        raise ValueError("No numeric feature columns available for HFL training.")
    return feature_cols


def clamp_pos_weight(
    value: float,
    cap: Tuple[float, float] | None = None,
) -> Tuple[float, bool]:
    """Optionally clamp BCE ``pos_weight`` for highly skewed clients."""
    v = float(value)
    if cap is None:
        return v, False
    lo, hi = float(cap[0]), float(cap[1])
    if lo <= 0.0 or hi <= 0.0 or lo > hi:
        raise ValueError("pos_weight cap must be positive and ordered as (min, max).")
    capped = min(max(v, lo), hi)
    return capped, capped != v


def dataframe_to_xy(
    df: pd.DataFrame,
    feature_cols: List[str],
    scaler: StandardScaler | None = None,
    fit_scaler: bool = False,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler | None]:
    X = df[feature_cols].copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = X.astype(np.float32).to_numpy()

    y = df["label"].astype(np.float32).to_numpy()

    used_scaler = scaler
    if fit_scaler:
        used_scaler = StandardScaler()
        X = used_scaler.fit_transform(X).astype(np.float32)
    elif used_scaler is not None:
        X = used_scaler.transform(X).astype(np.float32)

    return X, y, used_scaler


def build_dataloader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    pin_memory: bool = False,
) -> "DataLoader":
    """Build a torch ``DataLoader`` for ``(X, y)`` with plain shuffled sampling.

    History note: an earlier revision exposed a ``class_balanced=True`` knob
    (per-client :class:`~torch.utils.data.WeightedRandomSampler`) hoping to
    fight the per-IP non-IID class skew on the recurrent local trainers.
    It was a footgun: the supervised loss already up-weights the minority
    class via ``BCEWithLogitsLoss(pos_weight=neg/pos)``, so resampling on
    top of that gave a *double* correction that made the loss signal point
    in the wrong direction on heterogeneous clients (LSTM macro F1 fell
    from ~0.70 to ~0.35 in Phase-4). The knob is removed; class imbalance
    is handled exclusively in the loss.
    """
    # Lazy import so DRL-only runs do not require Torch to import successfully.
    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
    except Exception as e:  # pragma: no cover
        raise ImportError(
            "Supervised local training requires PyTorch. "
            "If you're running DRL-only, avoid importing supervised HFL modules. "
            "Otherwise, install/fix torch for your Python environment."
        ) from e

    X_safe = np.array(X, dtype=np.float32, copy=True)
    y_safe = np.array(y, dtype=np.float32, copy=True)

    ds = TensorDataset(torch.tensor(X_safe), torch.tensor(y_safe))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, pin_memory=pin_memory)


def evaluate_model(
    model: Any,
    loader: "DataLoader",
    criterion: "nn.Module",
    device: "torch.device",
) -> Tuple[float, float, float]:
    try:
        import torch
        from torch import nn
    except Exception as e:  # pragma: no cover
        raise ImportError(
            "Supervised local training requires PyTorch; failed to import torch."
        ) from e

    @torch.no_grad()
    def _eval():
        model.eval()
        losses: list[float] = []
        y_true: list[float] = []
        y_pred: list[int] = []

        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            logits = model(xb)
            loss = criterion(logits, yb)
            losses.append(float(loss.item()))

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).long().cpu().numpy()

            y_true.extend(yb.cpu().numpy().tolist())
            y_pred.extend(preds.tolist())

        avg_loss = float(np.mean(losses)) if losses else 0.0
        acc = float(accuracy_score(y_true, y_pred)) if y_true else 0.0
        f1 = float(f1_score(y_true, y_pred, zero_division=0)) if y_true else 0.0
        true_pos_count = int(sum(y_true))
        pred_pos_count = int(sum(y_pred))
        return avg_loss, acc, f1, true_pos_count, pred_pos_count

    return _eval()


def train_one_client(
    client_id: str,
    df_client: pd.DataFrame,
    global_feature_cols: List[str] | None = None,
    initial_state_dict: Dict[str, Any] | None = None,
    hidden_dim_1: int = 64,
    hidden_dim_2: int = 32,
    dropout: float = 0.2,
    local_epochs: int = 3,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    device: str = "cpu",
    prox_mu: float = 0.0,
    local_model: str = "mlp",
    seq_len: int = 10,
    lstm_hidden_size: int = 64,
    lstm_num_layers: int = 1,
    seq_grad_clip: float = SEQ_GRAD_CLIP_MAX_NORM_DEFAULT,
    pos_weight_cap: Tuple[float, float] | None = None,
) -> LocalTrainResult:
    """Train a single FL client.

    ``local_model``:
      - ``"mlp"``: :class:`~federated.models.mlp.TabularMLP` on tabular rows.
      - ``"lstm"`` / ``"gru"``: recurrent sequence trainer on sliding windows
        of length ``seq_len`` (label = last row in window).

    ``seq_grad_clip``:
      Max-norm for gradient clipping on sequence trainers (``lstm``/``gru``).
      A value of ``0.0`` (the default) disables clipping entirely and matches
      the original pre-Phase-3 behaviour. Phase-4 calibration on realistic
      per-IP partitions showed clipping at ``1.0`` to be net-negative vs.
      no clipping at the same round count, so callers must opt-in.
      Ignored for the MLP trainer.

    ``pos_weight_cap``:
      Optional ``(min, max)`` clamp for the per-client
      ``BCEWithLogitsLoss(pos_weight=neg/pos)`` value. This is useful for
      realistic per-IP partitions where malicious-only or benign-only clients
      can produce extreme local objectives. ``None`` preserves the original
      uncapped behavior.

    When ``prox_mu > 0`` and ``initial_state_dict`` is provided, the local
    loss is augmented with the FedProx proximal term ``(mu/2) * ||w - w_g||^2``
    to limit client drift under non-IID data. The aggregator is unchanged
    (still FedAvg over the resulting state dicts).
    """
    if "label" not in df_client.columns:
        raise KeyError("Expected 'label' column in client dataframe.")

    train_df, val_df, _ = temporal_slice_per_device(
        df_client,
        train_frac=0.7,
        val_frac=0.15,
    )

    if len(train_df) == 0 or len(val_df) == 0:
        raise ValueError(
            f"Client {client_id} does not have enough rows after temporal split."
        )

    lm = str(local_model).lower().strip()
    if lm not in {"mlp", "lstm", "gru"}:
        raise ValueError("train_one_client local_model must be 'mlp', 'lstm' or 'gru'.")

    # Lazy import so DRL-only runs do not require Torch to import successfully.
    try:
        import torch
        from torch import nn
    except Exception as e:  # pragma: no cover
        raise ImportError(
            "Supervised local training requires PyTorch; failed to import torch. "
            "Your DRL-only runs should not need torch, but HFL supervised training does."
        ) from e

    feature_cols = global_feature_cols or select_numeric_feature_columns(df_client)

    X_train, y_train, scaler = dataframe_to_xy(
        train_df, feature_cols, scaler=None, fit_scaler=True
    )
    X_val, y_val, _ = dataframe_to_xy(
        val_df, feature_cols, scaler=scaler, fit_scaler=False
    )

    torch_device = torch.device(device)
    pin_memory = torch_device.type == "cuda"

    is_sequence = lm in SEQUENCE_LOCAL_MODELS
    if is_sequence:
        if int(seq_len) < 2:
            raise ValueError(f"seq_len must be >= 2 for {lm.upper()}.")
        if len(X_train) < int(seq_len) or len(X_val) < int(seq_len):
            raise ValueError(
                f"Client {client_id}: need at least seq_len={seq_len} rows in train/val "
                f"for {lm.upper()}; train={len(X_train)} val={len(X_val)}."
            )
        X_train, y_train = rows_to_supervised_sequences(
            X_train, y_train, int(seq_len)
        )
        X_val, y_val = rows_to_supervised_sequences(X_val, y_val, int(seq_len))

    train_loader = build_dataloader(
        X_train, y_train, batch_size=batch_size, shuffle=True, pin_memory=pin_memory
    )
    val_loader = build_dataloader(
        X_val, y_val, batch_size=batch_size, shuffle=False, pin_memory=pin_memory
    )

    if lm == "mlp":
        model = TabularMLP(
            input_dim=len(feature_cols),
            hidden_dim_1=hidden_dim_1,
            hidden_dim_2=hidden_dim_2,
            dropout=dropout,
        ).to(torch_device)
    elif lm == "lstm":
        model = TabularSequenceLSTM(
            input_dim=len(feature_cols),
            hidden_size=int(lstm_hidden_size),
            num_layers=int(lstm_num_layers),
            dropout=dropout,
            bidirectional=False,
        ).to(torch_device)
    else:  # lm == "gru"
        model = TabularSequenceGRU(
            input_dim=len(feature_cols),
            hidden_size=int(lstm_hidden_size),
            num_layers=int(lstm_num_layers),
            dropout=dropout,
            bidirectional=False,
        ).to(torch_device)

    if initial_state_dict is not None:
        model.load_state_dict(initial_state_dict)

    from federated.aggregation.fedprox import (
        proximal_term,
        reference_params_for_model,
    )

    use_prox = prox_mu > 0.0 and initial_state_dict is not None
    prox_reference_params: list = (
        reference_params_for_model(
            model=model,
            global_state_dict=initial_state_dict,
            device=torch_device,
        )
        if use_prox
        else []
    )

    pos_count = float((y_train == 1).sum())
    neg_count = float((y_train == 0).sum())

    if pos_count > 0:
        pos_weight_value = neg_count / pos_count
    else:
        pos_weight_value = 1.0
    pos_weight_raw_value = float(pos_weight_value)
    pos_weight_value, pos_weight_was_capped = clamp_pos_weight(
        pos_weight_value,
        pos_weight_cap,
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight_value, device=torch_device, dtype=torch.float32)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    last_train_loss = 0.0
    last_train_loss = 0.0
    try:
        from tqdm.auto import tqdm
    except Exception:
        def tqdm(x, **kw):
            return x

    for _epoch in tqdm(range(local_epochs), desc=f"train {client_id} epochs"):
        model.train()
        batch_losses: list[float] = []
        non_blocking = pin_memory
        for xb, yb in tqdm(train_loader, desc="batches", leave=False):
            xb = xb.to(torch_device, non_blocking=non_blocking)
            yb = yb.to(torch_device, non_blocking=non_blocking)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)

            if use_prox:
                loss = loss + proximal_term(
                    model.parameters(),
                    prox_reference_params,
                    mu=prox_mu,
                )

            loss.backward()
            if is_sequence and float(seq_grad_clip) > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=float(seq_grad_clip)
                )
            optimizer.step()

            batch_losses.append(float(loss.item()))

        last_train_loss = float(np.mean(batch_losses)) if batch_losses else 0.0

    val_loss, val_acc, val_f1, true_pos_count, pred_pos_count = evaluate_model(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=torch_device,
    )

    cpu_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    n_train_report = int(len(X_train))
    n_val_report = int(len(X_val))

    return LocalTrainResult(
        client_id=client_id,
        n_train_samples=n_train_report,
        n_val_samples=n_val_report,
        feature_names=feature_cols,
        state_dict=cpu_state_dict,
        train_loss_last_epoch=last_train_loss,
        val_loss=val_loss,
        val_accuracy=val_acc,
        val_f1=val_f1,
        pos_weight_raw_value=float(pos_weight_raw_value),
        pos_weight_value=float(pos_weight_value),
        pos_weight_was_capped=bool(pos_weight_was_capped),
    )

def build_client_test_bundle(
    client_id: str,
    df_client: pd.DataFrame,
    global_feature_cols: List[str] | None = None,
) -> ClientTestBundle:
    feature_cols = global_feature_cols or select_numeric_feature_columns(df_client)

    train_df, val_df, test_df = temporal_slice_per_device(
        df_client,
        train_frac=0.7,
        val_frac=0.15,
    )

    if len(test_df) == 0:
        raise ValueError(f"Client {client_id} has empty test split.")

    X_train, y_train, scaler = dataframe_to_xy(
        train_df, feature_cols, scaler=None, fit_scaler=True
    )
    X_test, y_test, _ = dataframe_to_xy(
        test_df, feature_cols, scaler=scaler, fit_scaler=False
    )

    return ClientTestBundle(
        client_id=client_id,
        X_test=X_test,
        y_test=y_test,
        n_test_samples=len(test_df),
    )

def evaluate_state_dict_on_test_bundle(
    state_dict: Dict[str, Any],
    test_bundle: ClientTestBundle,
    input_dim: int,
    hidden_dim_1: int = 64,
    hidden_dim_2: int = 32,
    dropout: float = 0.2,
    device: str = "cpu",
    local_model: str = "mlp",
    seq_len: int = 10,
    lstm_hidden_size: int = 64,
    lstm_num_layers: int = 1,
) -> Dict[str, float]:
    # Lazy import so DRL-only runs do not require Torch to import successfully.
    try:
        import torch
    except Exception as e:  # pragma: no cover
        raise ImportError(
            "Supervised model evaluation requires PyTorch; failed to import torch."
        ) from e

    torch_device = torch.device(device)

    lm = str(local_model).lower().strip()
    if lm == "mlp":
        model = TabularMLP(
            input_dim=input_dim,
            hidden_dim_1=hidden_dim_1,
            hidden_dim_2=hidden_dim_2,
            dropout=dropout,
        ).to(torch_device)
        X = torch.tensor(test_bundle.X_test, dtype=torch.float32, device=torch_device)
        y = test_bundle.y_test.astype(np.int32)
    elif lm in SEQUENCE_LOCAL_MODELS:
        if int(seq_len) < 2:
            raise ValueError(f"seq_len must be >= 2 for {lm.upper()} evaluation.")
        if len(test_bundle.X_test) < int(seq_len):
            raise ValueError(f"Not enough test rows for {lm.upper()} windows.")
        X_seq, y_seq = rows_to_supervised_sequences(
            test_bundle.X_test, test_bundle.y_test, int(seq_len)
        )
        seq_cls = TabularSequenceLSTM if lm == "lstm" else TabularSequenceGRU
        model = seq_cls(
            input_dim=input_dim,
            hidden_size=int(lstm_hidden_size),
            num_layers=int(lstm_num_layers),
            dropout=dropout,
            bidirectional=False,
        ).to(torch_device)
        X = torch.tensor(X_seq, dtype=torch.float32, device=torch_device)
        y = y_seq.astype(np.int32)
    else:
        raise ValueError("local_model must be 'mlp', 'lstm' or 'gru'.")

    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        logits = model(X)
        probs = torch.sigmoid(logits).cpu().numpy()
        preds = (probs >= 0.5).astype(np.int32)

    tp = int(((y == 1) & (preds == 1)).sum())
    tn = int(((y == 0) & (preds == 0)).sum())
    fp = int(((y == 0) & (preds == 1)).sum())
    fn = int(((y == 1) & (preds == 0)).sum())

    from federated.drl_gateway.evaluate import per_client_metrics_from_counts

    return per_client_metrics_from_counts(
        client_id=test_bundle.client_id,
        counts={"TP": tp, "TN": tn, "FP": fp, "FN": fn},
        n_test_samples=int(len(y)),
    )
