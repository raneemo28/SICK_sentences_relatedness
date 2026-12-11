"""Siamese recurrent regressor for SICK relatedness (v4b, v4c).

One encoder reads sentence A and sentence B (shared weights).  Each sentence
becomes a vector (mean and max over the word states).  The pair is described by
``[u + v, |u - v|, u * v]``, which does not change when A and B are swapped, and
a small feed-forward head maps it to a score in [0, 1] (the gold score scaled
from 1-5).

The embeddings are frozen pretrained vectors; only one vector (for unknown
words) is trained.  ``cell`` is ``'rnn'`` (tanh), ``'lstm'`` or ``'gru'``.

Training uses mean squared error and Adam.  Stage 1 (``run_seeds``) fits on
TRAIN and stops early on TRIAL.  Stage 2 (``refit_predict``) refits on
TRAIN+TRIAL for the number of epochs stage 1 chose and predicts TEST.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ..metrics import pearson, rmse, spearman
from .train import EarlyStopper
from ..embeddings import PAD, UNK

CELLS = {'rnn': nn.RNN, 'lstm': nn.LSTM, 'gru': nn.GRU}


class PairRegressor(nn.Module):
    def __init__(self, matrix, cell='gru', hidden=128, dropout=0.3, head_hidden=128):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(torch.as_tensor(matrix, dtype=torch.float32),
                                                freeze=True, padding_idx=PAD)
        dim = self.emb.embedding_dim
        self.unk = nn.Parameter(torch.randn(dim) * 0.01)
        self.emb_drop = nn.Dropout(dropout)
        self.rnn = CELLS[cell](dim, hidden, batch_first=True, bidirectional=True)
        enc_dim = 2 * hidden * 2                      # two directions, mean + max
        self.head = nn.Sequential(nn.Linear(3 * enc_dim, head_hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(head_hidden, 1))

    def encode(self, ids, lengths):
        """Sentence vectors (N, 4 * hidden) from padded ids (N, L) and lengths (N,)."""
        x = self.emb(ids)
        x = x + (ids == UNK).unsqueeze(-1).to(x.dtype) * self.unk
        x = self.emb_drop(x)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.shape[1])
        mask = (ids != PAD).unsqueeze(-1)
        mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        mx = out.masked_fill(~mask, float('-inf')).max(1).values
        return torch.cat([mean, mx], dim=1)

    def forward(self, ids_a, len_a, ids_b, len_b):
        u, v = self.encode(ids_a, len_a), self.encode(ids_b, len_b)
        z = torch.cat([u + v, (u - v).abs(), u * v], dim=1)
        return torch.sigmoid(self.head(z)).squeeze(1)


def _batch(data, idx, device='cpu'):
    """Slice the pair data, trimming the padding to the longest sentence in the batch."""
    la, lb = data['len_a'][idx], data['len_b'][idx]
    return (data['ids_a'][idx, :int(la.max())].to(device), la,
            data['ids_b'][idx, :int(lb.max())].to(device), lb)


def predict(model, data, idx, batch_size=256, device='cpu'):
    """Scores on the 1-5 scale for the pairs ``idx`` (numpy array of row numbers)."""
    model.eval()
    idx = torch.as_tensor(np.asarray(idx), dtype=torch.long)
    out = []
    with torch.no_grad():
        for start in range(0, len(idx), batch_size):
            b = idx[start:start + batch_size]
            out.append(model(*_batch(data, b, device=device)).cpu().numpy())
    return 1.0 + 4.0 * np.concatenate(out)


def train_model(model_kwargs, matrix, data, fit_idx, val_idx=None, epochs=None, seed=0,
                lr=1e-3, batch_size=32, max_epochs=40, patience=5, clip=5.0, weight_decay=0.0,
                device='cpu'):
    """Train one model.

    With ``val_idx`` the model stops when the validation loss has not improved
    for ``patience`` epochs and the best epoch's weights are restored.  Without
    it the model trains for exactly ``epochs`` epochs.  Returns ``(model, info)``
    where ``info`` has the loss history and the best epoch (1-based).
    """
    if val_idx is None and epochs is None:
        raise ValueError('give either val_idx (early stopping) or epochs (fixed length)')
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PairRegressor(matrix, **model_kwargs).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    fit_idx = np.asarray(fit_idx)
    total = epochs if epochs is not None else max_epochs
    stopper = EarlyStopper(patience, tolerance=1e-5)
    history = []
    for epoch in range(1, total + 1):
        model.train()
        order = rng.permutation(fit_idx)
        running = 0.0
        for start in range(0, len(order), batch_size):
            b = torch.as_tensor(order[start:start + batch_size], dtype=torch.long)
            opt.zero_grad()
            loss = loss_fn(model(*_batch(data, b, device=device)), data['y01'][b].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            running += loss.item() * len(b)
        row = {'epoch': epoch, 'train_loss': running / len(order)}
        if val_idx is not None:
            p = predict(model, data, val_idx, device=device)
            gold = 1.0 + 4.0 * data['y01'][torch.as_tensor(np.asarray(val_idx))].numpy()
            row['val_rmse'] = rmse(p, gold)
            row['val_pearson'] = pearson(p, gold)
            stopper.step(epoch, row['val_rmse'], model.state_dict())
        history.append(row)
        if val_idx is not None and epochs is None and stopper.should_stop():
            break
    if val_idx is not None and stopper.best_state is not None and epochs is None:
        model.load_state_dict(stopper.best_state)
    info = {'history': pd.DataFrame(history), 'best_epoch': stopper.best_epoch if val_idx is not None else total}
    return model, info


def run_seeds(model_kwargs, matrix, data, fit_idx, val_idx, seeds, **train_kwargs):
    """Stage 1: train on ``fit_idx``, stop early on ``val_idx``, once per seed.

    Returns a DataFrame with one row per seed (best epoch, validation RMSE and
    Pearson at that epoch) plus the list of trained models' histories.
    """
    rows, histories = [], []
    for seed in seeds:
        _, info = train_model(model_kwargs, matrix, data, fit_idx, val_idx=val_idx,
                              seed=seed, **train_kwargs)
        h = info['history']
        top = h.loc[h.val_rmse.idxmin()]
        rows.append({'seed': seed, 'best_epoch': int(top.epoch),
                     'val_rmse': float(top.val_rmse), 'val_pearson': float(top.val_pearson)})
        histories.append(h)
    return pd.DataFrame(rows), histories


def refit_predict(model_kwargs, matrix, data, train_idx, pred_idx, epochs, seeds, **train_kwargs):
    """Stage 2: refit on ``train_idx`` for ``epochs`` epochs per seed; predict ``pred_idx``.

    Returns an array (n_seeds, len(pred_idx)) of scores on the 1-5 scale.
    """
    preds = []
    for seed in seeds:
        model, _ = train_model(model_kwargs, matrix, data, train_idx, epochs=epochs,
                               seed=seed, **train_kwargs)
        preds.append(predict(model, data, pred_idx))
    return np.vstack(preds)


def seed_table(preds, gold):
    """Pearson / Spearman / RMSE per seed, their mean and std, and the seed-average ensemble."""
    rows = [{'run': 'seed %d' % i, 'pearson': pearson(p, gold), 'spearman': spearman(p, gold),
             'rmse': rmse(p, gold)} for i, p in enumerate(preds)]
    single = pd.DataFrame(rows)
    mean = single[['pearson', 'spearman', 'rmse']].mean()
    std = single[['pearson', 'spearman', 'rmse']].std(ddof=1) if len(single) > 1 else mean * 0
    ens = np.mean(preds, axis=0)
    summary = pd.DataFrame([
        {'run': 'mean of seeds', **mean.to_dict()},
        {'run': 'std of seeds', **std.to_dict()},
        {'run': 'seed-average ensemble', 'pearson': pearson(ens, gold),
         'spearman': spearman(ens, gold), 'rmse': rmse(ens, gold)}])
    return pd.concat([single, summary], ignore_index=True), ens


def evaluate_config(model_kwargs, matrix, data, fit_idx, val_idx, train_idx, test_idx,
                    search_seeds, final_seeds, **train_kwargs):
    """Stage 1 and stage 2 for one configuration.

    Stage 1: train on TRAIN with early stopping on TRIAL for each of
    ``search_seeds``.  Stage 2: refit on TRAIN+TRIAL for the mean best epoch of
    stage 1 and predict TEST for each of ``final_seeds``.  Returns
    ``(stage1_table, histories, epochs, test_preds)``.
    """
    stage1, histories = run_seeds(model_kwargs, matrix, data, fit_idx, val_idx,
                                  search_seeds, **train_kwargs)
    epochs = int(round(stage1.best_epoch.mean()))
    preds = refit_predict(model_kwargs, matrix, data, train_idx, test_idx, epochs,
                          final_seeds, **train_kwargs)
    return stage1, histories, epochs, preds
