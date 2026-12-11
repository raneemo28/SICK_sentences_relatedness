"""Bi-RNN pair model with additive (Bahdanau et al., 2015) attention between the two sentences."""
import numpy as np
import pandas as pd
import torch
from torch import nn

from .train import EarlyStopper
from ..embeddings import PAD, UNK

CELLS = {'rnn': nn.RNN, 'lstm': nn.LSTM, 'gru': nn.GRU}


def special_ids(word2idx=None, ids=None):
    """(pad, unk) ids — the reserved indices from ``lib.embeddings``.

    ``build_embedding`` never inserts a literal UNK token into ``word2idx``
    (UNK is the reserved index 1), so the ids are constants, not looked up.
    The ``word2idx``/``ids`` arguments are kept for call-site compatibility.
    """
    return PAD, UNK


class AdditiveAttention(nn.Module):
    """score(q_i, k_j) = v . tanh(W q_i + U k_j), softmax over the real words of k."""

    def __init__(self, size, attn_size):
        super().__init__()
        self.W = nn.Linear(size, attn_size, bias=False)
        self.U = nn.Linear(size, attn_size, bias=False)
        self.v = nn.Linear(attn_size, 1, bias=False)

    def forward(self, q, k, k_mask):
        e = self.v(torch.tanh(self.W(q).unsqueeze(2) + self.U(k).unsqueeze(1))).squeeze(-1)
        alpha = torch.softmax(e.masked_fill(~k_mask.unsqueeze(1), -1e9), dim=-1)
        return alpha @ k, alpha


def pool(states, mask):
    m = mask.unsqueeze(-1)
    mean = (states * m).sum(1) / m.sum(1)
    high = states.masked_fill(~m, -1e9).max(1).values
    return torch.cat([mean, high], dim=-1)


def pair_vector(u, v):
    return torch.cat([u + v, (u - v).abs(), u * v], dim=-1)


class AttentionPairModel(nn.Module):
    def __init__(self, matrix, pad, unk, cell='gru', hidden=128, dropout=0.2):
        super().__init__()
        matrix = torch.as_tensor(np.asarray(matrix), dtype=torch.float32)
        self.register_buffer('matrix', matrix)
        self.pad, self.unk = pad, unk
        self.unk_vector = nn.Parameter(torch.zeros(matrix.shape[1]))
        self.rnn = CELLS[cell](matrix.shape[1], hidden, batch_first=True, bidirectional=True)
        size = 2 * hidden
        self.attention = AdditiveAttention(size, hidden)
        self.compare = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * size, hidden), nn.ReLU())
        self.drop = nn.Dropout(dropout)
        # sentence vectors (as in v4b) + attention-comparison vectors
        self.head = nn.Sequential(nn.Linear(3 * 2 * size + 3 * 2 * hidden, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def encode(self, ids):
        mask = ids != self.pad
        lengths = mask.sum(1).clamp(min=1)
        ids = ids[:, :int(lengths.max())]
        mask = ids != self.pad
        x = self.matrix[ids]
        if self.unk is not None:
            x = torch.where((ids == self.unk).unsqueeze(-1), self.unk_vector, x)
        packed = nn.utils.rnn.pack_padded_sequence(self.drop(x), lengths.cpu(), batch_first=True,
                                                   enforce_sorted=False)
        out, _ = nn.utils.rnn.pad_packed_sequence(self.rnn(packed)[0], batch_first=True,
                                                  total_length=ids.shape[1])
        return out, mask

    def forward(self, ids_a, ids_b, return_attention=False):
        a, ma = self.encode(ids_a)
        b, mb = self.encode(ids_b)
        ctx_a, alpha_ab = self.attention(a, b, mb)
        ctx_b, alpha_ba = self.attention(b, a, ma)
        ca = self.compare(torch.cat([a, ctx_a, (a - ctx_a).abs(), a * ctx_a], dim=-1))
        cb = self.compare(torch.cat([b, ctx_b, (b - ctx_b).abs(), b * ctx_b], dim=-1))
        features = torch.cat([pair_vector(pool(a, ma), pool(b, mb)),
                              pair_vector(pool(ca, ma), pool(cb, mb))], dim=-1)
        score = torch.sigmoid(self.head(self.drop(features))).squeeze(-1)
        return (score, alpha_ab, alpha_ba) if return_attention else score


def predict(model, ids_a, ids_b, idx, batch_size=256, device=None):
    """Predictions on the 1-5 scale."""
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    with torch.no_grad():
        out = [model(ids_a[idx[i:i + batch_size]].to(device), ids_b[idx[i:i + batch_size]].to(device))
               for i in range(0, len(idx), batch_size)]
    return 1 + 4 * torch.cat(out).cpu().numpy()


def fit(cfg, matrix, specials, data, y, fit_idx, seed, val_idx=None, epochs=None,
        lr=1e-3, batch_size=32, max_epochs=30, patience=4, clip=1.0, device='cpu'):
    """Early stopping when ``val_idx`` is given, otherwise exactly ``epochs`` epochs."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ids_a = torch.as_tensor(np.asarray(data['ids_a']), dtype=torch.long, device=device)
    ids_b = torch.as_tensor(np.asarray(data['ids_b']), dtype=torch.long, device=device)
    target = torch.as_tensor((y - 1) / 4, dtype=torch.float32, device=device)
    model = AttentionPairModel(matrix, *specials, **cfg).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)
    stopper = EarlyStopper(patience)
    history = []
    for epoch in range(1, (epochs or max_epochs) + 1):
        model.train()
        order = rng.permutation(fit_idx)
        for i in range(0, len(order), batch_size):
            b = order[i:i + batch_size]
            loss = nn.functional.mse_loss(model(ids_a[b], ids_b[b]), target[b])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, clip)
            optimizer.step()
        if val_idx is None:
            continue
        p = predict(model, ids_a, ids_b, val_idx)
        error = float(np.sqrt(np.mean((p - y[val_idx]) ** 2)))
        history.append({'epoch': epoch, 'val_rmse': error})
        stopper.step(epoch, error, {k: v.clone() for k, v in model.state_dict().items()})
        if stopper.should_stop():
            break
    info = {}
    if val_idx is not None:
        model.load_state_dict(stopper.best_state)
        p = predict(model, ids_a, ids_b, val_idx)
        info = {'seed': seed, 'best_epoch': stopper.best_epoch, 'val_rmse': stopper.best_metric,
                'val_pearson': float(np.corrcoef(p, y[val_idx])[0, 1]),
                'val_mean_error': float(np.mean(p - y[val_idx])),
                'history': pd.DataFrame(history)}
    return model, (ids_a, ids_b), info


def stage1(cfg, matrix, specials, data, y, fit_idx, trial_idx, seeds, **kw):
    rows = [fit(cfg, matrix, specials, data, y, fit_idx, s, val_idx=trial_idx, **kw)[2] for s in seeds]
    histories = [r.pop('history') for r in rows]
    return pd.DataFrame(rows), histories


def refit_predict(cfg, matrix, specials, data, y, train_idx, test_idx, seeds, epochs, **kw):
    """TEST predictions per seed, mean error on the training pairs per seed, last model."""
    preds, bias = [], []
    for seed in seeds:
        model, ids, _ = fit(cfg, matrix, specials, data, y, train_idx, seed, epochs=epochs, **kw)
        preds.append(predict(model, *ids, test_idx))
        bias.append(float(np.mean(predict(model, *ids, train_idx) - y[train_idx])))
    return np.vstack(preds), bias, model


def out_of_fold(cfg, matrix, specials, data, y, train_idx, epochs, folds=5, seed=0, **kw):
    """Each training pair predicted by a model that did not see it (input for v4e)."""
    oof = np.zeros(len(train_idx))
    order = np.random.default_rng(seed).permutation(len(train_idx))
    for k, held in enumerate(np.array_split(order, folds)):
        rest = np.setdiff1d(order, held)
        model, ids, _ = fit(cfg, matrix, specials, data, y, train_idx[rest], seed + k, epochs=epochs, **kw)
        oof[held] = predict(model, *ids, train_idx[held])
        print('fold %d/%d done' % (k + 1, folds))
    return oof
