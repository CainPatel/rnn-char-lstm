import torch
import torch.nn as nn


class CharLSTM(nn.Module):
    def __init__(self, vocab_size, hidden_size=128, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        # nn.LSTM handles the whole recurrence internally (the timestep loop, the gates,
        # the cell state). batch_first=True -> input shape (batch, seq_len, features).
        self.lstm = nn.LSTM(vocab_size, hidden_size, num_layers, batch_first=True)
        self.h2o = nn.Linear(hidden_size, vocab_size)   # hidden -> logits over next char

    def forward(self, x, hidden):
        # x: (batch, seq_len, vocab).  hidden: tuple (h, c) — LSTM has TWO states.
        out, hidden = self.lstm(x, hidden)   # out: (batch, seq_len, hidden), one per timestep
        logits = self.h2o(out)               # (batch, seq_len, vocab)
        return logits, hidden

    def init_hidden(self, batch_size):
        # LSTM state is a tuple: (hidden h, cell c). c is the long-term memory highway.
        h = torch.zeros(self.num_layers, batch_size, self.hidden_size)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_size)
        return (h, c)


def build_vocab(text):
    """Return vocab size and the two lookup maps for a given text."""
    chars = sorted(set(text))
    char_to_idx = {c: i for i, c in enumerate(chars)}
    idx_to_char = {i: c for i, c in enumerate(chars)}
    return len(chars), char_to_idx, idx_to_char


def one_hot_seq(indices, size):
    """Turn a sequence of indices into a (seq_len, vocab) one-hot tensor."""
    v = torch.zeros(len(indices), size)
    v[torch.arange(len(indices)), indices] = 1.0
    return v