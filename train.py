import torch
import torch.nn.functional as F
from model import CharLSTM, build_vocab, one_hot_seq

device = "cpu"
seq_len = 25
epochs = 200
lr = 1e-2

# ----- data: a simple repeating pattern to learn -----
text = "hello world " * 100
vocab_size, char_to_idx, idx_to_char = build_vocab(text)
data = torch.tensor([char_to_idx[c] for c in text])

model = CharLSTM(vocab_size).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

for epoch in range(epochs):
    hidden = model.init_hidden(1)
    total_loss = 0
    n_chunks = 0
    for i in range(0, len(data) - seq_len, seq_len):
        # detach BOTH states between chunks (truncated backprop through time):
        # the memory values carry forward, but gradients don't flow past the chunk.
        hidden = (hidden[0].detach(), hidden[1].detach())

        inputs = one_hot_seq(data[i:i+seq_len], vocab_size).unsqueeze(0)   # (1, seq_len, vocab)
        targets = data[i+1:i+seq_len+1].to(device)                          # next char each step

        optimizer.zero_grad()
        logits, hidden = model(inputs.to(device), hidden)
        loss = F.cross_entropy(logits.squeeze(0), targets)   # (seq_len, vocab) vs (seq_len,)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_chunks += 1

    if epoch % 20 == 0:
        print(f"epoch {epoch}  loss {total_loss/n_chunks:.3f}")

# save weights AND the vocab maps (generate.py needs the same vocab)
torch.save({
    "model_state": model.state_dict(),
    "vocab_size": vocab_size,
    "char_to_idx": char_to_idx,
    "idx_to_char": idx_to_char,
}, "char_lstm.pth")
print("saved char_lstm.pth")