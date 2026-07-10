import torch
from model import CharLSTM, one_hot_seq

device = "cpu"

# load weights and the vocab maps saved during training
ckpt = torch.load("char_lstm.pth", map_location=device)
vocab_size = ckpt["vocab_size"]
char_to_idx = ckpt["char_to_idx"]
idx_to_char = ckpt["idx_to_char"]

model = CharLSTM(vocab_size).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()


@torch.no_grad()
def generate(start_char, length=50):
    hidden = model.init_hidden(1)
    idx = char_to_idx[start_char]
    result = start_char
    for _ in range(length):
        x = one_hot_seq([idx], vocab_size).unsqueeze(0)   # (1, 1, vocab)
        logits, hidden = model(x.to(device), hidden)      # carry hidden forward each step
        idx = torch.argmax(logits.squeeze(), dim=-1).item()   # greedy: most likely next char
        result += idx_to_char[idx]
    return result


if __name__ == "__main__":
    print(generate("h"))