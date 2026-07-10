# Character-Level LSTM

A character-level LSTM implemented in PyTorch that learns to predict the next character in a sequence and generate text one character at a time. Built as a hands-on study of recurrent networks and their hidden-state memory — the sequence-modeling component behind world models.

## What it does

The model reads text one character at a time, maintaining a hidden state that summarizes everything seen so far, and at each step predicts the next character. After training on a repeating pattern, it can generate the pattern back on its own — the hidden state remembering where it is in the sequence.

## The idea

Unlike a feedforward network that sees its whole input at once, an RNN processes a sequence step by step and carries a **hidden state** forward — a running, compressed memory of the history. The same weights are applied at every timestep (weight sharing across time), and the hidden state is what lets the network use context: to know what comes after "hell", it has to remember the preceding characters.

This implementation uses an **LSTM**, which improves on a vanilla RNN with a second state — the **cell state**, a protected long-term memory channel controlled by learned gates (input, forget, output). The gates let the network selectively keep, erase, and update its memory, which solves the vanishing-gradient problem that stops plain RNNs from learning long-range dependencies.

## What's implemented

- **CharLSTM** — an `nn.LSTM` core (which handles the timestep loop and gating internally) plus a linear head projecting the hidden state to logits over the vocabulary.
- **Truncated backpropagation through time** — the hidden state's values carry forward across the whole text, but gradients are cut at chunk boundaries (via `detach`) so training doesn't backprop through thousands of steps.
- **Two-state hidden** — the LSTM's `(hidden, cell)` tuple, both carried forward and detached between chunks.
- **Greedy generation** — feed a start character, repeatedly predict the next and feed it back, carrying the hidden state forward each step.

## Repository structure

```
model.py      # CharLSTM architecture, vocab builder, one-hot helper
train.py      # trains on a repeating text, saves weights + vocab maps
generate.py   # loads the checkpoint and generates text
```

## Usage

```bash
pip install -r requirements.txt
python train.py       # trains, saves char_lstm.pth
python generate.py    # loads it and prints generated text
```

## Note on the checkpoint

The saved file includes the vocabulary maps alongside the weights, because a character model's index-to-character mapping is part of its state — generation must use the exact same vocab the model was trained on, or the decoded output is scrambled.

## Context

This is the recurrent-network building block for a world model, where an LSTM models how a compressed latent state evolves over time (the "M" — Memory — in the Vision-Memory-Controller decomposition of Ha and Schmidhuber's *World Models*). The same hidden-state-as-memory mechanism shown here on characters carries over directly to modeling environment dynamics in latent space.

## Reference

Hochreiter & Schmidhuber — *Long Short-Term Memory* (1997).

## License

MIT