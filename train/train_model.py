import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch
from model import TransformerModel as Model
from tokenizer import Tokenizer
from tqdm import tqdm
from matplotlib import pyplot as plt
import json
device = 'cuda' if torch.cuda.is_available() else 'cpu'


train_iters = 5000
eval_interval = 500
eval_iters = 200
batch_size = 40
train_size = 0.9

n_embed = 256
num_heads = 8
num_transformer_blocks = 6
window_size = 256
learning_rate = 3e-4
dropout = 0.2

tokenizer = Tokenizer(loading_bars=True)
tokenizer.load_configs("tok_confs.json")
vocab_size = tokenizer.get_vocab_size()

with open("D:/Codes/Python/Datasets/Text/Tinychat/tinychat.txt",encoding='utf-8') as f:
    text_data = f.read(5000000)


tokenized = tokenizer.encode(text_data)
data = torch.tensor(tokenized)
torch.save(data, "data.pth")
# data = torch.load("data.pth")
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(data):
    """takes a random batch of input x and target y from data"""

    maxStartOfBatch = len(data) - window_size
    startOfBatchSamples = torch.randint(maxStartOfBatch, (batch_size,))
    x = torch.stack([ data[i:i + window_size] for i in startOfBatchSamples] ).to(device)
    y = torch.stack([ data[i + 1:i + window_size + 1] for i in startOfBatchSamples] ).to(device)
    return x ,y



model = Model(n_embed, window_size, vocab_size, num_heads, num_transformer_blocks, dropout)
model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
print(sum(p.numel() for p in model.parameters()) / 1e6, 'M parameters')


@torch.no_grad()
def estimate_loss(train_data, val_data):
    out = {}
    model.eval()

    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):

            if split == 'train':
                X, Y = get_batch(train_data)
            else:
                X, Y = get_batch(val_data)

            logits, loss = model(X, Y)
            losses[k] = loss.item()

        out[split] = losses.mean()

    model.train()
    return out

n_steps = int(train_iters/eval_interval)
for step in range(n_steps):
    print(f'Step {step*eval_interval}/{train_iters}', end=" ")
    pbar = tqdm(range(eval_interval))
    for iter in pbar:
        # For Monitoring Porpuse
        if iter == eval_interval-1:
            losses = estimate_loss(train_data, val_data)
            pbar.set_postfix(loss=f"Train: {losses['train']:.4f}, Eval: {losses['val']:.4f}")
            # print(f'step {iter}:\n    train_loss {losses['train']:.4f}\n    eval_loss {losses['eval']:.4f} \n\n')

        # Training Step
        xb, yb = get_batch(data)

        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
model.eval()
print("The model has trained successfully.")

torch.save(model, "model.pth")
# model = torch.load("model.pth",weights_only=False)

tokenizer.loading_bars = False
while True:
    temp = float(input(">> Temperature: "))
    max_tokens = int(input(">> Generation Tokens: "))
    inp_text = input("\nUSER: ")
    inp_tokenized = tokenizer.encode(inp_text)
    inp_tensor = torch.tensor(inp_tokenized, dtype=torch.long).reshape(1,-1 )

    out = model.generate( inp_tensor , max_new_tokens=max_tokens, temperature=temp)[0].tolist()
    out_text = tokenizer.decode(out)
    print("Model: ",out_text)
