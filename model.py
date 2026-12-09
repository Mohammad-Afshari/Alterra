import torch
import torch.nn as nn
from torch.nn import functional as F
import math


class FeedForward(nn.Module):
    def __init__(self, n_embed, dropout_value):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4 * n_embed),
            nn.ReLU(),
            nn.Linear(4 * n_embed, n_embed),
            nn.Dropout(dropout_value)
        )

    def forward(self, x):
        return self.net(x)


class PositionalEncoding(nn.Module):
    def __init__(self, n_embed:int, window_size:int, dropout:float):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(window_size).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, n_embed, 2) * (-math.log(10000.0) / n_embed))
        pe = torch.zeros(window_size, 1, n_embed)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.dropout(self.pe[:x.size(0)])

class AttentionHead(nn.Module):
    def __init__(self, n_embed:int, window_size:int, head_size:int, dropout_value:float):
        super().__init__()
        self.head_size = head_size
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(window_size, window_size)))

        self.dropout = nn.Dropout(dropout_value)

    def forward(self, x):
        B,T,C = x.shape

        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1) * self.head_size **-0.5
        wei = wei.masked_fill(self.tril[:T,:T] ==0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)
        out = wei @ v

        return out
    

class MultiHeadAttention(nn.Module):
    def __init__(self,n_embed:int, num_heads:int, window_size:int, head_size:int, dropout_value:float):
        super().__init__()
        self.heads = nn.ModuleList([AttentionHead(n_embed, window_size, head_size, dropout_value) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embed, n_embed)
        self.dropout = nn.Dropout(dropout_value)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class Block(nn.Module):
    def __init__(self, n_embed:int, num_head:int, window_size:int, head_size:int, dropout_value:float):
        super().__init__()
        self.sa = MultiHeadAttention(n_embed, num_head, window_size, head_size, dropout_value)
        self.ffwd = FeedForward(n_embed, dropout_value)
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class TransformerModel(nn.Module):

    def __init__(self,
        n_embed,
        window_size,
        vocab_size,
        num_heads,
        num_blocks,
        dropout_value
    ):
        super().__init__()

        if num_heads <= 0:
            raise ValueError('num_heads must be greater than zero.')
        if n_embed <= 0 or n_embed % num_heads != 0:
            raise ValueError('n_embed must be positive and divisible by num_heads.')
        if window_size <= 0:
            raise ValueError('window_size must be greater than zero.')
        if vocab_size <= 0:
            raise ValueError('vocab_size must be greater than zero.')
        if num_blocks <= 0:
            raise ValueError('num_blocks must be greater than zero.')
        if not 0 <= dropout_value < 1 :
            raise ValueError('dropout_value must be between 0 and 1.')
        
        
        head_size = n_embed // num_heads
        self.window_size = window_size

        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(window_size, n_embed)
        self.blocks = nn.Sequential(*[Block(n_embed, num_heads, window_size, head_size, dropout_value) for _ in range(num_blocks)])
        self.ln_f = nn.LayerNorm(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        if idx.ndim != 2 :
            raise ValueError('idx must have shape (batch_size, window_size).')
        
        B, T = idx.shape
        
        if T == 0:
            raise ValueError("Input Sequence must contain at least one token.")
        if T > self.window_size:
            raise ValueError(f'Sequence length ({T}) exceeds window_size ({self.window_size})')
        if targets is not None and targets.shape != idx.shape:
            raise ValueError('targets must have the same shape as idx.')
        
        tok_emb = self.token_embedding_table(idx)
        positions = torch.arange(T, device=idx.device)
        pos_emb = self.position_embedding_table(positions)
        
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)

        logits = self.lm_head(x)
        
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits_flat = logits.reshape(B * T, C)
            targets_flat = targets.reshape(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens:int, temperature:float=0.8):
        if idx.ndim != 2:
            raise ValueError("idx must have shape (batch_size, sequence_length).")
        if idx.shape[1] == 0:
            raise ValueError("Input sequence must contain at least one token.")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative.")
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero.")

        was_training = self.training
        self.eval()

        try:
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.window_size:]

                logits, _ = self(idx_cond)
                logits = logits[:, -1, :]

                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)

                idx_next = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, idx_next), dim=1)

            return idx
        finally:
            self.train(was_training)
