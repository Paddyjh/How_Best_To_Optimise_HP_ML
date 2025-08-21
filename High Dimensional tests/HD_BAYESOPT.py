import os
import tempfile
import random

# I had to add this to ensure that determinisitc algorithms are used as i was getting an error previously
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"

import torch
import torch.nn as nn
import torch.nn.functional as F

import ray
from ray import tune
from ray.tune import Checkpoint


from ray.tune.search.bayesopt import BayesOptSearch
from ray.tune.schedulers import ASHAScheduler


import numpy as np


import pandas as pd
import math

# NOTE this code calculates the appropriate embeddings for each layer and ensure there is an even number of valid paramters per layer to mitigate bias in lower layers (as more samples available)

# Define layers and embedding range layers 1-6, embeddings 64 - 384
num_of_heads = range(1, 7)
num_of_embeddings = list(range(64, 385))

# Compute valid embeddings for each layer
valid = {L: [e for e in num_of_embeddings if e % L == 0] for L in num_of_heads}

# Find the minimum number of valid embeddings
min_len = min(len(v) for v in valid.values())

# Downsample each list to the minimum length by evenly selecting indices
downsampled = {}
for L, v in valid.items():
    N = len(v)
    if N > min_len:
        indices = [int(round(i * (N - 1) / (min_len - 1))) for i in range(min_len)]
        downsampled[L] = [v[idx] for idx in indices]
    else:
        downsampled[L] = v
        
# first value is layer number, second one is index of embedding value list 
# print(downsampled[1][2])

# {1: [64, 70, 76, 82, 88, 94, 100, 106, 112, 118, 124, 130, 136, 142, 149, 155, 161, 167, 173, 179, 185, 191, 197, 203, 209, 215, 221, 227, 233, 239, 245, 251, 257, 263, 269, 275, 281, 287, 293, 299, 306, 312, 318, 324, 330, 336, 342, 348, 354, 360, 366, 372, 378, 384], 
#  2: [64, 70, 76, 82, 88, 94, 100, 106, 112, 118, 124, 130, 136, 142, 148, 154, 160, 166, 172, 178, 184, 190, 196, 202, 208, 214, 220, 228, 234, 240, 246, 252, 258, 264, 270, 276, 282, 288, 294, 300, 306, 312, 318, 324, 330, 336, 342, 348, 354, 360, 366, 372, 378, 384], 
#  3: [66, 72, 78, 84, 90, 96, 102, 108, 114, 120, 126, 132, 138, 144, 150, 156, 162, 168, 174, 180, 186, 192, 198, 204, 210, 216, 222, 228, 234, 240, 246, 252, 258, 264, 270, 276, 282, 288, 294, 300, 306, 312, 318, 324, 330, 336, 342, 348, 354, 360, 366, 372, 378, 384], 
#  4: [64, 72, 76, 84, 88, 96, 100, 108, 112, 120, 124, 132, 136, 144, 148, 156, 160, 168, 172, 180, 184, 192, 196, 204, 208, 216, 220, 228, 232, 240, 244, 252, 256, 264, 268, 276, 280, 288, 292, 300, 304, 312, 316, 324, 328, 336, 340, 348, 352, 360, 364, 372, 376, 384], 
#  5: [65, 70, 75, 85, 90, 95, 100, 105, 115, 120, 125, 130, 135, 140, 150, 155, 160, 165, 170, 180, 185, 190, 195, 200, 210, 215, 220, 225, 230, 235, 245, 250, 255, 260, 265, 275, 280, 285, 290, 295, 305, 310, 315, 320, 325, 330, 340, 345, 350, 355, 360, 370, 375, 380], 
#  6: [66, 72, 78, 84, 90, 96, 102, 108, 114, 120, 126, 132, 138, 144, 150, 156, 162, 168, 174, 180, 186, 192, 198, 204, 210, 216, 222, 228, 234, 240, 246, 252, 258, 264, 270, 276, 282, 288, 294, 300, 306, 312, 318, 324, 330, 336, 342, 348, 354, 360, 366, 372, 378, 384]}





config = {
    "seed": tune.uniform(0, 2**31-1),
    "lr": tune.loguniform(1e-6, 1e-1),
    "epsilon": tune.loguniform(1e-10, 1e-3),
    "beta_1": tune.uniform(0.1, 0.999),
    "beta_2": tune.uniform(0.1, 0.9999),
    "weight_decay": tune.loguniform(1e-8, 1e-2),

    # Multiple of 1.5
    "block_size" : tune.uniform(64, 385 - 1e-8),
    "batch_size" : tune.uniform(16, 97 - 1e-8),
    # "n_layer": tune.choice([1, 2, 3, 4, 5, 6]),
    
    "n_layer": tune.uniform(1, 7 - 1e-8),
    # number of embeddings and heads must divide evenly into each other
    # "n_head": tune.choice([1, 2, 3, 4, 5, 6]),
    "n_head": tune.uniform(1, 7 - 1e-8),
    # this represents the index of the number of embeddigns to be chosen from the precomputed lists above 
    "n_embd": tune.uniform(0, min_len - 1e-8),
    
    "dropout": tune.uniform(0.1, 0.5),

    # Multiple of 2 (this exceeds the rtx4090 memory and also takes a long time to train)
}

max_iters     = 10000
eval_interval = 500
eval_iters    = 200

# Device auto‐selection
device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"  if torch.backends.mps.is_available()
    else "cpu"
)


with open('input_shakespeare.txt', 'r', encoding='utf-8') as f:
    text = f.read()
chars      = sorted(set(text))
vocab_size = len(chars)
stoi       = {ch:i for i,ch in enumerate(chars)}
itos       = {i:ch for i,ch in enumerate(chars)}
encode     = lambda s: [stoi[c] for c in s]
decode     = lambda l: ''.join(itos[i] for i in l)

data       = torch.tensor(encode(text), dtype=torch.long)
n          = int(0.9 * len(data))
train_data = data[:n]
val_data   = data[n:]

def get_batch(split, block_size, batch_size):
    data_src = train_data if split=="train" else val_data
    ix = torch.randint(len(data_src)-block_size, (batch_size,))
    x  = torch.stack([data_src[i:i+block_size] for i in ix]).to(device)
    y  = torch.stack([data_src[i+1:i+block_size+1] for i in ix]).to(device)
    return x, y

@torch.no_grad()
def estimate_loss(model, block_size, batch_size):
    model.eval()
    out = {}
    for split in ("train","val"):
        losses = []
        for _ in range(eval_iters):
            X, Y = get_batch(split, block_size, batch_size)
            _, loss = model(X, Y)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out

class Head(nn.Module):
    def __init__(self, head_size, n_embd, block_size, dropout,):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=True)
        self.query = nn.Linear(n_embd, head_size, bias=True)
        self.value = nn.Linear(n_embd, head_size, bias=True)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2,-1) * (k.shape[-1]**-0.5)
        wei = wei.masked_fill(self.tril[:T,:T]==0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        return wei @ v

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size, n_embd, dropout, block_size):
        super().__init__()
        self.heads   = nn.ModuleList([Head(head_size=head_size, n_embd=n_embd, block_size=block_size, dropout=dropout) for _ in range(num_heads)])
        self.proj    = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))

class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4*n_embd),
            nn.ReLU(),
            nn.Linear(4*n_embd, n_embd),
            nn.Dropout(dropout),
        )
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_head, n_embd, dropout, block_size):
        super().__init__()
        self.sa    = MultiHeadAttention(n_head, n_embd//n_head, n_embd, dropout, block_size)
        self.ffwd  = FeedForward(n_embd=n_embd, dropout=dropout)
        self.ln1   = nn.LayerNorm(n_embd)
        self.ln2   = nn.LayerNorm(n_embd)
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):
    def __init__(self, n_embd, block_size, n_layer, n_head, dropout):
        super().__init__()
        self.block_size = block_size
        self.token_emb   = nn.Embedding(vocab_size, n_embd)
        self.pos_emb     = nn.Embedding(block_size, n_embd)
        self.blocks      = nn.Sequential(*[Block(n_head=n_head, n_embd=n_embd, dropout=dropout, block_size=block_size) for _ in range(n_layer)])
        self.ln_f        = nn.LayerNorm(n_embd)
        self.lm_head     = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, 0.0, 0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        B,T = idx.shape
        x = self.token_emb(idx) + self.pos_emb(torch.arange(T, device=device))
        x = self.blocks(x)
        logits = self.lm_head(self.ln_f(x))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(B*T, -1), targets.view(B*T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=1)
        return idx


def run_training(config):
        
    trial_seed = int(config["seed"])
    import torch
    import random
    random.seed(trial_seed)
    np.random.seed(trial_seed)
    torch.manual_seed(trial_seed)
    torch.cuda.manual_seed_all(trial_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    torch.use_deterministic_algorithms(True)
    
    
    # n_head = int(config["n_head"])
    
    n_head = min(max(int(config["n_head"]), 1), 6)
    
    
    # this will go to the list associated with the given head number and get the number of embedings at that index (i.e once chosen by optimser)
    # n_embd = downsampled[n_head][int(config["n_embd"])]
    n_embd = downsampled[n_head][min(max(int(config["n_embd"]), 0), min_len -1)]
    

    model = GPTLanguageModel(n_embd=n_embd,
                            #  block_size=int(config["block_size"]),
                            block_size=min(max(int(config["block_size"]), 64), 384),
                            #  n_layer=int(config["n_layer"]),
                            n_layer=min(max(int(config["n_layer"]), 1), 6),
                            n_head=n_head,
                            dropout=config["dropout"]
                            ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        betas=(config["beta_1"], config["beta_2"]),
        weight_decay=config["weight_decay"], 
        eps=config["epsilon"]
    )

    start_iter = 1
    checkpoint = tune.get_checkpoint()
    if checkpoint:
        with checkpoint.as_directory() as checkpoint_dir:
            checkpoint_dict = torch.load(os.path.join(checkpoint_dir, "checkpoint.pt"))
            start_iter = checkpoint_dict["iter"] + 1
            model.load_state_dict(checkpoint_dict["model_state"])


    for iter in range(start_iter, max_iters + 1):
        # every once in a while evaluate the loss on train and val sets
        if iter % eval_interval == 0 or iter == max_iters - 1:
            losses = estimate_loss(model, block_size=min(max(int(config["block_size"]), 64), 384), batch_size=min(max(int(config["batch_size"]), 16), 96))
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            # print type of variable losses and shape of each element

            val_loss = losses['val']
            train_loss = losses['train']
            with tempfile.TemporaryDirectory() as tempdir:
                torch.save(
                    {"iter":iter, "model_state": model.state_dict()},
                    os.path.join(tempdir, "checkpoint.pt")
                )
                
                tune.report(metrics = {"loss": val_loss, "train_loss": train_loss, "iter": iter, "actual n_embd": n_embd}, checkpoint=Checkpoint.from_directory(tempdir))  # Report loss and accuracy


        xb, yb = get_batch('train',
                   block_size=min(max(int(config["block_size"]), 64), 384),
                   batch_size=min(max(int(config["batch_size"]), 16), 96)
                   )
        optimizer.zero_grad(set_to_none=True)
        logits, loss = model(xb, yb)
        loss.backward()
        optimizer.step()

        

if __name__ == "__main__":
    
    

    seeds = [2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010]
    
    pilot_configs = [
        
    # UCB variants (exploration = kappa)
    {"utility_kwargs": dict(kind="ucb", kappa=1.0,   xi=0.0)},  # exploitation‐leaning
    {"utility_kwargs": dict(kind="ucb", kappa=2.576,   xi=0.0)},  # balanced - default)
    {"utility_kwargs": dict(kind="ucb", kappa=4.0,   xi=0.0)},  # exploration‐leaning

    # EI variants (exploration = xi)
    {"utility_kwargs": dict(kind="ei",  kappa=2.576, xi=0.01)}, # minimal exploration
    {"utility_kwargs": dict(kind="ei",  kappa=2.576, xi=0.1)},  # moderate exploration
    {"utility_kwargs": dict(kind="ei",  kappa=2.576, xi=0.2)},  # strong exploration

    # POI variants (exploration = xi)
    {"utility_kwargs": dict(kind="poi", kappa=2.576, xi=0.01)}, # minimal exploration
    {"utility_kwargs": dict(kind="poi", kappa=2.576, xi=0.1)},  # moderate exploration
    {"utility_kwargs": dict(kind="poi", kappa=2.576, xi=0.2)},  # strong exploration
]
    
    for seed in seeds:
        for config_index, utility_args in enumerate(pilot_configs):
            
        
            random.seed(seed)
            np.random.seed(seed)  

            # This is the defualt settings
            bayesopt_search_algo = BayesOptSearch(
                metric="loss", 
                mode="min", 
                utility_kwargs = utility_args["utility_kwargs"], 
                random_state = seed, 
                # NOTE I have doubled this as the number of hyperparams and time has essentially doubled
                random_search_steps=16,
                )

            # Extract the configuration details for the name
            kind = utility_args["utility_kwargs"]["kind"]
            kappa = utility_args["utility_kwargs"]["kappa"]
            xi = utility_args["utility_kwargs"]["xi"]
            
            asha_scheduler = ASHAScheduler(
                    time_attr="training_iteration",
                    metric="loss",
                    mode="min",       
                    max_t=20,   #i.e 10,0000 iterations is cap because each 'iter' is 500 iterations 

                    # !! I need to test these
                    grace_period=1,   # test 1, 2, 3
                    reduction_factor=4, # test 2, 3, 4
                    # !!

                    brackets=1
                )
            
            search_analysis = tune.run(
                run_training,
                search_alg=bayesopt_search_algo,
                scheduler=asha_scheduler,
                name=f"HD_7_BayesOpt_config_test_SEED_{seed}_kind_{kind}_kappa_{kappa}_xi_{xi}",
                config=config,
                resources_per_trial={"cpu": 16, "gpu": 1},
                num_samples= -1,
                max_concurrent_trials=4,
                time_budget_s=4800, 
                stop={"training_iteration": 20},
                storage_path="~/HD_7_ray_results_BAYESOPT_config_test_WITH_ASHA",
            )
            ray.shutdown()

