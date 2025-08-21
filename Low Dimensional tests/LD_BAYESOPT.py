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


import numpy as np


config = {
    "seed": tune.uniform(0, 2**31-1), #using this to set random seed per trial so its reproducable
    "lr": tune.loguniform(1e-6, 1e-1),
    "epsilon": tune.loguniform(1e-10, 1e-3),
    "beta_1": tune.uniform(0.1, 0.999),
    "beta_2": tune.uniform(0.1, 0.9999),
    "weight_decay": tune.loguniform(1e-8, 1e-2),
}


# fixed model architecture
batch_size    = 64
block_size    = 256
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

# Model architecture fixed params
n_embd   = 256
n_head   = 4
n_layer  = 4
dropout  = 0.2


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

def get_batch(split):
    data_src = train_data if split=="train" else val_data
    ix = torch.randint(len(data_src)-block_size, (batch_size,))
    x  = torch.stack([data_src[i:i+block_size] for i in ix]).to(device)
    y  = torch.stack([data_src[i+1:i+block_size+1] for i in ix]).to(device)
    return x, y

@torch.no_grad()
def estimate_loss(model):
    model.eval()
    out = {}
    for split in ("train","val"):
        losses = []
        for _ in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


class Head(nn.Module):
    def __init__(self, head_size):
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
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads   = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj    = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))

class FeedForward(nn.Module):
    def __init__(self):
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
    def __init__(self):
        super().__init__()
        self.sa    = MultiHeadAttention(n_head, n_embd//n_head)
        self.ffwd  = FeedForward()
        self.ln1   = nn.LayerNorm(n_embd)
        self.ln2   = nn.LayerNorm(n_embd)
    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb   = nn.Embedding(vocab_size, n_embd)
        self.pos_emb     = nn.Embedding(block_size, n_embd)
        self.blocks      = nn.Sequential(*[Block() for _ in range(n_layer)])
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
            idx_cond = idx[:, -block_size:]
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
    
    model = GPTLanguageModel().to(device)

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
            losses = estimate_loss(model)
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
            # print type of variable losses and shape of each element
            
            val_loss = losses['val']
            train_loss = losses['train']
            with tempfile.TemporaryDirectory() as tempdir:
                torch.save(
                    {"iter":iter, "model_state": model.state_dict()},
                    os.path.join(tempdir, "checkpoint.pt")
                )
                
                tune.report(metrics = {"loss": val_loss, "train_loss": train_loss, "iter": iter}, checkpoint=Checkpoint.from_directory(tempdir))  # Report loss and accuracy


        xb, yb = get_batch('train')
        optimizer.zero_grad(set_to_none=True)
        logits, loss = model(xb, yb)
        loss.backward()
        optimizer.step()
        

if __name__ == "__main__":
    
    
 
    seeds = [2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010]
    
    pilot_configs = [
    # UCB variants (exploration = kappa)
    {"utility_kwargs": dict(kind="ucb", kappa=1.0,   xi=0.0)},  # exploitation‐leaning
    {"utility_kwargs": dict(kind="ucb", kappa=2.576,   xi=0.0)},  # balanced - default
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
        for utility_args in pilot_configs:
        
            random.seed(seed)
            np.random.seed(seed)  

            # This is the defualt settings
            bayesopt_search_algo = BayesOptSearch(
                metric="loss", 
                mode="min", 
                utility_kwargs = utility_args["utility_kwargs"], 
                random_state = seed, 
                random_search_steps=8,
                )

            # Extract the configuration details for the name
            kind = utility_args["utility_kwargs"]["kind"]
            kappa = utility_args["utility_kwargs"]["kappa"]
            xi = utility_args["utility_kwargs"]["xi"]
            
            search_analysis = tune.run(
                run_training,
                search_alg=bayesopt_search_algo,
                name=f"BayesOpt_1hr_config_test_SEED_{seed}_kind_{kind}_kappa_{kappa}_xi_{xi}",
                config=config,
                resources_per_trial={"cpu": 16, "gpu": 1},
                num_samples= -1,
                max_concurrent_trials=4,
                time_budget_s=2400, 
                stop={"training_iteration": 20},
                storage_path="~/ray_results_BAYESOPT_config_test",
            )
            ray.shutdown()

