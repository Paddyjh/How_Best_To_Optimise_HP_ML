import numpy as np
np.float = float       #Had to add this to fix compatability with BOHB due to ray tune incompatability
np.int   = int 

import os
import tempfile
import random
import math

# I had to add this to ensure that determinisitc algorithms are used as i was getting an error previously
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"

import torch
import torch.nn as nn
import torch.nn.functional as F

import ray
from ray import tune
from ray.tune import Checkpoint


from ray.tune.search.basic_variant import BasicVariantGenerator
from ray.tune.schedulers import ASHAScheduler
from ray.tune.schedulers import PopulationBasedTraining
from ray.tune.schedulers import HyperBandForBOHB

from ray.tune.search.bohb import TuneBOHB, BOHB



import numpy as np


# NOTE this code calculates the appropriate embeddings for each layer and ensure there is an even number of valid paramters per layer to mitigate bias in lower layers (as more samples available)

# Define layers and embedding range layers 1-6, embeddings 64 - 384
num_of_layers = range(1, 7)
num_of_embeddings = list(range(64, 385))

# Compute valid embeddings for each layer
valid = {L: [e for e in num_of_embeddings if e % L == 0] for L in num_of_layers}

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
        
    trial_seed = int(round(config["seed"]))
    import torch
    import random
    random.seed(trial_seed)
    np.random.seed(trial_seed)
    torch.manual_seed(trial_seed)
    torch.cuda.manual_seed_all(trial_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    torch.use_deterministic_algorithms(True)
    
    
    n_head = config["n_head"]
    # this will go to the list associated with the given head number and get the number of embedings at that index (i.e once chosen by optimser)
    n_embd = downsampled[n_head][config["n_embd"]]

    model = GPTLanguageModel(n_embd=n_embd,
                             block_size=config["block_size"],
                             n_layer=config["n_layer"],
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
            losses = estimate_loss(model, block_size=config["block_size"], batch_size=config["batch_size"])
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
                   block_size=config["block_size"],
                   batch_size=config["batch_size"])
        optimizer.zero_grad(set_to_none=True)
        logits, loss = model(xb, yb)
        loss.backward()
        optimizer.step()
        
        

# Had to add this becuase of raytune hasn't been updated to support new version of BOHB
import ConfigSpace as CS

config_space = CS.ConfigurationSpace()


config_space.add_hyperparameter(
    CS.UniformFloatHyperparameter(
        "seed", lower=0, upper=(2**31 - 1), default_value=float((0 + (2**31 - 1)) / 2)
    )
)


config_space.add_hyperparameter(
    CS.UniformFloatHyperparameter(
        "lr", lower=1e-6, upper=1e-1, log=True, default_value=float((1e-6 + 1e-1) / 2)
    )
)

config_space.add_hyperparameter(
    CS.UniformFloatHyperparameter(
        "epsilon", lower=1e-10, upper=1e-3, log=True, default_value=float((1e-10 + 1e-3) / 2)
    )
)


config_space.add_hyperparameter(
    CS.UniformFloatHyperparameter(
        "beta_1", lower=0.1, upper=0.999, default_value=float((.1 + .999) / 2)
    )
)

config_space.add_hyperparameter(
    CS.UniformFloatHyperparameter(
        "beta_2", lower=0.1, upper=0.9999, default_value=float((0.1 + .9999) / 2)
    )
)


config_space.add_hyperparameter(
    CS.UniformFloatHyperparameter(
        "weight_decay", lower=1e-8, upper=1e-2, log=True, default_value=float((1e-8 + 1e-2) / 2)
    )
)

# MY NEW ONES
config_space.add_hyperparameter(
    CS.UniformIntegerHyperparameter(
        "block_size", 
        lower=64,       
        upper=384
    )
)

config_space.add_hyperparameter(
    CS.UniformIntegerHyperparameter(
        "batch_size", 
        lower=16,       
        upper=96
    )
)

config_space.add_hyperparameter(
    CS.UniformIntegerHyperparameter(
        "n_head", 
        lower=1,       
        upper=6
    )
)

config_space.add_hyperparameter(
    CS.UniformIntegerHyperparameter(
        "n_layer", 
        lower=1,      
        upper=6
    )
)

config_space.add_hyperparameter(
    CS.UniformIntegerHyperparameter(
        "n_embd", 
        lower=0,      
        upper=min_len-1
    )
)

config_space.add_hyperparameter(
    CS.UniformFloatHyperparameter(
        "dropout", lower=0.1, upper=0.5, default_value=float((0.1 + .5) / 2)
    )
)


if __name__ == "__main__":
    
    

    seeds = [2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010]
    
    for seed in seeds:
        
        random.seed(seed)
        np.random.seed(seed)  
        
        l8 = [
                    (-1, -1, -1, -1, -1),
                    (-1, -1, -1, +1, +1), 
                    (-1, +1, +1, -1, -1),
                    (-1, +1, +1, +1, +1),
                    (+1, -1, +1, -1, +1),
                    (+1, -1, +1, +1, -1),
                    (+1, +1, -1, -1, +1),
                    (+1, +1, -1, +1, -1)
                    
                ]

        level_map = {
                    0: { -1: 10,  +1: 20 },       # top_n_percent
                    1: { -1: 32,  +1: 96  },       # num_samples
                    2: { -1: 1/4, +1: 1/2 },   # random_fraction
                    3: { -1: 2, +1: 4 },   # bandwidth_factor
                    
                    4: { -1: 2, +1: 4 },  # reduction_factor
                }
    
    
    
        for i, l8_x in enumerate(l8, start=1):     
            # for bayesian search algo 
            top_n_percent = level_map[0][l8_x[0]]
            num_samples = level_map[1][l8_x[1]]
            random_fraction = level_map[2][l8_x[2]]
            bandwidth_factor = level_map[3][l8_x[3]]
            
            # for scheduler
            reduction_factor = level_map[4][l8_x[4]]
            
            
            ray.init()
            
            # search algo
            bohb_search = TuneBOHB(
                space=config_space,
                bohb_config= {
                    "top_n_percent": top_n_percent,
                    "num_samples": num_samples,
                    "random_fraction": random_fraction,
                    "bandwidth_factor": bandwidth_factor,
                }, 
                metric="loss",
                mode="min", 
                seed = seed, 
                max_concurrent=4,
                
            )
            
            # scheduler
            bohb_scheduler = HyperBandForBOHB(
                    time_attr="training_iteration",
                    metric="loss",
                    mode="min",       
                    max_t=20, 
                    
                    # Need to tune this particular variable 
                    reduction_factor=reduction_factor, 
                
            )
            
            bohb_search_analysis = tune.run(
                
                run_training,
                search_alg=bohb_search,
                scheduler=bohb_scheduler,
                name=f"HD_5_BOHB_config_test, SEED {seed},  top_n_percent: {top_n_percent}, num_samples: {num_samples}, random_fraction: {random_fraction}, bandwidth_factor: {bandwidth_factor}, reduction_factor: {reduction_factor}",
                # config=config,
                resources_per_trial={"cpu": 16, "gpu": 1},
                num_samples= -1,
                max_concurrent_trials=4,
                time_budget_s=4800, 
                storage_path="~/HD_5_ray_results_bohb_config_test",
            )
            
            ray.shutdown()
            
        # Once for loop has ended them im going to run the default search as baseline:
        ray.init()
            
        # search algo
        bohb_search = TuneBOHB(
            space=config_space,
            metric="loss",
            mode="min", 
            seed = seed, 
            max_concurrent=4,
            
        )
        
        # scheduler
        bohb_scheduler = HyperBandForBOHB(
                time_attr="training_iteration",
                metric="loss",
                mode="min",       
                max_t=20, 
                
                # this is the default but just going to set explicitly just to be sure
                reduction_factor=3, 
            
        )
        
        bohb_search_analysis = tune.run(
                
                run_training,
                search_alg=bohb_search,
                scheduler=bohb_scheduler,
                name=f"HD_5_BOHB_config_test, SEED {seed},  top_n_percent: DEFAULT, num_samples: DEFAULT, random_fraction: DEFAULT, bandwidth_factor: DEFAULT, reduction_factor: DEFAULT",
                # config=config,
                resources_per_trial={"cpu": 16, "gpu": 1},
                num_samples= -1,
                max_concurrent_trials=4,
                time_budget_s=4800, 
                storage_path="~/HD_5_ray_results_bohb_config_test",
            )
            
        ray.shutdown()
        
    print("!!! ALL TRIALS COMPLETED !!!")