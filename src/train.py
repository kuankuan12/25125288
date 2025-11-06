import os
import torch
import torch.nn as nn
import argparse
import random
import numpy as np
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from model import BERTEncoder

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=42, help='Random seed')
parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
parser.add_argument('--pos-encoding', type=str, default='pos-encoding', choices=['pos-encoding', 'no-pos-encoding'], help='Positional encoding setting')
parser.add_argument('--n-head', type=int, default=1, help='Number of attention heads')
args = parser.parse_args()
args.pos_encoding = (args.pos_encoding == 'pos-encoding')

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(args.seed)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cache_dir = os.path.join(base_dir, 'dataset')
data_path = os.path.join(cache_dir, 'tiny_shakespeare', 'default', '1.0.0', 'b5b13969f09fe8707337f6cb296314fbe06960bd9a868dca39e713e163d27b5e')
train_file = os.path.join(data_path, 'tiny_shakespeare-train.arrow')
val_file = os.path.join(data_path, 'tiny_shakespeare-validation.arrow')

import logging
logging.getLogger("datasets").setLevel(logging.ERROR)
train_dataset_raw = load_dataset('arrow', data_files={'train': train_file})['train']
val_dataset_raw = load_dataset('arrow', data_files={'validation': val_file})['validation']
text = train_dataset_raw[0]['text']

chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

PAD_IDX = char_to_idx.get(' ', 0)
MASK_IDX = vocab_size
CLS_IDX = vocab_size + 1
SEP_IDX = vocab_size + 2
vocab_size_with_special = vocab_size + 3

seq_len = 128
mask_prob = 0.15

class TextDataset(Dataset):
    def __init__(self, text, seq_len):
        self.data = [char_to_idx[ch] for ch in text]
        self.seq_len = seq_len
        
    def __len__(self):
        return len(self.data) // self.seq_len
    
    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len
        tokens = self.data[start:end]
        if len(tokens) < self.seq_len:
            tokens += [PAD_IDX] * (self.seq_len - len(tokens))
        return torch.tensor(tokens, dtype=torch.long)

def create_mlm_batch(tokens):
    input_ids = tokens.clone()
    labels = tokens.clone()
    
    rand = torch.rand(tokens.shape, device=tokens.device)
    mask_arr = (rand < mask_prob) * (tokens != PAD_IDX)
    
    prob = torch.rand(tokens.shape, device=tokens.device)
    mask_indices = mask_arr & (prob < 0.8)
    input_ids[mask_indices] = MASK_IDX
    
    random_indices = mask_arr & (prob >= 0.8) & (prob < 0.9)
    random_tokens = torch.randint(0, vocab_size, (random_indices.sum(),), dtype=torch.long, device=tokens.device)
    input_ids[random_indices] = random_tokens
    
    labels[~mask_arr] = -100
    return input_ids, labels

train_text = train_dataset_raw[0]['text']
val_text = val_dataset_raw[0]['text']

train_dataset = TextDataset(train_text, seq_len)
val_dataset = TextDataset(val_text, seq_len)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

model = BERTEncoder(vocab_size_with_special, d_model=128, n_layers=4, n_head=args.n_head, d_ff=512, use_pos_encoding=args.pos_encoding).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss(ignore_index=-100)

epochs = args.epochs
save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_save')
os.makedirs(save_dir, exist_ok=True)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
history = {'train_loss': [], 'val_loss': [], 'lr': []}

print(f'Device: {device}')
print(f'Vocab size: {vocab_size_with_special}')
print(f'Train size: {len(train_dataset)}, Val size: {len(val_dataset)}')
print(f'Train batches: {len(train_loader)}, Val batches: {len(val_loader)}')
print('='*60)

best_loss = float('inf')

with open(os.path.join(save_dir, 'metrics.txt'), 'w') as f:
    f.write('')

for epoch in range(epochs):
    model.train()
    train_loss = 0
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
    for tokens in pbar:
        tokens = tokens.to(device)
        input_ids, labels = create_mlm_batch(tokens)
        pad_mask = (input_ids != PAD_IDX)
        
        optimizer.zero_grad()
        output = model(input_ids, mask=pad_mask)
        loss = criterion(output.view(-1, vocab_size_with_special), labels.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        train_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    train_loss /= len(train_loader)
    
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for tokens in val_loader:
            tokens = tokens.to(device)
            input_ids, labels = create_mlm_batch(tokens)
            pad_mask = (input_ids != PAD_IDX)
            output = model(input_ids, mask=pad_mask)
            loss = criterion(output.view(-1, vocab_size_with_special), labels.view(-1))
            val_loss += loss.item()
    
    val_loss /= len(val_loader)
    current_lr = scheduler.get_last_lr()[0]
    
    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['lr'].append(current_lr)
    
    with open(os.path.join(save_dir, 'metrics.txt'), 'a') as f:
        f.write(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, LR={current_lr:.6f}\n")
    
    print(f'Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {current_lr:.6f}')
    
    if val_loss < best_loss:
        best_loss = val_loss
        torch.save(model.state_dict(), os.path.join(save_dir, 'best.pt'))
        print(f'Best model saved with val loss: {best_loss:.4f}')
    
    torch.save(model.state_dict(), os.path.join(save_dir, 'last.pt'))
    scheduler.step()

results_dir = os.path.join(base_dir, 'results')
os.makedirs(results_dir, exist_ok=True)

plt.figure(figsize=(10, 6))
plt.plot(history['val_loss'], label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Validation Loss Curve')
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(results_dir, 'val_loss.png'))