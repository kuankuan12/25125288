import torch
import torch.nn as nn
import argparse
import random
import numpy as np
from model import BERTEncoder
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
import os
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=42, help='Random seed')
parser.add_argument('--pos-encoding', type=str, default='pos-encoding', choices=['pos-encoding', 'no-pos-encoding'], help='Positional encoding setting')
parser.add_argument('--n-head', type=int, default=8, help='Number of attention heads')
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
test_file = os.path.join(data_path, 'tiny_shakespeare-test.arrow')

import logging
logging.getLogger("datasets").setLevel(logging.ERROR)
train_dataset_raw = load_dataset('arrow', data_files={'train': train_file})['train']
test_dataset_raw = load_dataset('arrow', data_files={'test': test_file})['test']
text = train_dataset_raw[0]['text']

chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

MASK_IDX = vocab_size
PAD_IDX = char_to_idx.get(' ', 0)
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

test_text = test_dataset_raw[0]['text']
test_dataset = TextDataset(test_text, seq_len)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

model = BERTEncoder(vocab_size_with_special, d_model=128, n_layers=4, n_head=args.n_head, d_ff=512, use_pos_encoding=args.pos_encoding).to(device)
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_save', 'best.pt')
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

criterion = nn.CrossEntropyLoss(ignore_index=-100)
total_loss = 0
total_correct = 0
total_top3_correct = 0
total_top5_correct = 0
total_masked = 0

with torch.no_grad():
    for tokens in test_loader:
        tokens = tokens.to(device)
        input_ids, labels = create_mlm_batch(tokens)
        pad_mask = (input_ids != PAD_IDX)
        
        output = model(input_ids, mask=pad_mask)
        loss = criterion(output.view(-1, vocab_size_with_special), labels.view(-1))
        total_loss += loss.item()
        
        predictions = torch.argmax(output, dim=-1)
        mask_positions = (labels != -100)
        
        output_flat = output.view(-1, vocab_size_with_special)
        labels_flat = labels.view(-1)
        mask_flat = mask_positions.view(-1)
        
        correct = (predictions.view(-1) == labels_flat) & mask_flat
        total_correct += correct.sum().item()
        
        top3_pred = torch.topk(output_flat, k=3, dim=-1)[1]
        top3_correct = (top3_pred == labels_flat.unsqueeze(-1)).any(dim=-1) & mask_flat
        total_top3_correct += top3_correct.sum().item()
        
        top5_pred = torch.topk(output_flat, k=5, dim=-1)[1]
        top5_correct = (top5_pred == labels_flat.unsqueeze(-1)).any(dim=-1) & mask_flat
        total_top5_correct += top5_correct.sum().item()
        
        total_masked += mask_flat.sum().item()

test_loss = total_loss / len(test_loader)
test_perplexity = np.exp(test_loss)
test_accuracy = total_correct / total_masked if total_masked > 0 else 0
test_top3_accuracy = total_top3_correct / total_masked if total_masked > 0 else 0
test_top5_accuracy = total_top5_correct / total_masked if total_masked > 0 else 0

total_params = sum(p.numel() for p in model.parameters())

results_dir = os.path.join(base_dir, 'results')
os.makedirs(results_dir, exist_ok=True)

results_df = pd.DataFrame({
    'Metric': ['Test Loss', 'Perplexity', 'Top-1 Accuracy', 'Top-3 Accuracy', 'Top-5 Accuracy', 'Total Parameters'],
    'Value': [
        f'{test_loss:.4f}',
        f'{test_perplexity:.2f}',
        f'{test_accuracy:.4f}',
        f'{test_top3_accuracy:.4f}',
        f'{test_top5_accuracy:.4f}',
        f'{total_params:,}'
    ]
})

results_df.to_csv(os.path.join(results_dir, 'test_metrics.csv'), index=False)
print(f'Test Loss: {test_loss:.4f}')
print(f'Perplexity: {test_perplexity:.2f}')
print(f'Top-1 Accuracy: {test_accuracy:.4f}')
print(f'Top-3 Accuracy: {test_top3_accuracy:.4f}')
print(f'Top-5 Accuracy: {test_top5_accuracy:.4f}')
print(f'Total Parameters: {total_params:,}')

print("样本预测")
def predict_masked_text(model, text, mask_positions, device):
    filtered_text = ''.join([ch for ch in text if ch in char_to_idx])
    if len(filtered_text) == 0:
        return text, text, text
    
    tokens = [char_to_idx[ch] for ch in filtered_text]
    input_tokens = tokens.copy()
    for pos in mask_positions:
        if pos < len(input_tokens):
            input_tokens[pos] = MASK_IDX
    if len(input_tokens) > seq_len:
        input_tokens = input_tokens[:seq_len]
    elif len(input_tokens) < seq_len:
        input_tokens = input_tokens + [PAD_IDX] * (seq_len - len(input_tokens))
    
    input_tensor = torch.tensor(input_tokens, dtype=torch.long).unsqueeze(0).to(device)
    pad_mask = (input_tensor != PAD_IDX)
    
    with torch.no_grad():
        output = model(input_tensor, mask=pad_mask)
        predictions = torch.argmax(output, dim=-1)[0].cpu().numpy()
    original_text = filtered_text
    masked_text = ''.join([idx_to_char[t] if t != MASK_IDX else '[MASK]' for t in input_tokens[:len(filtered_text)]])
    predicted_text = ''.join([idx_to_char[predictions[i]] if i in mask_positions and i < len(predictions) else ch 
                             for i, ch in enumerate(filtered_text)])
    
    return original_text, masked_text, predicted_text
sample_texts = []
test_text_full = test_dataset_raw[0]['text']
for i in range(0, min(500, len(test_text_full) - seq_len), seq_len):
    sample = test_text_full[i:i+seq_len]
    filtered_sample = ''.join([ch for ch in sample if ch in char_to_idx])
    if len(filtered_sample) > 10:  
        sample_texts.append(filtered_sample)
    if len(sample_texts) >= 5:  
        break

for i, sample in enumerate(sample_texts[:3]):
    if len(sample) < 3:
        continue
    mask_positions = random.sample(range(len(sample)), min(3, len(sample)))
    original, masked, predicted = predict_masked_text(model, sample, mask_positions, device)
    print(f"原始文本\n: {original}")
    print(f"预测结果\n: {predicted}")
    
