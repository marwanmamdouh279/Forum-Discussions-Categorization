import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import re
import os
import time
from tkinter import Tk, Button


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Loadind the data
data = pd.read_csv("train.csv")

#preprocessing
data['Discussion'] = data['Discussion'].fillna('').astype(str)
texts = data['Discussion'].tolist()
labels = data['Category'].tolist()

# classes map
label_map = {
    'Politics': 0,
    'Sports': 1,
    'Media': 2,
    'Market & Economy': 3,
    'STEM': 4
}

# tokenization
class SubwordTokenizer:
    def __init__(self):
        self.vocab = {}
        self.reverse_vocab = {}
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.cls_token = "<CLS>"
        self.special_tokens = [self.pad_token, self.unk_token, self.cls_token]
        self.vocab_size = 0

    def build_vocab(self, texts):
        subwords = set()
        for text in texts:
            for word in re.findall(r'\b\w+\b', text.lower()):
                for i in range(1, len(word) + 1):
                    subwords.add(word[:i])
        self.vocab = {subword: idx + len(self.special_tokens) for idx, subword in enumerate(sorted(subwords))}
        for idx, token in enumerate(self.special_tokens):
            self.vocab[token] = idx
        self.reverse_vocab = {idx: word for word, idx in self.vocab.items()}
        self.vocab_size = len(self.vocab)

    def tokenize(self, text, max_length=128):
        subwords = []
        for word in re.findall(r'\b\w+\b', text.lower()):
            for i in range(1, len(word) + 1):
                subwords.append(self.vocab.get(word[:i], self.vocab[self.unk_token]))
        tokens = [self.vocab[self.cls_token]] + subwords[:max_length - 1]
        tokens += [self.vocab[self.pad_token]] * (max_length - len(tokens))
        return torch.tensor(tokens)


tokenizer = SubwordTokenizer()
tokenizer.build_vocab(texts)


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, label_map, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.label_map = label_map
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        if not text.strip():
            return None  # This will be handled by the collate_fn
        tokens = self.tokenizer.tokenize(text, max_length=self.max_length)
        if tokens is None or tokens.size(0) == 0:
            return None  # This will be handled by the collate_fn
        label = self.labels[idx] if self.labels else None
        return tokens, label

def collate_fn(batch):
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None, None
    input_ids, labels = zip(*batch)
    input_ids = torch.stack(input_ids, dim=0)
    labels = torch.tensor(labels, dtype=torch.long) if labels[0] is not None else None
    return input_ids, labels

train_dataset = TextDataset(texts, labels, tokenizer, label_map)
train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)


class InputEmbedding(nn.Module):
    def __init__(self, vocab_size, embed_size):
        super(InputEmbedding, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)

    def forward(self, input_ids):
        return self.embedding(input_ids)


class PositionalEncoding(nn.Module):
    def __init__(self, embed_size, max_len=128):
        super(PositionalEncoding, self).__init__()
        self.encoding = torch.zeros(max_len, embed_size)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_size, 2) * -(torch.log(torch.tensor(10000.0)) / embed_size))
        self.encoding[:, 0::2] = torch.sin(position * div_term)
        self.encoding[:, 1::2] = torch.cos(position * div_term)
        self.encoding = self.encoding.unsqueeze(0)

    def forward(self, x):
        return x + self.encoding[:, :x.size(1), :].to(x.device)


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_size, num_heads):
        super(MultiHeadAttention, self).__init__()
        assert embed_size % num_heads == 0, "Embedding size must be divisible by the number of heads"
        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads
        self.query = nn.Linear(embed_size, embed_size)
        self.key = nn.Linear(embed_size, embed_size)
        self.value = nn.Linear(embed_size, embed_size)
        self.fc_out = nn.Linear(embed_size, embed_size)

    def forward(self, values, keys, queries, mask=None):
        N = queries.shape[0]
        query_len, key_len, value_len = queries.shape[1], keys.shape[1], values.shape[1]
        queries = self.query(queries).view(N, query_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        keys = self.key(keys).view(N, key_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        values = self.value(values).view(N, value_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        energy = torch.einsum("nqhd,nkhd->nhqk", [queries, keys]) / (self.head_dim ** 0.5)
        if mask is not None:
            energy = energy.masked_fill(mask == 0, float("-1e20"))
        attention = torch.softmax(energy, dim=-1)
        out = torch.einsum("nhql,nlhd->nqhd", [attention, values]).permute(0, 2, 1, 3).contiguous()
        return self.fc_out(out.view(N, query_len, self.embed_size))


class TransformerBlock(nn.Module):
    def __init__(self, embed_size, num_heads, ff_hidden_dim, dropout=0.1):
        super(TransformerBlock, self).__init__()
        self.attention = MultiHeadAttention(embed_size, num_heads)
        self.ff = nn.Sequential(nn.Linear(embed_size, ff_hidden_dim), nn.ReLU(), nn.Linear(ff_hidden_dim, embed_size))
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attention_output = self.attention(x, x, x)
        x = self.norm1(x + self.dropout(attention_output))
        ff_output = self.ff(x)
        return self.norm2(x + self.dropout(ff_output))


class ClassificationHead(nn.Module):
    def __init__(self, embed_size, num_classes):
        super(ClassificationHead, self).__init__()
        self.fc = nn.Linear(embed_size, num_classes)

    def forward(self, x):
        return self.fc(x)


class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, embed_size, num_heads, ff_hidden_dim, num_classes, num_layers=2, max_length=128):
        super(TransformerClassifier, self).__init__()
        self.embedding_layer = InputEmbedding(vocab_size, embed_size)
        self.positional_encoding = PositionalEncoding(embed_size, max_len=max_length)
        self.transformer_blocks = nn.ModuleList([TransformerBlock(embed_size, num_heads, ff_hidden_dim) for _ in range(num_layers)])
        self.classification_head = ClassificationHead(embed_size, num_classes)

    def forward(self, x):
        x = self.embedding_layer(x)
        x = self.positional_encoding(x)
        for transformer in self.transformer_blocks:
            x = transformer(x)
        x = x.mean(dim=1)
        return self.classification_head(x)

# 0 Initialization
vocab_size = tokenizer.vocab_size
embed_size = 128
num_heads = 4
ff_hidden_dim = 256
num_classes = len(label_map)
num_layers = 2

model = TransformerClassifier(vocab_size, embed_size, num_heads, ff_hidden_dim, num_classes, num_layers).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# saving weights
model_weights_file = "transformer_weights.pth"


def save_weights():
    torch.save(model.state_dict(), model_weights_file)
def load_weights():
    if os.path.exists(model_weights_file):
        model.load_state_dict(torch.load(model_weights_file, weights_only=True))  
        model.eval()

load_weights()


def train_model():
    model.train()
    start_time = time.time()
    for epoch in range(10):
        total_loss = 0
        correct = 0
        total = 0
        for input_ids, labels in train_dataloader:
            input_ids, labels = input_ids.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(input_ids)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        accuracy = 100 * correct / total
        print(f"Epoch {epoch + 1}/10, Loss: {total_loss:.4f}, Accuracy: {accuracy:.2f}%")
    end_time = time.time()
    print(f"Training Time: {(end_time - start_time) / 60:.2f} minutes")
    save_weights()

def test_model():
    test_data = pd.read_csv("test.csv")
    test_texts = test_data['Discussion'].fillna('').astype(str).tolist()
    test_dataset = TextDataset(test_texts, None, tokenizer, label_map)
    test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)
    predictions = []
    model.eval()
    with torch.no_grad():
        for input_ids, _ in test_dataloader:
            if input_ids is None:
                continue
            input_ids = input_ids.to(device)
            outputs = model(input_ids)
            preds = outputs.argmax(dim=1).cpu().tolist()
            predictions.extend(preds)


    test_data['Predicted_Category'] = predictions
    test_data.to_csv("test_predictions.csv", index=False)
    print("Predictions saved to test_predictions.csv")


# GUI
root = Tk()
root.title("Transformer Classifier")
train_button = Button(root, text="Train", command=train_model)
train_button.pack()
test_button = Button(root, text="Test", command=test_model)
test_button.pack()
root.mainloop()
