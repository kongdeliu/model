from pathlib import Path

# gpt_train.py
# 从零训练一个教学版 GPT（Decoder-only Transformer）
# 环境：Python 3.10+，PyTorch 2.x
# 数据：项目目录下的 input.txt（UTF-8 纯文本）

import math
import os
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
# 1. 配置
# ----------------------------
CONFIG = {
    "batch_size": 8,         # 单次前向的 micro-batch；保持小以压低 GPU 瞬时功耗
    "grad_accum": 2,         # 梯度累积步数：8 x 2 = 等效 batch_size 16
    "block_size": 256,       # 上下文长度
    "max_iters": 5000,       # 训练步数
    "eval_interval": 500,
    "eval_iters": 50,
    "learning_rate": 3e-4,
    "n_embd": 768,
    "n_head": 12,
    "n_layer": 12,
    "dropout": 0.1,
    "grad_clip": 1.0,
    "seed": 1337,
}

DATA_PATH = Path(r"D:\project\model\20261215\input.txt")
CHECKPOINT_PATH = Path("gpt_checkpoint.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 限制 CPU 线程数：避免全核满载叠加 GPU 峰值功耗，触发电源过流保护导致整机断电重启。
torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))

AMP_ENABLED = DEVICE == "cuda"
scaler = torch.amp.GradScaler(enabled=AMP_ENABLED)


# ----------------------------
# 2. 随机种子与数据处理
# ----------------------------
random.seed(CONFIG["seed"])
torch.manual_seed(CONFIG["seed"])
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(CONFIG["seed"])

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "找不到 input.txt。请在 gpt_train.py 同一目录放入 UTF-8 纯文本语料。"
    )

text = DATA_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
if len(text) < 100:
    raise ValueError("语料太短。请准备至少几千字，建议数十万字或更多。")

# 教学版字符级 Tokenizer：每个不同字符对应一个整数 ID。
# 生产级大模型通常使用 BPE / SentencePiece 等子词 Tokenizer。
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}

def encode(s: str):
    return [stoi[ch] for ch in s if ch in stoi]

def decode(ids):
    return "".join(itos[int(i)] for i in ids)

all_ids = torch.tensor(encode(text), dtype=torch.long)
split_at = int(0.9 * len(all_ids))
train_data = all_ids[:split_at]
val_data = all_ids[split_at:]

# 根据语料长度自动限制上下文长度，避免小语料无法取 batch。
block_size = min(
    CONFIG["block_size"],
    len(train_data) - 1,
    len(val_data) - 1,
)
if block_size < 8:
    raise ValueError("训练集或验证集太短，请增加 input.txt 的文本量。")

def get_batch(split: str):
    data = train_data if split == "train" else val_data
    starts = torch.randint(
        low=0,
        high=len(data) - block_size,
        size=(CONFIG["batch_size"],),
    )
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(DEVICE), y.to(DEVICE)


# ----------------------------
# 3. GPT 网络结构
# ----------------------------
class Head(nn.Module):
    """单个因果自注意力头。"""

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(CONFIG["n_embd"], head_size, bias=False)
        self.query = nn.Linear(CONFIG["n_embd"], head_size, bias=False)
        self.value = nn.Linear(CONFIG["n_embd"], head_size, bias=False)
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size)),
        )
        self.dropout = nn.Dropout(CONFIG["dropout"])

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)

        # 注意力分数：[B, T, T]
        weights = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)

        # 屏蔽当前位置右侧的未来 Token，防止模型“偷看答案”。
        weights = weights.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf"),
        )
        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        v = self.value(x)
        out = weights @ v
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(head_size) for _ in range(num_heads)]
        )
        self.proj = nn.Linear(num_heads * head_size, CONFIG["n_embd"])
        self.dropout = nn.Dropout(CONFIG["dropout"])

    def forward(self, x):
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(CONFIG["dropout"]),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Pre-LayerNorm Transformer Block。"""

    def __init__(self):
        super().__init__()
        head_size = CONFIG["n_embd"] // CONFIG["n_head"]
        self.sa = MultiHeadAttention(CONFIG["n_head"], head_size)
        self.ffwd = FeedForward(CONFIG["n_embd"])
        self.ln1 = nn.LayerNorm(CONFIG["n_embd"])
        self.ln2 = nn.LayerNorm(CONFIG["n_embd"])

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, CONFIG["n_embd"])
        self.position_embedding = nn.Embedding(block_size, CONFIG["n_embd"])
        self.blocks = nn.Sequential(
            *[Block() for _ in range(CONFIG["n_layer"])]
        )
        self.ln_f = nn.LayerNorm(CONFIG["n_embd"])
        self.lm_head = nn.Linear(CONFIG["n_embd"], vocab_size)

        # 权重共享：输入 Token Embedding 与输出词表投影共享参数。
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        if T > block_size:
            raise ValueError(f"输入长度 {T} 超过 block_size={block_size}")

        tok = self.token_embedding(idx)
        pos_ids = torch.arange(T, device=idx.device)
        pos = self.position_embedding(pos_ids)
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(B * T, vocab_size),
                targets.reshape(B * T),
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        self.eval()
        for _ in range(max_new_tokens):
            # 只保留模型可处理的最近 block_size 个 Token。
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)

            if top_k is not None:
                k = min(top_k, logits.size(-1))
                values, _ = torch.topk(logits, k)
                logits[logits < values[:, [-1]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx


# ----------------------------
# 4. 初始化模型与优化器
# ----------------------------
model = GPTLanguageModel().to(DEVICE)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=CONFIG["learning_rate"],
    weight_decay=0.1,
)

num_params = sum(p.numel() for p in model.parameters())
print(f"设备: {DEVICE}")
print(f"语料字符数: {len(all_ids):,}")
print(f"词表大小: {vocab_size:,}")
print(f"上下文长度: {block_size}")
print(f"模型参数量: {num_params / 1e6:.2f} M")


# ----------------------------
# 5. 评估函数
# ----------------------------
@torch.no_grad()
def estimate_loss():
    model.eval()
    results = {}
    for split in ("train", "val"):
        losses = torch.zeros(CONFIG["eval_iters"])
        for k in range(CONFIG["eval_iters"]):
            xb, yb = get_batch(split)
            with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=AMP_ENABLED):
                _, loss = model(xb, yb)
            losses[k] = loss.item()
        results[split] = losses.mean().item()
    model.train()
    return results


# ----------------------------
# 6. 训练循环
# ----------------------------
best_val_loss = float("inf")

for step in range(CONFIG["max_iters"]):
    if step % CONFIG["eval_interval"] == 0 or step == CONFIG["max_iters"] - 1:
        metrics = estimate_loss()
        print(
            f"step {step:5d} | "
            f"train loss {metrics['train']:.4f} | "
            f"val loss {metrics['val']:.4f}"
        )

        if metrics["val"] < best_val_loss:
            best_val_loss = metrics["val"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": CONFIG,
                    "block_size": block_size,
                    "vocab_size": vocab_size,
                    "stoi": stoi,
                    "itos": itos,
                    "best_val_loss": best_val_loss,
                },
                CHECKPOINT_PATH,
            )
            print(f"已保存最佳模型: {CHECKPOINT_PATH}")

    # 梯度累积：等效大 batch，但瞬时只跑 micro-batch，压低功耗峰值。
    optimizer.zero_grad(set_to_none=True)
    for _ in range(CONFIG["grad_accum"]):
        xb, yb = get_batch("train")
        with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=AMP_ENABLED):
            _, loss = model(xb, yb)
        scaler.scale(loss / CONFIG["grad_accum"]).backward()

    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        CONFIG["grad_clip"],
    )
    scaler.step(optimizer)
    scaler.update()

# 无论最后一步验证结果如何，另存最终状态。
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "config": CONFIG,
        "block_size": block_size,
        "vocab_size": vocab_size,
        "stoi": stoi,
        "itos": itos,
        "best_val_loss": best_val_loss,
    },
    "gpt_final.pt",
)
print("训练完成，最终模型已保存为 gpt_final.pt")


# ----------------------------
# 7. 加载最佳模型并生成文本
# ----------------------------
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False,  # checkpoint 含有词表字典
)

# 使用最佳模型参数进行生成。
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

prompt = "人工智能"
prompt_ids = [stoi[ch] for ch in prompt if ch in stoi]
if not prompt_ids:
    prompt_ids = [0]

context = torch.tensor([prompt_ids], dtype=torch.long, device=DEVICE)
generated = model.generate(
    context,
    max_new_tokens=300,
    temperature=0.8,
    top_k=50,
)

print("\n========== 生成结果 ==========")
print(decode(generated[0].tolist()))
