import torch
import torch.nn as nn

# 自注意力机制
class SelfAttention(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
      
        self.dropout = nn.Dropout(dropout)
        self.softmax = nn.Softmax(dim=-1)
        
    def forward(self, q, k, v, mask=None):
        # batch：一次送到模型的句子数，
        # q query向量，
        # mask 掩码，用于忽略一些位置的注意力
        d_k = q.size(-1)
        scores = q @ k.transpose(-2, -1) / d_k ** 0.5
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        scores = self.softmax(scores)
        scores = self.dropout(scores)
        output = scores @ v
        return output, scores

# 多头注意力机制
class MultiHeadAttention(nn.Module):
      def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.fc = nn.Linear(d_model, d_model)
        
        self.attention = SelfAttention(dropout)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        
      def forward(self, q,k,v, mask=None):
        batch_size = q.size(0)
        q = self.wq(q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.wk(k).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.wv(v).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        output,atten = self.attention(q, k, v, mask)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.n_heads * self.d_k)
        output = self.fc(output)
        output = self.dropout(output)
        output = self.norm(output + q)
        return output, atten
  
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.fc = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.relu = nn.ReLU()
    def forward(self, x):
        out = self.w1(x)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc(out)
        return self.norm(out + x)
  
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.feedforward = FeedForward(d_model, d_ff, dropout)
        
    def forward(self, x, mask=None):
        output, atten = self.attention(x, x, x, mask)
        output = self.feedforward(output)
        return output, atten
