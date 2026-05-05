The 2017 paper "Attention Is All You Need" fundamentally changed deep learning. The transformer architecture replaced recurrence with pure attention, enabling massive parallelization and the scaling laws that power GPT-4, Claude, and other frontier models.

#### Detailed Notes (70%)

- **The Problem RNNs Couldn't Solve:**
  - RNNs process tokens sequentially—you can't compute step `t` until step `t-1` is done. This prevents parallelization across the sequence dimension.
  - Long-range dependencies remain challenging even with LSTMs. Information from position 1 must travel through 50 LSTM cells to reach position 50.
  - The transformer's core insight: **use attention to let every position directly attend to every other position simultaneously.** No sequential bottleneck.

- **Self-Attention: The Core Mechanism**
  - Every token creates three vectors: **Query (Q):** "What am I looking for?" **Key (K):** "What do I contain?" **Value (V):** "What information do I pass on?"
  - **Scaled Dot-Product Attention:** `Attention(Q, K, V) = softmax(QK^T / √d_k) V`
    1. Compute similarity scores between all queries and keys: `QK^T`. This produces an `(n × n)` matrix where position `(i, j)` represents how much token `i` should attend to token `j`.
    2. Scale by `√d_k` to prevent the softmax from entering regions of extremely small gradients (the dot products grow with dimensionality).
    3. Softmax normalizes the attention scores to sum to 1 (a probability distribution over which tokens to attend to).
    4. Weighted sum of values: each token's output is an attention-weighted combination of all input values.
  - **Causal Masking (for autoregressive models like GPT):** Mask the upper triangle of the attention matrix so position `i` can only attend to positions `≤ i`. This prevents "cheating" by looking at future tokens during training.

- **Multi-Head Attention: Looking from Multiple Perspectives**
  - Instead of one attention function, run `h` parallel attention heads (typically 8-64), each with its own Q, K, V projections.
  - Each head can specialize in different relationships: syntactic (subject-verb agreement), semantic (coreference), positional (nearby context).
  - Concatenate all head outputs and project back to model dimension: `MultiHead = Concat(head_1, ..., head_h) W_O`.
  - Heads have dimension `d_k = d_model / h`, keeping total computation roughly constant.

- **The Transformer Block (Encoder):**
  1. **Multi-Head Self-Attention** with residual connection and layer norm: `x = LayerNorm(x + Attention(x))`
  2. **Feed-Forward Network** (two linear layers with activation, typically GELU): `x = LayerNorm(x + FFN(x))`
  3. The FFN is applied independently to each position, making it parallelizable. It's where most of the model's "knowledge" is stored (in larger models, the FFN dominates parameter count).

- **Positional Encoding: Teaching Attention About Order**
  - Self-attention is permutation-invariant—it doesn't know which token is first. Positional encodings inject this information.
  - **Sinusoidal (original):** `PE(pos, 2i) = sin(pos / 10000^(2i/d))`, `PE(pos, 2i+1) = cos(...)`. Fixed patterns that the model can learn to attend to relative positions.
  - **Learned (modern):** Just learn an embedding for each position. Simpler, often equally effective. Used in GPT and BERT.

- **The Transformer Taxonomy:**
  - **Encoder-only (BERT, RoBERTa):** Bidirectional self-attention. Good for understanding tasks: classification, NER, sentiment analysis. Pretrained via masked language modeling (predict masked tokens).
  - **Decoder-only (GPT family):** Causal (unidirectional) self-attention. Good for generation tasks. Pretrained via next-token prediction. This is the architecture behind ChatGPT and most modern LLMs.
  - **Encoder-Decoder (T5, BART):** Full transformer with both encoder and cross-attention. Good for sequence-to-sequence tasks: translation, summarization. The decoder attends to both its own previous outputs and the encoder's output.

#### Code Example: Transformer from Scratch with Attention Visualization (30%)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math

device = torch.device('cpu')

print("=" * 70)
print("TRANSFORMER DEEP DIVE: ATTENTION IS ALL YOU NEED")
print("=" * 70)

# ===========================
# 1. SCALED DOT-PRODUCT ATTENTION (MANUAL)
# ===========================
def visualize_attention_mechanism():
    """Visual demonstration of how scaled dot-product attention works."""
    # Create a simple sentence: "The cat sat on the mat"
    tokens = ["The", "cat", "sat", "on", "the", "mat"]
    n_tokens = len(tokens)
    
    # Simulate embeddings (random for demo)
    np.random.seed(42)
    d_k = 4
    embeddings = np.random.randn(n_tokens, d_k) * 0.5
    
    # Simulate Q, K, V (in practice, these are learned linear projections)
    W_Q = np.eye(d_k) * 0.8
    W_K = np.eye(d_k) * 0.8
    W_V = np.eye(d_k)
    
    Q = embeddings @ W_Q
    K = embeddings @ W_K
    V = embeddings @ W_V
    
    # Compute attention scores
    scores = Q @ K.T / np.sqrt(d_k)  # Scale by sqrt(d_k)
    attention_weights = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
    
    # Compute output as weighted sum of values
    output = attention_weights @ V
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot 1: Attention Scores (before softmax)
    sns.heatmap(scores, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                xticklabels=tokens, yticklabels=tokens, ax=axes[0])
    axes[0].set_title('Raw Attention Scores\n(QK^T / √d_k)', fontweight='bold')
    axes[0].set_xlabel('Key'); axes[0].set_ylabel('Query')
    
    # Plot 2: Attention Weights (after softmax)
    sns.heatmap(attention_weights, annot=True, fmt='.2f', cmap='YlOrRd',
                xticklabels=tokens, yticklabels=tokens, ax=axes[1])
    axes[1].set_title('Attention Weights\n(Softmax per Row)', fontweight='bold')
    axes[1].set_xlabel('Attended To (Key)'); axes[1].set_ylabel('Attending From (Query)')
    
    # Plot 3: Attention Flow (who attends to whom)
    axes[2].barh(range(n_tokens), attention_weights.sum(axis=0), color='teal', alpha=0.7)
    axes[2].set_yticks(range(n_tokens))
    axes[2].set_yticklabels(tokens)
    axes[2].set_xlabel('Total Attention Received')
    axes[2].set_title('Which Tokens Receive Most Attention?', fontweight='bold')
    axes[2].invert_yaxis()
    
    plt.suptitle('Scaled Dot-Product Attention: From Scores to Weights', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    return attention_weights

attn_weights = visualize_attention_mechanism()

# ===========================
# 2. FULL TRANSFORMER BLOCK IMPLEMENTATION
# ===========================
class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention with proper scaling and masking."""
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # Combined QKV projection for efficiency
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.shape
        
        # Compute Q, K, V in one shot and reshape for multi-head
        qkv = self.qkv(x)  # (B, L, 3*d_model)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.n_heads, self.d_k)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, n_heads, L, d_k)
        Q, K, V = qkv[0], qkv[1], qkv[2]
        
        # Scaled dot-product attention
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B, h, L, L)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Weighted sum of values
        attn_output = attn_weights @ V  # (B, h, L, d_k)
        
        # Reshape back
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(
            batch_size, seq_len, d_model
        )
        
        return self.out_proj(attn_output), attn_weights

class FeedForward(nn.Module):
    """Position-wise Feed-Forward Network."""
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.net(x)

class TransformerEncoderBlock(nn.Module):
    """Complete transformer encoder block: Attention + FFN with residuals."""
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        # Self-attention with residual
        attn_out, attn_weights = self.self_attn(self.norm1(x), mask)
        x = x + self.dropout(attn_out)
        # FFN with residual
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights

class MiniTransformer(nn.Module):
    """A minimal transformer for demonstration."""
    def __init__(self, vocab_size, d_model=128, n_heads=4, d_ff=256, 
                 n_layers=2, max_seq_len=100, dropout=0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        
        self.encoder_blocks = nn.ModuleList([
            TransformerEncoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        self.norm_final = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
    
    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape
        
        # Token + Position embeddings
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.dropout(x)
        
        # Through all encoder blocks
        all_attn_weights = []
        for block in self.encoder_blocks:
            x, attn_weights = block(x)
            all_attn_weights.append(attn_weights)
        
        x = self.norm_final(x)
        logits = self.lm_head(x)
        
        return logits, all_attn_weights

# ===========================
# 3. DEMONSTRATE WITH SIMPLE DATA
# ===========================
print("\n--- Building and Testing Mini Transformer ---")
vocab_size = 50
model = MiniTransformer(vocab_size=vocab_size, d_model=64, n_heads=4, 
                        d_ff=128, n_layers=2)

# Create random input (simulating tokenized text)
batch_size = 4
seq_len = 16
input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

# Forward pass
logits, all_attn_weights = model(input_ids)
print(f"Input shape: {input_ids.shape}")
print(f"Output logits shape: {logits.shape}")
print(f"Number of attention weight matrices: {len(all_attn_weights)}")
print(f"Attention weights shape (per layer): {all_attn_weights[0].shape}")
print(f"  → (Batch, Heads, Query_len, Key_len): ({batch_size}, 4, {seq_len}, {seq_len})")

# ===========================
# 4. ATTENTION HEAD VISUALIZATION
# ===========================
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.ravel()

layer_idx = 0  # Visualize first encoder block
head_weights = all_attn_weights[layer_idx][0].detach().numpy()  # First batch item

for head in range(model.n_heads if hasattr(model, 'n_heads') else 4):
    ax = axes[head]
    sns.heatmap(head_weights[head], cmap='YlOrRd', ax=ax, 
                xticklabels=False, yticklabels=False,
                cbar_kws={'label': 'Attention Weight'})
    ax.set_title(f'Head {head + 1}', fontweight='bold')
    ax.set_xlabel('Key Position')
    ax.set_ylabel('Query Position')

# Show average attention across heads
avg_attn = head_weights.mean(axis=0)
for i in range(4, 8):
    axes[i].imshow(np.zeros((10, 10)), cmap='gray_r')
    # Remove extra axes
    axes[i].axis('off')

plt.suptitle('Multi-Head Attention: Each Head Learns Different Patterns', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ===========================
# 5. CAUSAL MASKING DEMONSTRATION
# ===========================
print("\n--- Causal Masking for Autoregressive Models ---")
# Create a causal mask (lower triangular = allowed to attend)
mask_size = 8
causal_mask = torch.tril(torch.ones(mask_size, mask_size))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Without mask (full bidirectional attention)
full_attn = torch.softmax(torch.randn(mask_size, mask_size), dim=-1)
sns.heatmap(full_attn.numpy(), annot=True, fmt='.2f', cmap='YlOrRd', ax=axes[0],
            xticklabels=range(1, mask_size+1), yticklabels=range(1, mask_size+1))
axes[0].set_title('Bidirectional Attention\n(BERT/Encoder)', fontweight='bold')
axes[0].set_xlabel('Key'); axes[0].set_ylabel('Query')

# With causal mask
masked_scores = torch.randn(mask_size, mask_size)
masked_scores = masked_scores.masked_fill(causal_mask == 0, float('-inf'))
causal_attn = torch.softmax(masked_scores, dim=-1)
sns.heatmap(causal_attn.numpy(), annot=True, fmt='.2f', cmap='YlOrRd', ax=axes[1],
            xticklabels=range(1, mask_size+1), yticklabels=range(1, mask_size+1))
axes[1].set_title('Causal Attention\n(GPT/Decoder - Autoregressive)', fontweight='bold')
axes[1].set_xlabel('Key'); axes[1].set_ylabel('Query')

plt.suptitle('Attention Masking: The Core Difference Between Encoders and Decoders', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

print("""
Key Transformer Insights:
  - Self-attention computes pairwise interactions between ALL tokens simultaneously → O(n²) complexity
  - Multi-head attention allows specialization: syntax, semantics, position, rare words
  - Residual connections are CRITICAL—without them, deep transformers don't converge
  - LayerNorm placement (Pre-LN vs Post-LN) significantly impacts training stability
  - The scaling factor √d_k prevents gradient vanishing in high dimensions
  - FFN layers contain most of the model's learned knowledge (2/3 of parameters in large models)
""")
```

**Senior Developer Insight:** The attention visualization reveals why transformers are so powerful: each token can directly attend to every other token, creating a fully connected graph of relationships. This is both the strength (capturing long-range dependencies) and the weakness (O(n²) complexity). The causal mask demonstration shows the key architectural difference between BERT (bidirectional, good for understanding) and GPT (unidirectional, good for generation). In production, I use pre-trained transformer models (via Hugging Face) for almost all NLP tasks—training from scratch requires massive compute. The key engineering decisions are: which pretrained model to fine-tune (BERT for classification, T5 for seq2seq, GPT for generation), how to handle context length limitations, and how to serve these large models efficiently.

---
