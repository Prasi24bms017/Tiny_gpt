# Tiny_gpt
# Tiny GPT From Scratch 

A small GPT-style character-level language model built using **Python and PyTorch**, as a hands-on project to understand the basics of how GPT-like models work.

The goal was to implement the core components of a Transformer-based language model and train it to generate text.

##  What I Built

- Character-level tokenization
- Token and positional embeddings
- Self-attention with causal masking
- Multi-head self-attention
- Feed-forward neural network
- Transformer blocks with residual connections and layer normalization
- Next-character prediction and text generation

##  Model Configuration

| Parameter | Value |
|---|---|
| Dataset | Tiny Shakespeare |
| Tokenization | Character-level |
| Embedding dimension | 64 |
| Context length | 64 |
| Attention heads | 4 |
| Transformer blocks | 2 |
| Training steps | 100 |
| Framework | PyTorch |

##  Tech Stack

- Python
- PyTorch
- VS Code

##  Project Structure

```text
Tiny_gpt/
│
├── demo.py
├── transformer_blocks.py
├── README.md
└── input.txt  (download separately)
```

## 🚀 Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/Prasi24bms017/Tiny_gpt.git
cd Tiny_gpt
```

**2. Install PyTorch**

```bash
pip install torch
```

**3. Download the dataset**

```bash
curl.exe -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o input.txt
```

**4. Run the model**

```bash
python demo.py
```

##  Training

The model was trained for 100 update steps using randomly sampled batches. The training loss decreased from approximately **4.28 to 2.64** during the run.

##  What I Learned

This project helped me get hands-on experience with:
- How self-attention helps a model process context.
- How Transformer blocks are structured.
- How next-token prediction works.
- How a trained model can generate new text.

The generated output is still quite rough, as expected from such a small model trained for a limited number of steps. There's plenty more to explore!

---

**Built as a learning project by Prasi Mishra**

[GitHub Repository](https://github.com/Prasi24bms017/Tiny_gpt)
