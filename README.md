# Building a Large Language Model from Scratch

A comprehensive implementation of a GPT-style transformer model built from the ground up using PyTorch. This project demonstrates the fundamental concepts and architecture behind modern large language models through a step-by-step implementation.

## 🚀 Project Overview

This repository contains a complete implementation of a GPT model trained on a literary text dataset. The project covers all essential components of transformer architecture and includes practical training, evaluation, and text generation capabilities.

## 📋 Features

- **Complete GPT Architecture**: Implements all core components including:
  - Multi-head self-attention mechanism
  - Layer normalization
  - Feed-forward networks
  - Positional embeddings
  - Token embeddings

- **Training Pipeline**: Full training loop with:
  - Data loading and preprocessing
  - Loss calculation and optimization
  - Model evaluation and validation
  - Progress tracking and visualization

- **Text Generation**: Advanced text generation with:
  - Temperature scaling for creativity control
  - Top-k sampling for quality filtering
  - Configurable context length and generation parameters

- **Model Management**: Save/load functionality for:
  - Model parameters
  - Optimizer states
  - Training checkpoints

## 🏗️ Architecture Details

### Model Configuration
- **Vocabulary Size**: 50,257 tokens (GPT-2 tokenizer)
- **Context Length**: 256 tokens
- **Embedding Dimension**: 768
- **Number of Heads**: 12
- **Number of Layers**: 12
- **Total Parameters**: ~162 million

### Key Components

1. **Tokenizer**: Uses GPT-2 tokenizer via `tiktoken` library
2. **Embeddings**: Combined token and positional embeddings
3. **Transformer Blocks**: Multi-head attention + feed-forward networks
4. **Layer Normalization**: Pre-norm architecture for stable training
5. **Output Head**: Linear projection to vocabulary size

## 📊 Training Results

The model was trained for 50 epochs on a literary text dataset:
- **Initial Training Loss**: 10.062
- **Final Training Loss**: ~0.762
- **Validation Loss**: ~6.372
- **Training Time**: ~2-3 minutes (CUDA)

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+
- PyTorch 2.0+
- CUDA support (recommended)

### Dependencies
```bash
pip install torch tiktoken matplotlib
```

## 📖 Usage

### 1. Training the Model
```python
# Load your text data
with open("your_text_file.txt", "r", encoding="utf-8") as f:
    text_data = f.read()

# Create data loaders
train_loader = create_dataloader_v1(
    text_data, batch_size=2, max_length=256, stride=256
)

# Initialize model and optimizer
model = GPTModel(GPT_CONFIG_124M)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)

# Train the model
train_losses, val_losses, tokens_seen = train_model_simple(
    model, train_loader, val_loader, optimizer, device,
    num_epochs=50, eval_freq=5, eval_iter=1,
    start_context="Your starting text", tokenizer=tokenizer
)
```

### 2. Text Generation
```python
# Generate text with temperature and top-k sampling
token_ids = generate(
    model=model,
    idx=text_to_token_ids("Your prompt here", tokenizer),
    max_new_tokens=50,
    context_size=256,
    temperature=1.4,
    top_k=25
)

print(token_ids_to_text(token_ids, tokenizer))
```

### 3. Save and Load Model
```python
# Save model
torch.save({
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
}, "model_checkpoint.pth")

# Load model
checkpoint = torch.load("model_checkpoint.pth")
model.load_state_dict(checkpoint["model_state_dict"])
```

## 📁 File Structure

```
├── LLMScratch_Final.ipynb    # Main implementation notebook
├── the-verdict.txt           # Training dataset (literary text)
├── README.md                 # This file
└── model.pth                 # Saved model weights (after training)
```

## 🔧 Configuration

The model uses a predefined configuration that can be easily modified:

```python
GPT_CONFIG_124M = {
    "vocab_size": 50257,      # Vocabulary size
    "context_length": 256,    # Maximum sequence length
    "emb_dim": 768,           # Embedding dimension
    "n_heads": 12,            # Number of attention heads
    "n_layers": 12,           # Number of transformer layers
    "drop_rate": 0.1,         # Dropout rate
    "qkv_bias": False         # Query-Key-Value bias
}
```

## 📈 Training Visualization

The project includes loss plotting functionality to visualize training progress:

```python
plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)
```

## 🎯 Key Learning Outcomes

This implementation demonstrates:
- Understanding of transformer architecture fundamentals
- Attention mechanism implementation
- Training dynamics and optimization
- Text generation techniques
- Model evaluation and validation

## 🔍 Sample Generated Text

After training, the model can generate coherent text continuations:

**Input**: "Every effort moves you"
**Output**: "Every effort moves you?"

**Input**: "He said we came here"
**Output**: "He said we came here the inevitable on a little..."

## 🤝 Contributing

Feel free to fork this repository and experiment with:
- Different model configurations
- Alternative datasets
- Advanced training techniques
- Model architecture modifications

## 📚 Educational Value

This project serves as an excellent educational resource for understanding:
- How large language models work under the hood
- Transformer architecture implementation details
- Training procedures for neural language models
- Text generation and sampling strategies

## ⚠️ Note

This is an educational implementation designed for learning purposes. For production use cases, consider using established libraries like Hugging Face Transformers or OpenAI's APIs.

## 📄 License

This project is open source and available under the MIT License.
