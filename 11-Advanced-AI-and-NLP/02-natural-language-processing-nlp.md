
 Modern NLP has been completely transformed by large language models. The era of training custom LSTMs for text classification is over. A senior developer now works with the transformer ecosystem: tokenizers, pretrained models, and the Hugging Face library.

#### Detailed Notes (70%)

- **The NLP Pipeline (Modern):**
  1. **Text Acquisition & Cleaning:** HTML stripping, Unicode normalization, handling special characters.
  2. **Tokenization:** Splitting text into tokens. **This is not trivial.** Word-level tokenization fails on OOV words; character-level loses semantic meaning. Modern tokenizers use subword algorithms.
  3. **Embedding:** Converting tokens to dense vectors. Modern approach: use pretrained embeddings from BERT/GPT/etc., which are contextual (the same word has different embeddings based on context).
  4. **Modeling:** Fine-tune a pretrained transformer on downstream task.
  5. **Post-processing & Evaluation:** Decode tokens, compute task-specific metrics.

- **Tokenization: More Complex Than You Think**
  - **Byte-Pair Encoding (BPE):** Iteratively merge the most frequent byte/character pairs. Used by GPT. Splits "running" into "runn" + "ing".
  - **WordPiece:** Like BPE but merges based on likelihood improvement. Used by BERT.
  - **SentencePiece:** Language-agnostic; treats text as raw bytes. Used by T5, Llama.
  - **Critical detail:** The tokenizer must match the pretrained model exactly. Using the wrong tokenizer produces garbage.
  - **Special tokens:** `[CLS]` (classification), `[SEP]` (separation), `[PAD]` (padding), `[MASK]` (masked tokens). Each model has its own conventions.

- **Pretrained Models and Transfer Learning:**
  - **BERT (Bidirectional Encoder):** Pretrained via masked language modeling (predict 15% of masked tokens) + next sentence prediction. Fine-tune by adding a task-specific head. Excels at classification, NER, QA.
  - **GPT (Autoregressive Decoder):** Trained to predict next token. The "few-shot learner"—give it examples in the prompt and it generalizes. Basis of ChatGPT.
  - **T5 (Text-to-Text):** Every NLP task is framed as text input → text output. "Translate English to French: Hello" → "Bonjour". Unifies all tasks under one framework.
  - **Modern LLMs (Llama, Mistral):** Decoder-only architectures, trained on trillions of tokens. The scaling laws show predictable improvement with more compute, data, and parameters.

- **Fine-Tuning Strategies:**
  - **Full Fine-Tuning:** Update all model parameters on downstream data. Best performance but requires storing full model per task.
  - **Parameter-Efficient Fine-Tuning (PEFT):**
    - **LoRA (Low-Rank Adaptation):** Add trainable low-rank matrices to attention weights. Only ~0.1% of parameters updated. Dominant approach in 2024.
    - **Prefix Tuning:** Learn continuous "virtual tokens" prepended to the input.
    - **Adapters:** Small bottleneck layers inserted between transformer blocks.
  - **Instruction Tuning:** Fine-tune on (instruction, response) pairs to align the model with human intent. The technique behind ChatGPT's helpfulness.

#### Code Example: Complete NLP Pipeline with Hugging Face (30%)

```python
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification, 
    AutoModelForTokenClassification, pipeline,
    Trainer, TrainingArguments
)
from datasets import Dataset, DatasetDict
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("MODERN NLP PIPELINE: HUGGING FACE ECOSYSTEM")
print("=" * 70)

# ===========================
# 1. TOKENIZATION DEEP DIVE
# ===========================
print("\n--- Tokenization: The Unsung Hero ---")

# Compare different tokenizers
tokenizer_bert = AutoTokenizer.from_pretrained('bert-base-uncased')
tokenizer_gpt2 = AutoTokenizer.from_pretrained('gpt2')

sample_texts = [
    "The transformer architecture revolutionized NLP.",
    "I love machine learning! 😊",
    "The patient's MRI showed no abnormalities.",
    "Tokenization isn't always straightforward."
]

for text in sample_texts:
    tokens_bert = tokenizer_bert.tokenize(text)
    tokens_gpt2 = tokenizer_gpt2.tokenize(text)
    ids_bert = tokenizer_bert.encode(text, add_special_tokens=False)
    ids_gpt2 = tokenizer_gpt2.encode(text, add_special_tokens=False)
    
    print(f"\nText: '{text}'")
    print(f"  BERT tokens ({len(tokens_bert)}): {tokens_bert}")
    print(f"  GPT-2 tokens ({len(tokens_gpt2)}): {tokens_gpt2}")
    print(f"  BERT IDs: {ids_bert}")
    print(f"  GPT-2 IDs: {ids_gpt2}")

# ===========================
# 2. VISUALIZE EMBEDDINGS
# ===========================
print("\n--- Visualizing BERT's Contextual Embeddings ---")
model_bert = AutoModelForSequenceClassification.from_pretrained(
    'bert-base-uncased', output_hidden_states=True
)

# Get embeddings for ambiguous words
ambiguous_sentences = [
    "I went to the bank to deposit money.",     # bank = financial
    "I sat on the bank of the river to fish.",   # bank = riverside
    "The bat flew out of the cave at dusk.",     # bat = animal
    "He swung the bat and hit a home run.",      # bat = sports equipment
]

embeddings_dict = {}
for sentence in ambiguous_sentences:
    inputs = tokenizer_bert(sentence, return_tensors='pt')
    with torch.no_grad():
        outputs = model_bert(**inputs)
    # Get last hidden state
    last_hidden = outputs.hidden_states[-1][0]
    # Get tokens
    tokens = tokenizer_bert.convert_ids_to_tokens(inputs['input_ids'][0])
    embeddings_dict[sentence] = {'tokens': tokens, 'embeddings': last_hidden}

# Find "bank" and "bat" embeddings
word_pairs = [
    ("bank to deposit", "bank of the river"),  # sentences containing "bank"
    ("bat flew", "bat and hit"),                # sentences containing "bat"
]

# Extract the specific token embeddings
for context1, context2 in word_pairs:
    target_word = context1.split()[0]
    # Find the sentence containing this context
    sent1 = [s for s in ambiguous_sentences if context1 in s][0]
    sent2 = [s for s in ambiguous_sentences if context2 in s][0]
    
    tokens1 = embeddings_dict[sent1]['tokens']
    tokens2 = embeddings_dict[sent2]['tokens']
    
    # Find the index of the target word in each sentence
    idx1 = tokens1.index(target_word) if target_word in tokens1 else None
    idx2 = tokens2.index(target_word) if target_word in tokens2 else None
    
    if idx1 is not None and idx2 is not None:
        emb1 = embeddings_dict[sent1]['embeddings'][idx1].numpy()
        emb2 = embeddings_dict[sent2]['embeddings'][idx2].numpy()
        
        # Cosine similarity
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        print(f"\n'{target_word}' in two contexts:")
        print(f"  Sentence 1: '{sent1}'")
        print(f"  Sentence 2: '{sent2}'")
        print(f"  Cosine similarity of '{target_word}' embeddings: {similarity:.4f}")
        print(f"  → {'Different contexts → different embeddings (contextual!)' if similarity < 0.8 else 'Similar embeddings'}")

# ===========================
# 3. SENTIMENT ANALYSIS PIPELINE
# ===========================
print("\n--- Sentiment Analysis with Pretrained Model ---")

# Sample product reviews
reviews = [
    "This product exceeded all my expectations! Highly recommend.",
    "Complete waste of money. Broke after two days of use.",
    "It's okay. Does the job but nothing special.",
    "Absolutely love it! Best purchase I've made this year.",
    "Terrible customer service. Never buying from here again.",
    "The product works fine, and the delivery was fast.",
    "Not great, not terrible. Just average.",
    "I'm really disappointed with the quality. Very cheap materials.",
]

# Use Hugging Face pipeline (production-ready abstraction)
sentiment_pipeline = pipeline(
    'sentiment-analysis', 
    model='distilbert-base-uncased-finetuned-sst-2-english',
    device=-1  # CPU
)

results = sentiment_pipeline(reviews, truncation=True)

print("\nSentiment Analysis Results:")
for review, result in zip(reviews, results):
    label = 'POSITIVE' if result['label'] == 'POSITIVE' else 'NEGATIVE'
    emoji = '🟢' if label == 'POSITIVE' else '🔴'
    print(f"  {emoji} [{result['score']:.3f}] {review[:70]}...")

# ===========================
# 4. NAMED ENTITY RECOGNITION (NER)
# ===========================
print("\n--- Named Entity Recognition ---")

ner_pipeline = pipeline(
    'ner', 
    model='dbmdz/bert-large-cased-finetuned-conll03-english',
    aggregation_strategy='simple',
    device=-1
)

news_text = """
Apple CEO Tim Cook announced the new iPhone 15 at the company's 
headquarters in Cupertino, California. The device will be available 
in the United States and Europe starting September 22nd.
"""

entities = ner_pipeline(news_text)
print(f"\nText: {news_text.strip()}")
print("\nEntities found:")
for entity in entities:
    print(f"  {entity['entity_group']:15s}: {entity['word']:30s} (Score: {entity['score']:.3f})")

# ===========================
# 5. CUSTOM TEXT CLASSIFICATION TRAINING
# ===========================
print("\n--- Training a Custom Text Classifier ---")

# Create small training dataset
train_texts = [
    "Order arrived quickly and in perfect condition",
    "Love this product, works great", "Amazing quality and fast shipping",
    "Excellent customer service, very helpful", "Best purchase ever, highly recommend",
    "Terrible product, complete garbage", "Waste of money, don't buy",
    "Broke after one use, very disappointed", "Horrible experience, never again",
    "Poor quality, arrived damaged", "Awful customer support, no help",
    "Product is decent, nothing special", "It works okay for the price",
    "Not the best but not the worst", "Average quality, expected more",
    "Fine for what it is, would recommend with reservations"
]
train_labels = [1]*5 + [0]*5 + [1]*2 + [0]*2 + [1]  # 1=positive, 0=negative

# Create test set (separate from training)
test_texts = [
    "Really happy with this purchase", "Do not waste your money on this",
    "Exceeded my expectations", "Would give zero stars if I could"
]
test_labels = [1, 0, 1, 0]

# Prepare datasets
train_dataset = Dataset.from_dict({'text': train_texts, 'label': train_labels})
test_dataset = Dataset.from_dict({'text': test_texts, 'label': test_labels})

# Tokenize
small_model_name = 'distilbert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(small_model_name)

def tokenize_function(examples):
    return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=64)

train_dataset = train_dataset.map(tokenize_function, batched=True)
test_dataset = test_dataset.map(tokenize_function, batched=True)

train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
test_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])

# Initialize model
model = AutoModelForSequenceClassification.from_pretrained(
    small_model_name, num_labels=2
)

# Training arguments
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    warmup_steps=10,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=10,
    evaluation_strategy='epoch',
    save_strategy='epoch',
    load_best_model_at_end=True,
    report_to='none'
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)

# Train
print("Training BERT-based classifier...")
trainer.train()

# Evaluate
predictions = trainer.predict(test_dataset)
preds = np.argmax(predictions.predictions, axis=1)

print("\nTest Set Results:")
for text, true_label, pred_label in zip(test_texts, test_labels, preds):
    correct = '✓' if true_label == pred_label else '✗'
    pred_text = 'POS' if pred_label == 1 else 'NEG'
    true_text = 'POS' if true_label == 1 else 'NEG'
    print(f"  {correct} '{text[:50]}...' → Pred: {pred_text}, True: {true_text}")

print(f"\nClassification Report:")
print(classification_report(test_labels, preds, target_names=['Negative', 'Positive']))

# ===========================
# 6. NLP BEST PRACTICES SUMMARY
# ===========================
print("=" * 70)
print("MODERN NLP BEST PRACTICES")
print("=" * 70)
best_practices = [
    "1. ALWAYS use pretrained models—training from scratch is almost never worth it",
    "2. Match the tokenizer to the model EXACTLY—mismatches produce garbage",
    "3. For classification: start with DistilBERT or BERT-base",
    "4. For generation: use GPT-style models or instruction-tuned models",
    "5. For production: quantize (int8/int4) and optimize with ONNX Runtime or TensorRT",
    "6. LoRA fine-tuning for efficiency—only train 0.1% of parameters",
    "7. Always validate on domain-specific data—benchmark scores ≠ real-world performance",
    "8. Prompt engineering is now a first-class skill—the right prompt can outperform fine-tuning",
    "9. Use RAG (Retrieval-Augmented Generation) for knowledge-intensive tasks",
    "10. Monitor for drift, toxicity, and hallucination in production"
]
for bp in best_practices:
    print(f"  {bp}")
```

**Senior Developer Insight:** The tokenizer comparison reveals how different models tokenize the same text differently—this is why using the correct tokenizer is non-negotiable. The contextual embedding demonstration shows BERT's key innovation: the word "bank" has different embeddings when it means "financial institution" vs. "riverside." This contextual nature is what makes pretrained transformers so powerful. For production NLP, my default stack is: Hugging Face Transformers for model access, ONNX Runtime for serving optimization, and LoRA for efficient fine-tuning on domain-specific data. The gap between a well-prompted GPT-4 and a fine-tuned BERT is shrinking for many tasks—always ask whether prompt engineering + a powerful API is sufficient before investing in custom model training.

---
