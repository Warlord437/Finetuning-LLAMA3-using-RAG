<p align="center">
  <img src="assets/banner.svg" alt="Llama 3 Financial Sentiment" width="100%">
</p>

<p align="center">
  <a href="https://www.kaggle.com/code/jsaha437/fine-tune-llama-3-for-sentiment-analysis-5e8f87"><img alt="Open in Kaggle" src="https://kaggle.com/static/images/open-in-kaggle.svg"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="Transformers" src="https://img.shields.io/badge/transformers-4.40-FFD21E?logo=huggingface&logoColor=black">
  <img alt="PEFT" src="https://img.shields.io/badge/PEFT-QLoRA-8B5CF6">
  <img alt="FAISS" src="https://img.shields.io/badge/FAISS-retrieval-0467DF">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-22C55E"></a>
</p>

<p align="center">
  <b>Fine-tune Llama 3 8B on financial news headlines with 4-bit QLoRA, then add a FAISS retrieval step.</b><br>
  A single, readable notebook you can run end to end on a free Kaggle GPU.
</p>

---

## Why this exists

Financial headlines move markets, and generic chat models are bad at reading them. Out of the box, Llama 3 8B chat labels almost every headline as **neutral**. This notebook shows the full path from that baseline to a fine-tuned sentiment model, using only a free Kaggle GPU and about 5,000 labelled sentences.

## What's inside

| Step | What happens | Where in the notebook |
|---|---|---|
| 1. Data | FinancialPhraseBank `all-data.csv`, split 70/30 per class (stratified, `random_state=42`) | *Preparing the data* |
| 2. Prompts | Each row becomes `Text: '<headline>'\nSentiment: <label>` | `generate_prompt`, `generate_test_prompt` |
| 3. Baseline | Untuned Llama 3 8B chat predicts the label with greedy decoding (`max_new_tokens=5`) | `predict`, `evaluate` |
| 4. Fine-tune | 4-bit NF4 quantization + LoRA adapters, trained with TRL's `SFTTrainer` | *Fine-tuning* |
| 5. Retrieval | Headlines embedded with `all-mpnet-base-v2`, stored in a FAISS `IndexFlatL2` | *Setting up RAG* |
| 6. RAG predict | `facebook/rag-sequence-nq` generates labels with the FAISS index as its retriever | `predict_with_rag` |
| 7. Try your own | Classify any sentence you type | `test_custom_document` |

`evaluate()` prints accuracy (overall and per class), a classification report and a confusion matrix.

## How it works

```mermaid
flowchart LR
    A[FinancialPhraseBank<br/>~5k headlines] --> B[Stratified 70/30 split]
    B --> C[Prompt format<br/>Text + Sentiment]
    C --> D[Llama 3 8B chat<br/>4-bit NF4]
    D --> E[LoRA adapters<br/>r=64, alpha=16]
    E --> F[SFTTrainer<br/>4 epochs]
    F --> G[Fine-tuned weights]
    A --> H[all-mpnet-base-v2<br/>embeddings]
    H --> I[FAISS IndexFlatL2]
    I --> J[RAG sequence model]
    J --> K[evaluate: accuracy,<br/>report, confusion matrix]
```

## Training setup

These values come straight from the notebook.

| Setting | Value |
|---|---|
| Base model | Llama 3 8B chat (`8b-chat-hf` from Kaggle Models) |
| Quantization | 4-bit NF4, bitsandbytes, fp16 compute |
| LoRA | r = 64, alpha = 16, dropout = 0, on `q,k,v,o,gate,up,down` projections |
| Optimizer | `paged_adamw_32bit`, lr 2e-4, cosine schedule, warmup 0.03, max grad norm 0.3 |
| Batch | 1 per device, gradient accumulation 8 |
| Epochs | 4 |
| Max sequence length | 2048 |
| Logging | TensorBoard |
| Hardware | Kaggle P100 GPU |

## Quick start

### Option A: Kaggle (recommended)

1. Open the [Kaggle notebook](https://www.kaggle.com/code/jsaha437/fine-tune-llama-3-for-sentiment-analysis-5e8f87) and click **Copy & Edit**.
2. Add the [Sentiment Analysis for Financial News](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) dataset and the Llama 3 model (`transformers / 8b-chat-hf`) as inputs. Llama 3 needs you to accept Meta's licence on Kaggle first.
3. Turn on a GPU accelerator and run all cells.

### Option B: your own GPU

```bash
git clone https://github.com/Warlord437/Finetuning-LLAMA3-using-RAG.git
cd Finetuning-LLAMA3-using-RAG
pip install -r requirements.txt
jupyter notebook "Llama3 for sentiment Analysis with Finetuning using RAG.ipynb"
```

Then change the two Kaggle paths in the notebook to your local copies:

- the dataset: `/kaggle/input/sentiment-analysis-for-financial-news/all-data.csv`
- the model: `../input/llama-3/transformers/8b-chat-hf/1` (or `meta-llama/Meta-Llama-3-8B-Instruct` from Hugging Face)

You need a CUDA GPU with roughly 16 GB of memory for 4-bit training of the 8B model.

### Classify your own headline

```python
custom_text = "The company's stock price soared after the positive earnings report."
print(test_custom_document(custom_text, model, tokenizer))
```

## Dataset

[FinancialPhraseBank](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) (Malo et al., Aalto University School of Business, 2014): about 5,000 English sentences from financial news, each labelled **positive**, **neutral** or **negative** from an investor's point of view.

## Repository layout

```
.
├── Llama3 for sentiment Analysis with Finetuning using RAG.ipynb   # the full walkthrough
├── fine_tune_llama_3_for_sentiment_analysis_5e8f87.py              # same notebook exported as a script
├── requirements.txt
├── assets/banner.svg
└── LICENSE
```

## Results

The notebook in this repo was saved without cell outputs, so the numbers are not stored here. Run it on Kaggle (Option A) to see the baseline, fine-tuned and RAG scores with their confusion matrices.

## Known issues

- In the data cell, `X_eval["sentiment"] = df["sentiment"]` copies labels by row position from the full dataset, so the evaluation labels do not line up with the evaluation texts. Keep the labels from the split instead (for example, build `X_eval` from a copy that still has its `sentiment` column) before trusting any score.
- The RAG step uses `facebook/rag-sequence-nq` as the generator, not the fine-tuned Llama 3 model. Plugging the fine-tuned Llama into the retrieval loop is listed in the roadmap.
- The evaluation of the fine-tuned model is commented out in the notebook. Uncomment it after training to compare against the baseline.

## Roadmap

- [ ] Fix the evaluation label alignment and publish baseline vs fine-tuned scores
- [ ] Use the fine-tuned Llama 3 as the generator over the FAISS index
- [ ] Push the LoRA adapter to the Hugging Face Hub
- [ ] Add a small Gradio demo for single headlines

## Acknowledgements

Built with [PyTorch](https://pytorch.org/), [Transformers](https://huggingface.co/docs/transformers), [PEFT](https://github.com/huggingface/peft), [TRL](https://github.com/huggingface/trl), [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes), [Sentence Transformers](https://www.sbert.net/) and [FAISS](https://github.com/facebookresearch/faiss).

## License

[MIT](LICENSE). The Llama 3 weights are covered by Meta's own licence, and the dataset by its authors' terms.

---

Maintained by **Tathagata Saha**, independent AI researcher. [Website](https://personal-website-omega-nine-33.vercel.app) · [GitHub](https://github.com/Warlord437)
