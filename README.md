# Project 70: Few-Shot Text Classification with GPT-Style Prompting

This repository implements a **Few-Shot Text Classification** pipeline using a pre-trained **GPT-2 Causal Language Model** (`gpt2`) running on a **TensorFlow** backend with the Hugging Face Transformers library (`TFGPT2LMHeadModel`).

In-context learning allows us to perform classification by demonstrating correct behavior directly within the input prompt. By formatting examples (shots) of inputs and expected labels, a causal language model can predict the correct category for an unseen input text without any backpropagation or updates to its parameters.

---

## How It Works

Causal language models are trained to predict the next token given a context sequence. We construct a structured prompt that outlines:
1. **Instruction**: A direct instruction defining the classification task and acceptable labels.
2. **Examples (Shots)**: Concrete examples mapping text to label classes, separated by standard delimiters (`---`).
3. **Target Context**: The target text to classify, followed by the keyword `"Category:"` to trigger generation of the class label.

### Prompt Template

```text
Classify the following text into one of these categories: [Sports, Politics, Health, Finance, Environment].

Text: The stock market surged today following positive earnings reports from tech companies.
Category: Finance
---
Text: Doctors are recommending a new vaccine schedule for toddlers to prevent measles.
Category: Health
---
Text: The local team won the final match after a dramatic penalty shootout.
Category: Sports
---
Text: The mayor announced plans to build three new public parks in the city center.
Category: Politics
---
Text: {target_text}
Category:
```

At inference, the model reads this prompt and generates completion tokens (greedy decoding) representing the correct category label.

---

## Project Structure

- `main.py`: Zero-shot pipeline, batch processing of premises and hypotheses, inference metrics tracker, and visual dashboard plotting.
- `.gitignore`: Excludes caches and local saved weights.
- `README.md`: Project documentation and details.

---

## Getting Started

### Prerequisites

Ensure you have the following packages installed:
```bash
pip install tensorflow transformers matplotlib numpy
```

### Running the Project

Run the main script to classify four unseen target passages (spanning Finance, Politics, Health, and Environment) and save the dashboard visual:
```bash
python main.py
```

---

## Results & Dashboard Visualization

Upon execution, the script generates a performance dashboard saved as `fewshot_results.png`.

![Few-Shot Results Dashboard](fewshot_results.png)

The dashboard displays:
1. **In-Context Learning Prompt Architecture**: Shows a card visualizing the template context and examples loaded into the model's text prompt.
2. **Inference Generation Latency**: A bar chart comparing decoding times across target categories.
3. **Prompting Accuracy & Benchmark Summary**: A performance table displaying expected labels, parsed model predictions, latencies, and match statuses.
4. **Generative In-Context Inference Pipeline**: Flowchart outlining the text-to-token processing pipeline.
