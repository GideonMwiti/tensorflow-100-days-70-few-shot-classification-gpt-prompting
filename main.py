import os
import time
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, TFGPT2LMHeadModel

def main():
    print("=" * 60)
    print("Project 70: Few-shot Text Classification with GPT-style Prompting")
    print("=" * 60)
    
    # 1. Load Pretrained Causal LM & Tokenizer
    model_name = "gpt2"
    print(f"Loading tokenizer for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    print(f"Loading TF Causal Language Model (from PyTorch weights)...")
    model = TFGPT2LMHeadModel.from_pretrained(model_name, from_pt=True)
    print("Model loaded successfully.\n")
    
    # 2. Define Few-Shot Prompt Template & Options
    prompt_template = (
        "Classify the text into one of these categories: Sports, Politics, Health, Finance, Environment.\n\n"
        "Text: The stock market surged today following positive earnings reports.\n"
        "Category: Finance\n"
        "---\n"
        "Text: Doctors recommend a new vaccine schedule for toddlers.\n"
        "Category: Health\n"
        "---\n"
        "Text: The local team won the final match after a penalty shootout.\n"
        "Category: Sports\n"
        "---\n"
        "Text: The president signed a new tax reform bill into law today.\n"
        "Category: Politics\n"
        "---\n"
        "Text: {text}\n"
        "Category:"
    )
    
    # 3. Benchmark Dataset of Unseen Texts
    test_cases = [
        {
            "text": "The company reported record quarterly profits and a substantial increase in stock value.",
            "expected": "Finance"
        },
        {
            "text": "The prime minister announced new election dates during the parliamentary press conference.",
            "expected": "Politics"
        },
        {
            "text": "Researchers discovered a new treatment for malaria that shows high efficacy in trials.",
            "expected": "Health"
        },
        {
            "text": "Heavy rainfall led to severe flooding across the region, damaging crops and infrastructure.",
            "expected": "Environment"
        }
    ]
    
    results = []
    
    # 4. Run Few-Shot Prompting Inference
    print("Running few-shot prompted classification...")
    for idx, case in enumerate(test_cases):
        text = case["text"]
        expected = case["expected"]
        
        print(f"\nEvaluating Case {idx + 1}:")
        print(f"  Target Text: \"{text}\"")
        print(f"  Expected Category: {expected}")
        
        start_time = time.time()
        
        # Assemble few-shot prompt
        prompt = prompt_template.format(text=text)
        
        # Tokenize prompt
        inputs = tokenizer(prompt, return_tensors="tf")
        input_ids = inputs["input_ids"]
        
        # Run generation
        # Set max_new_tokens=4, do_sample=False (greedy decoding)
        outputs = model.generate(
            input_ids,
            max_new_tokens=4,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
        
        # Decode only the generated tokens
        completion_ids = outputs[0][input_ids.shape[1]:]
        completion_text = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
        
        # Parse output category (first word, stripped of punctuation)
        try:
            predicted = completion_text.split("\n")[0].split()[0]
            predicted = predicted.strip(".,-!?;: ")
        except Exception:
            predicted = "Unknown"
            
        latency = time.time() - start_time
        status = "MATCH" if predicted.lower() == expected.lower() else "MISMATCH"
        
        results.append({
            "text": text,
            "expected": expected,
            "predicted": predicted,
            "latency": latency,
            "status": status,
            "prompt": prompt
        })
        
        print(f"  Generated Text: \"{completion_text}\"")
        print(f"  Parsed Prediction: {predicted} | Status: {status} | Latency: {latency*1000:.1f}ms")
        
    # 5. Generate Visual Dashboard
    print("\nGenerating Matplotlib Visual Dashboard...")
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle("Few-Shot Text Classification Dashboard (GPT-2 Prompting)", fontsize=22, fontweight='bold', color='#E2E8F0', y=0.96)
    
    # Background color customization
    fig.patch.set_facecolor('#0F172A')
    
    # Subplot 1: Highlighted Prompt Card (Displays the template format)
    ax1 = plt.subplot(2, 2, 1)
    ax1.set_facecolor('#1E293B')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.spines['bottom'].set_visible(False)
    ax1.spines['left'].set_visible(False)
    ax1.get_xaxis().set_visible(False)
    ax1.get_yaxis().set_visible(False)
    
    # Draw dashed border
    rect = plt.Rectangle((0.02, 0.05), 0.96, 0.85, fill=False, edgecolor='#334155', linewidth=1.5, linestyle='--')
    ax1.add_patch(rect)
    
    prompt_sample = (
        "Classify the following text into categories...\n\n"
        "Text: The stock market surged today...\n"
        "Category: Finance\n"
        "---\n"
        "Text: Doctors are recommending a vaccine...\n"
        "Category: Health\n"
        "---\n"
        "Text: {target_text}\n"
        "Category: [GPT-2 Generates Token Completion]"
    )
    
    ax1.text(0.05, 0.85, "FEW-SHOT PROMPT TEMPLATE STRUCTURE", color='#38BDF8', fontsize=12, fontweight='bold')
    ax1.text(0.05, 0.45, prompt_sample, color='#94A3B8', fontsize=11, fontfamily='monospace')
    ax1.set_title("In-Context Learning Prompt Architecture", color='#38BDF8', fontsize=14, pad=12, fontweight='bold')
    
    # Subplot 2: Inference Latency Bar Chart
    ax2 = plt.subplot(2, 2, 2)
    ax2.set_facecolor('#1E293B')
    
    indices = np.arange(len(results))
    latencies_ms = [r["latency"] * 1000 for r in results]
    categories = [r["expected"] for r in results]
    
    bars = ax2.bar(indices, latencies_ms, color='#8B5CF6', edgecolor='#A78BFA', width=0.5)
    ax2.set_xticks(indices)
    ax2.set_xticklabels(categories, color='#E2E8F0', fontsize=10)
    ax2.set_ylabel("Latency (ms)", color='#94A3B8', fontsize=10)
    ax2.tick_params(colors='#94A3B8')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['left'].set_color('#334155')
    ax2.spines['bottom'].set_color('#334155')
    ax2.grid(axis='y', linestyle=':', color='#334155', alpha=0.6)
    
    # Add values on top of bars
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, height + 50, f'{int(height)}ms',
                 va='bottom', ha='center', color='#E2E8F0', fontsize=9, fontweight='bold')
                 
    ax2.set_title("Inference Generation Latency", color='#A78BFA', fontsize=14, pad=12, fontweight='bold')
    
    # Subplot 3: Performance Summary Table
    ax3 = plt.subplot(2, 2, 3)
    ax3.axis('off')
    
    table_data = []
    for idx, r in enumerate(results):
        # Truncate text preview
        trunc_text = r["text"][:38] + "..." if len(r["text"]) > 38 else r["text"]
        table_data.append([
            f"Case {idx + 1}",
            trunc_text,
            r["expected"],
            r["predicted"],
            r["status"],
            f"{r['latency']*1000:.1f}ms"
        ])
        
    column_headers = ["Case ID", "Text Passage Preview", "Expected Class", "GPT-2 Predicted", "Status", "Latency"]
    
    table = ax3.table(
        cellText=table_data,
        colLabels=column_headers,
        cellLoc='center',
        loc='center',
        colColours=['#1E293B'] * len(column_headers)
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 2.0)
    
    for key, cell in table.get_celld().items():
        cell.set_edgecolor('#334155')
        if key[0] == 0:
            cell.get_text().set_color('#38BDF8')
            cell.get_text().set_weight('bold')
        else:
            cell.get_text().set_color('#E2E8F0')
            # Status colors: Green for MATCH, Red for MISMATCH
            if key[1] == 4:
                status_val = table_data[key[0] - 1][4]
                cell.get_text().set_color('#4ADE80' if status_val == "MATCH" else '#F87171')
                cell.get_text().set_weight('bold')
            # Alternating background rows
            if key[0] % 2 == 0:
                cell.set_facecolor('#1E293B')
            else:
                cell.set_facecolor('#0F172A')
                
    ax3.set_title("Prompting Accuracy & Benchmark Summary", color='#38BDF8', fontsize=14, pad=12, fontweight='bold')
    
    # Subplot 4: Few-shot Prompting Process Flowchart
    ax4 = plt.subplot(2, 2, 4)
    ax4.set_facecolor('#1E293B')
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)
    ax4.spines['bottom'].set_visible(False)
    ax4.spines['left'].set_visible(False)
    ax4.get_xaxis().set_visible(False)
    ax4.get_yaxis().set_visible(False)
    
    # Drawing flowchart blocks
    boxes = [
        {"x": 0.05, "y": 0.76, "w": 0.40, "h": 0.16, "text": "Input Text\n\"The company's quarterly...\"", "color": "#1E293B", "edge": "#64748B"},
        {"x": 0.55, "y": 0.76, "w": 0.40, "h": 0.16, "text": "Structured Prompt Format\n[Instructions + 4 Shots + Input]", "color": "#1E293B", "edge": "#64748B"},
        {"x": 0.25, "y": 0.50, "w": 0.50, "h": 0.16, "text": "Causal Language Model\nGPT-2 (TFGPT2LMHeadModel)", "color": "#3B82F6", "edge": "#60A5FA"},
        {"x": 0.05, "y": 0.24, "w": 0.42, "h": 0.16, "text": "Autoregressive Generation\nGreedy Decoding (beams=1)", "color": "#1E293B", "edge": "#F59E0B"},
        {"x": 0.53, "y": 0.24, "w": 0.42, "h": 0.16, "text": "Decoding Completion\nToken IDs -> Raw String", "color": "#1E293B", "edge": "#F59E0B"},
        {"x": 0.25, "y": 0.02, "w": 0.50, "h": 0.16, "text": "Prediction Parser\nExtract first word: \"Finance\"", "color": "#10B981", "edge": "#34D399"}
    ]
    
    for box in boxes:
        rect = plt.Rectangle((box["x"], box["y"]), box["w"], box["h"], facecolor=box["color"], edgecolor=box["edge"], linewidth=1.5)
        ax4.add_patch(rect)
        ax4.text(box["x"] + box["w"]/2.0, box["y"] + box["h"]/2.0, box["text"], color='#E2E8F0', fontsize=9.5, fontweight='bold',
                 ha='center', va='center')
                 
    # Draw arrow connections
    ax4.annotate("", xy=(0.35, 0.67), xytext=(0.25, 0.76), arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.5))
    ax4.annotate("", xy=(0.65, 0.67), xytext=(0.75, 0.76), arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.5))
    ax4.annotate("", xy=(0.26, 0.41), xytext=(0.40, 0.50), arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.5))
    ax4.annotate("", xy=(0.53, 0.32), xytext=(0.47, 0.32), arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.5))
    ax4.annotate("", xy=(0.60, 0.19), xytext=(0.70, 0.24), arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.5))
    ax4.annotate("", xy=(0.45, 0.19), xytext=(0.35, 0.24), arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.5))
    
    ax4.set_title("Generative In-Context Inference Pipeline", color='#10B981', fontsize=14, pad=12, fontweight='bold')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    
    # Save dashboard image locally
    output_image = "fewshot_results.png"
    plt.savefig(output_image, dpi=150, facecolor='#0F172A')
    plt.close()
    
    print(f"\nDashboard saved successfully to '{output_image}'.")
    print("=" * 60)

if __name__ == "__main__":
    main()
