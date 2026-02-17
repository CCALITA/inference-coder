#!/usr/bin/env python3
"""Batch inference with SGLang - Process multiple prompts efficiently

Usage:
    python batch_infer.py --prompts "Hello" "How are you?" "Tell me a joke"
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI


def call_model(client, model, prompt, temperature=0.7):
    """Single inference call"""
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=256
    )
    return prompt, response.choices[0].message.content


def batch_infer(prompts, model="Qwen/Qwen2.5-7B-Instruct", 
                host="http://localhost:30000", 
                max_workers=10,
                temperature=0.7):
    """Process multiple prompts in parallel"""
    client = OpenAI(base_url=f"{host}/v1", api_key="none")
    
    results = {}
    start = time.time()
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(call_model, client, model, p, temperature): p 
            for p in prompts
        }
        
        for i, future in enumerate(as_completed(futures), 1):
            prompt, response = future.result()
            results[prompt] = response
            print(f"[{i}/{len(prompts)}] Done: {prompt[:50]}...")
    
    elapsed = time.time() - start
    return results, elapsed


def main():
    parser = argparse.ArgumentParser(description="Batch inference with SGLang")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--host", default="http://localhost:30000")
    parser.add_argument("--max-workers", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--input-file", help="File with prompts (one per line)")
    parser.add_argument("prompts", nargs="*", help="Prompts to process")
    args = parser.parse_args()
    
    # Load prompts
    if args.input_file:
        with open(args.input_file) as f:
            prompts = [line.strip() for line in f if line.strip()]
    else:
        prompts = args.prompts
    
    if not prompts:
        print("No prompts provided!")
        return
    
    print(f"Processing {len(prompts)} prompts with {args.max_workers} workers...\n")
    
    results, elapsed = batch_infer(
        prompts, 
        model=args.model,
        host=args.host,
        max_workers=args.max_workers,
        temperature=args.temperature
    )
    
    print(f"\n=== Results ({elapsed:.2f}s) ===\n")
    for prompt, response in results.items():
        print(f"Q: {prompt}")
        print(f"A: {response}")
        print("-" * 40)
    
    # Save to file
    output_file = "batch_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    main()
