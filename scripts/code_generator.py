#!/usr/bin/env python3
"""AI Code Generator using SGLang - Structured output for code generation

Usage:
    python code_generator.py "Write a function to calculate fibonacci"
"""

import argparse
import json
import re
from openai import OpenAI


def generate_code(prompt, language="python", model="Qwen/Qwen2.5-7B-Instruct",
                  host="http://localhost:30000", temperature=0.2):
    """Generate code with SGLang"""
    client = OpenAI(base_url=f"{host}/v1", api_key="none")
    
    system_prompt = f"""You are an expert {language} programmer. 
Generate clean, well-documented code. 
Return ONLY the code in a markdown code block. No explanations outside the code block."""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        temperature=temperature,
        max_tokens=1024
    )
    
    content = response.choices[0].message.content
    
    # Extract code from markdown
    code_match = re.search(r'```(?:\w+)?\s*\n?(.*?)```', content, re.DOTALL)
    if code_match:
        return code_match.group(1).strip()
    return content


def generate_with_schema(prompt, schema,
                        model="Qwen/Qwen2.5-7B-Instruct",
                         host="http://localhost:30000"):
    """Generate code matching a specific structure"""
    client = OpenAI(base_url=f"{host}/v1", api_key="none")
    
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        extra_body={
            "grammar": json.dumps(schema)
        },
        temperature=0.2,
        max_tokens=1024
    )
    
    return response.choices[0].message.content


def main():
    parser = argparse.ArgumentParser(description="Code generator with SGLang")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--host", default="http://localhost:30000")
    parser.add_argument("--language", default="python")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("prompt", help="Code generation prompt")
    args = parser.parse_args()
    
    code = generate_code(
        args.prompt,
        language=args.language,
        model=args.model,
        host=args.host,
        temperature=args.temperature
    )
    
    print(f"=== Generated {args.language} code ===\n")
    print(code)


if __name__ == "__main__":
    main()
