#!/usr/bin/env python3
"""AI Agent: Interactive Chat with SGLang

Usage:
    python chat_agent.py --model Qwen/Qwen2.5-7B-Instruct
"""

import argparse
import sys
from openai import OpenAI


def main():
    parser = argparse.ArgumentParser(description="Chat with LLM via SGLang")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--host", default="http://localhost:30000")
    args = parser.parse_args()

    client = OpenAI(base_url=f"{args.host}/v1", api_key="none")
    
    # Build conversation context
    messages = []
    
    print("💬 SGLang Chat Agent")
    print("Type 'quit' to exit, 'clear' to reset conversation\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit"):
                break
            if user_input.lower() == "clear":
                messages = []
                print("Conversation cleared.\n")
                continue
                
            messages.append({"role": "user", "content": user_input})
            
            response = client.chat.completions.create(
                model=args.model,
                messages=messages,
                temperature=0.7,
                stream=True
            )
            
            # Stream response
            print("AI: ", end="", flush=True)
            content = ""
            for chunk in response:
                if chunk.choices[0].delta.content:
                    token = chunk.choices[0].delta.content
                    print(token, end="", flush=True)
                    content += token
            print("\n")
            
            messages.append({"role": "assistant", "content": content})
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    main()
