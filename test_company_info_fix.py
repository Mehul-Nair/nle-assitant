#!/usr/bin/env python3

import asyncio
import json
import logging
from src.agents.smart_rag_agent import SmartRAGAgent

# Disable verbose logging
logging.getLogger().setLevel(logging.WARNING)


async def test_company_info():
    """Test company info queries return short factual responses"""

    agent = SmartRAGAgent()

    test_queries = [
        "what is your website link?",
        "what is your email?",
        "what is your phone number?",
        "what is your address?",
    ]

    print("Testing company info queries...")
    print("=" * 50)

    for query in test_queries:
        print(f"\nQuery: {query}")
        print("-" * 30)

        try:
            response = await agent.chat(query)

            print(f"Raw response: {response}")
            print(f"Response type: {type(response)}")

            # Try to parse JSON response
            try:
                response_data = json.loads(response)
                text = response_data.get("text", "")
            except:
                # If not valid JSON, treat as text
                text = response

            print(f"Response: {text}")
            print(f"Length: {len(text.split())} words")

            # Check if response is short and factual
            if len(text.split()) <= 15 and (
                "nextleveled.com" in text
                or "support@" in text
                or "615-" in text
                or "Franklin" in text
            ):
                print("GOOD: Short factual response")
            else:
                print("ISSUE: Response too long or not factual")

        except Exception as e:
            print(f"Error: {e}")

    print("\n" + "=" * 50)
    print("Test completed!")


if __name__ == "__main__":
    asyncio.run(test_company_info())
