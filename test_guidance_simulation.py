#!/usr/bin/env python3
"""
Test guidance-based approach with LLM (simulating ReActAgent behavior)
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from llama_index.llms.openai import OpenAI
from config.settings import settings
from config.prompts import SYSTEM_PROMPT


def test_guidance_with_tool_simulation():
    """Test guidance-based approach with simulated tool usage"""
    print("Testing Guidance-Based Approach with Tool Simulation")
    print("=" * 60)

    try:
        # Initialize LLM with guidance-based system prompt (same as ReActAgent would use)
        llm = OpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=0.1,
            max_tokens=200,  # Same as ReActAgent
            system_prompt=SYSTEM_PROMPT,
        )

        # Test different query types
        test_cases = [
            {
                "type": "GREETING",
                "query": "Hello",
                "expected_length": "brief (10-20 words)",
                "should_use_tools": False,
                "description": "Should be brief and friendly, no tools needed",
            },
            {
                "type": "IDENTITY",
                "query": "Who are you?",
                "expected_length": "brief (20-40 words)",
                "should_use_tools": False,
                "description": "Should introduce Next Level Education briefly",
            },
            {
                "type": "OFF-TOPIC",
                "query": "What's the weather like?",
                "expected_length": "brief (10-20 words)",
                "should_use_tools": False,
                "description": "Should redirect to Next Level Education topics",
            },
            {
                "type": "VAGUE",
                "query": "I need help with something",
                "expected_length": "brief (20-40 words)",
                "should_use_tools": False,
                "description": "Should ask for clarification about Next Level Education",
            },
            {
                "type": "SPECIFIC",
                "query": "Tell me about your SAFE Act courses",
                "expected_length": "detailed (100+ words)",
                "should_use_tools": True,
                "description": "Should provide detailed course information",
            },
            {
                "type": "COMPLEX",
                "query": "What blog posts do you have about mortgage industry trends?",
                "expected_length": "detailed (100+ words)",
                "should_use_tools": True,
                "description": "Should provide detailed blog information",
            },
        ]

        for test_case in test_cases:
            print(f"\n{'='*20} {test_case['type']} QUERY {'='*20}")
            print(f"Query: '{test_case['query']}'")
            print(f"Expected: {test_case['expected_length']}")
            print(f"Should use tools: {test_case['should_use_tools']}")
            print(f"Description: {test_case['description']}")

            try:
                # Get response from LLM (simulating what ReActAgent would do)
                response = llm.complete(test_case["query"])
                response_text = str(response)
                print(f"\nResponse: '{response_text}'")

                # Count words
                word_count = len(response_text.split())
                print(f"Word Count: {word_count}")

                # Analyze response appropriateness
                if test_case["type"] in ["GREETING", "OFF-TOPIC"]:
                    if word_count <= 20:
                        print("SUCCESS: Appropriate length for simple query")
                    else:
                        print("WARNING: Might be too long for simple query")

                elif test_case["type"] in ["IDENTITY", "VAGUE"]:
                    if word_count <= 40:
                        print("SUCCESS: Appropriate length for medium query")
                    else:
                        print("WARNING: Might be too long for medium query")

                elif test_case["type"] in ["SPECIFIC", "COMPLEX"]:
                    if word_count >= 50:
                        print("SUCCESS: Appropriate length for detailed query")
                    else:
                        print("WARNING: Might be too brief for detailed query")

                # Check if response is relevant to Next Level Education
                if (
                    "next level education" in response_text.lower()
                    or "course" in response_text.lower()
                    or "mortgage" in response_text.lower()
                ):
                    print("SUCCESS: Response is relevant to Next Level Education")
                else:
                    print("WARNING: Response might not be relevant")

                # Check for appropriate helpfulness
                if test_case["should_use_tools"]:
                    # For detailed queries, should provide comprehensive information
                    if word_count >= 50 and any(
                        indicator in response_text.lower()
                        for indicator in [
                            "course",
                            "safe act",
                            "nmls",
                            "ce",
                            "training",
                            "blog",
                            "article",
                            "mortgage",
                        ]
                    ):
                        print("SUCCESS: Provides comprehensive information as expected")
                    else:
                        print(
                            "WARNING: Might not be comprehensive enough for detailed query"
                        )
                else:
                    # For simple queries, should be brief and helpful
                    if word_count <= 40:
                        print("SUCCESS: Appropriately brief for simple query")
                    else:
                        print("WARNING: Might be too verbose for simple query")

            except Exception as e:
                print(f"ERROR: {e}")
                import traceback

                traceback.print_exc()

    except Exception as e:
        print(f"ERROR: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    test_guidance_with_tool_simulation()
