#!/usr/bin/env python3
"""
Test script to test ReActAgent with curl-like requests
"""
import requests
import json
import time


def test_query(message, session_id="test"):
    """Test a single query and measure response time"""
    url = "http://localhost:8000/chat"
    payload = {"message": message, "session_id": session_id}

    print(f"\n{'='*60}")
    print(f"Testing: '{message}'")
    print(f"{'='*60}")

    start_time = time.time()

    try:
        response = requests.post(url, json=payload, timeout=10)
        end_time = time.time()

        if response.status_code == 200:
            data = response.json()
            response_text = data.get("response", "No response")
            word_count = len(response_text.split())

            print(f"[OK] Status: {response.status_code}")
            print(f"[TIME] Response Time: {end_time - start_time:.2f} seconds")
            print(f"[WORDS] Word Count: {word_count}")
            print(f"[RESPONSE] {response_text}")

            return {
                "success": True,
                "response_time": end_time - start_time,
                "word_count": word_count,
                "response": response_text,
            }
        else:
            print(f"[ERROR] Error: {response.status_code}")
            print(f"Response: {response.text}")
            return {"success": False, "error": response.text}

    except Exception as e:
        end_time = time.time()
        print(f"[ERROR] Exception: {str(e)}")
        return {"success": False, "error": str(e)}


def main():
    """Test different types of queries"""
    print("Testing ReActAgent with Guidance-Based System Prompt")
    print("=" * 60)

    # Test cases
    test_cases = [
        # Greeting queries (should be ~15 words)
        ("hello", "greeting1"),
        ("hi there", "greeting2"),
        ("good morning", "greeting3"),
        # Identity queries (should be ~40-50 words, no tools)
        ("who are you", "identity1"),
        ("what do you do", "identity2"),
        ("tell me about yourself", "identity3"),
        # Off-topic queries (should be brief, no tools)
        ("what's the weather", "offtopic1"),
        ("tell me about sports", "offtopic2"),
        # Vague queries (should ask for clarification, no tools)
        ("I need help", "vague1"),
        ("tell me something", "vague2"),
        # Content queries (should use tools, detailed response)
        ("tell me about mortgage courses", "content1"),
        ("what courses do you offer", "content2"),
        ("pricing for SAFE Act courses", "content3"),
    ]

    results = []

    for message, session_id in test_cases:
        result = test_query(message, session_id)
        results.append({"query": message, "session_id": session_id, **result})

        # Small delay between requests
        time.sleep(1)

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")

    successful_tests = [r for r in results if r.get("success")]

    if successful_tests:
        avg_time = sum(r["response_time"] for r in successful_tests) / len(
            successful_tests
        )
        print(f"[SUCCESS] Successful tests: {len(successful_tests)}/{len(results)}")
        print(f"[TIME] Average response time: {avg_time:.2f} seconds")

        # Analyze by query type
        greeting_tests = [
            r for r in successful_tests if r["session_id"].startswith("greeting")
        ]
        identity_tests = [
            r for r in successful_tests if r["session_id"].startswith("identity")
        ]
        content_tests = [
            r for r in successful_tests if r["session_id"].startswith("content")
        ]

        if greeting_tests:
            avg_greeting_words = sum(r["word_count"] for r in greeting_tests) / len(
                greeting_tests
            )
            print(
                f"[GREETING] Greeting queries avg words: {avg_greeting_words:.1f} (target: ~15)"
            )

        if identity_tests:
            avg_identity_words = sum(r["word_count"] for r in identity_tests) / len(
                identity_tests
            )
            print(
                f"[IDENTITY] Identity queries avg words: {avg_identity_words:.1f} (target: ~40-50)"
            )

        if content_tests:
            avg_content_words = sum(r["word_count"] for r in content_tests) / len(
                content_tests
            )
            print(
                f"[CONTENT] Content queries avg words: {avg_content_words:.1f} (target: ~100-250)"
            )

    else:
        print("[ERROR] No successful tests")


if __name__ == "__main__":
    main()
