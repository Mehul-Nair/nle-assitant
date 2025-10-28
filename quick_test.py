#!/usr/bin/env python3
"""
Quick summary of test results
"""
import requests
import json
import time


def test_query(message, session_id="test"):
    url = "http://localhost:8000/chat"
    payload = {"message": message, "session_id": session_id}

    start_time = time.time()
    try:
        response = requests.post(url, json=payload, timeout=10)
        end_time = time.time()

        if response.status_code == 200:
            data = response.json()
            response_text = data.get("response", "No response")
            word_count = len(response_text.split())
            return {
                "success": True,
                "response_time": end_time - start_time,
                "word_count": word_count,
                "response": response_text,
            }
        else:
            return {"success": False, "error": response.text}
    except Exception as e:
        return {"success": False, "error": str(e)}


def main():
    print("QUICK TEST SUMMARY")
    print("=" * 50)

    # Test greeting
    result = test_query("hello", "greeting_test")
    if result["success"]:
        print(f"Greeting: {result['word_count']} words, {result['response_time']:.2f}s")
        print(f"Response: {result['response'][:80]}...")
    else:
        print(f"Greeting Error: {result['error']}")

    print()

    # Test identity
    result = test_query("who are you", "identity_test")
    if result["success"]:
        print(f"Identity: {result['word_count']} words, {result['response_time']:.2f}s")
        print(f"Response: {result['response'][:80]}...")
    else:
        print(f"Identity Error: {result['error']}")

    print()

    # Test content
    result = test_query("tell me about mortgage courses", "content_test")
    if result["success"]:
        print(f"Content: {result['word_count']} words, {result['response_time']:.2f}s")
        print(f"Response: {result['response'][:80]}...")
    else:
        print(f"Content Error: {result['error']}")


if __name__ == "__main__":
    main()
