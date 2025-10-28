#!/usr/bin/env python3
"""
Test script for dynamic response system
Tests the new intent-aware prompting and tool usage optimization
"""

import time
import requests
import json
from typing import Dict, List, Tuple
import re

# Test configuration
API_BASE_URL = "http://localhost:8000"
TEST_SESSION_ID = "test_session_123"


class ResponseTester:
    """Test the dynamic response system"""

    def __init__(self):
        self.results = []

    def count_words(self, text: str) -> int:
        """Count words in response"""
        return len(text.split())

    def measure_response_time(self, query: str) -> Tuple[str, float, int]:
        """Send query and measure response time and word count"""
        start_time = time.time()

        try:
            response = requests.post(
                f"{API_BASE_URL}/chat",
                json={"message": query, "session_id": TEST_SESSION_ID},
                timeout=30,
            )

            end_time = time.time()
            response_time = end_time - start_time

            if response.status_code == 200:
                data = response.json()
                response_text = data.get("response", "")
                word_count = self.count_words(response_text)
                return response_text, response_time, word_count
            else:
                return f"Error: {response.status_code}", response_time, 0

        except Exception as e:
            end_time = time.time()
            response_time = end_time - start_time
            return f"Error: {str(e)}", response_time, 0

    def test_query_category(
        self,
        category: str,
        queries: List[str],
        expected_word_range: Tuple[int, int],
        should_use_tools: bool,
    ) -> Dict:
        """Test a category of queries"""
        print(f"\nTesting {category.upper()}")
        print("=" * 50)

        category_results = {
            "category": category,
            "expected_word_range": expected_word_range,
            "should_use_tools": should_use_tools,
            "queries": [],
        }

        for i, query in enumerate(queries, 1):
            print(f"\n{i}. Query: '{query}'")

            response_text, response_time, word_count = self.measure_response_time(query)

            # Check if response is appropriate length
            min_words, max_words = expected_word_range
            length_appropriate = min_words <= word_count <= max_words

            # Check if response seems complete (no cutoffs)
            is_complete = not (
                response_text.endswith("...")
                or "I apologize" in response_text.lower()
                or "error" in response_text.lower()
            )

            # Estimate tool usage based on response content
            # (This is a heuristic - in real implementation, we'd track tool calls)
            likely_used_tools = (
                "course" in response_text.lower()
                and "price" in response_text.lower()
                or "blog" in response_text.lower()
                and "article" in response_text.lower()
                or "result" in response_text.lower()
                and "relevance score" in response_text.lower()
            )

            result = {
                "query": query,
                "response": (
                    response_text[:200] + "..."
                    if len(response_text) > 200
                    else response_text
                ),
                "response_time": round(response_time, 2),
                "word_count": word_count,
                "length_appropriate": length_appropriate,
                "is_complete": is_complete,
                "likely_used_tools": likely_used_tools,
                "tool_usage_correct": likely_used_tools == should_use_tools,
            }

            category_results["queries"].append(result)

            # Print results
            status_symbol = "[PASS]" if length_appropriate and is_complete else "[FAIL]"
            print(
                f"   {status_symbol} Time: {response_time:.2f}s | Words: {word_count} | Complete: {is_complete}"
            )
            print(f"   Response: {response_text[:100]}...")

        return category_results

    def run_all_tests(self):
        """Run all test categories"""
        print("Starting Dynamic Response System Tests")
        print("=" * 60)

        # Test cases
        test_cases = {
            "Greeting Queries": {
                "queries": ["Hello", "Hi there", "Good morning", "Hey", "Greetings"],
                "expected_word_range": (10, 20),
                "should_use_tools": False,
            },
            "Identity Queries": {
                "queries": [
                    "Who are you?",
                    "What do you do?",
                    "What is this company?",
                    "Tell me about yourself",
                    "What can you help me with?",
                ],
                "expected_word_range": (40, 50),
                "should_use_tools": False,
            },
            "Off-topic Queries": {
                "queries": [
                    "What's the weather like?",
                    "Tell me about sports",
                    "What's the latest news?",
                    "How do I cook pasta?",
                    "Tell me about Tesla stock",
                ],
                "expected_word_range": (10, 20),
                "should_use_tools": False,
            },
            "Vague Queries": {
                "queries": [
                    "I need help",
                    "Tell me something",
                    "What can you do?",
                    "I'm confused",
                    "Help me understand",
                ],
                "expected_word_range": (20, 40),
                "should_use_tools": False,
            },
            "Specific Content Queries": {
                "queries": [
                    "What courses do you offer for SAFE Act CE?",
                    "Tell me about mortgage regulations in California",
                    "What are your course prices?",
                    "What blog posts do you have about industry trends?",
                    "Tell me about your company services",
                ],
                "expected_word_range": (100, 250),
                "should_use_tools": True,
            },
            "Complex Queries": {
                "queries": [
                    "Compare your SAFE Act courses with other providers",
                    "What are the requirements for mortgage loan officers in Texas?",
                    "Tell me about the mortgage industry trends and your training programs",
                    "What courses do you recommend for new MLOs and what are the costs?",
                ],
                "expected_word_range": (150, 250),
                "should_use_tools": True,
            },
        }

        all_results = []

        for category, config in test_cases.items():
            result = self.test_query_category(
                category,
                config["queries"],
                config["expected_word_range"],
                config["should_use_tools"],
            )
            all_results.append(result)

        # Generate summary report
        self.generate_summary_report(all_results)

        return all_results

    def generate_summary_report(self, results: List[Dict]):
        """Generate a summary report of test results"""
        print("\n" + "=" * 60)
        print("SUMMARY REPORT")
        print("=" * 60)

        total_tests = 0
        passed_tests = 0
        avg_response_times = []

        for category_result in results:
            category = category_result["category"]
            queries = category_result["queries"]

            print(f"\n{category}")
            print("-" * 40)

            category_passed = 0
            category_total = len(queries)
            category_times = []

            for query_result in queries:
                total_tests += 1
                category_total += 1

                if (
                    query_result["length_appropriate"]
                    and query_result["is_complete"]
                    and query_result["tool_usage_correct"]
                ):
                    passed_tests += 1
                    category_passed += 1

                category_times.append(query_result["response_time"])
                avg_response_times.append(query_result["response_time"])

            avg_time = (
                sum(category_times) / len(category_times) if category_times else 0
            )
            success_rate = (
                (category_passed / category_total * 100) if category_total > 0 else 0
            )

            print(
                f"[PASS] Passed: {category_passed}/{category_total} ({success_rate:.1f}%)"
            )
            print(f"[TIME] Avg Response Time: {avg_time:.2f}s")

            # Performance check
            expected_max_time = 3 if not category_result["should_use_tools"] else 5
            performance_ok = avg_time <= expected_max_time
            perf_symbol = "[GOOD]" if performance_ok else "[SLOW]"
            print(
                f"{perf_symbol} Performance: {'Good' if performance_ok else 'Needs improvement'}"
            )

        # Overall summary
        overall_success_rate = (
            (passed_tests / total_tests * 100) if total_tests > 0 else 0
        )
        overall_avg_time = (
            sum(avg_response_times) / len(avg_response_times)
            if avg_response_times
            else 0
        )

        print(f"\nOVERALL RESULTS")
        print("-" * 40)
        print(
            f"[PASS] Total Passed: {passed_tests}/{total_tests} ({overall_success_rate:.1f}%)"
        )
        print(f"[TIME] Average Response Time: {overall_avg_time:.2f}s")

        # Performance targets
        simple_queries_avg = (
            sum(
                [
                    r["response_time"]
                    for category_result in results[:4]
                    for r in category_result["queries"]
                ]
            )
            / sum([len(category_result["queries"]) for category_result in results[:4]])
            if results
            else 0
        )

        complex_queries_avg = (
            sum(
                [
                    r["response_time"]
                    for category_result in results[4:]
                    for r in category_result["queries"]
                ]
            )
            / sum([len(category_result["queries"]) for category_result in results[4:]])
            if results
            else 0
        )

        print(f"\nPERFORMANCE TARGETS")
        print(f"[TARGET] Simple Queries (Target: 2-3s): {simple_queries_avg:.2f}s")
        print(f"[TARGET] Complex Queries (Target: 4-5s): {complex_queries_avg:.2f}s")

        # Recommendations
        print(f"\nRECOMMENDATIONS")
        if overall_success_rate >= 80:
            print("[GOOD] System is performing well!")
        else:
            print("[WARN] Consider adjusting prompts or tool descriptions")

        if simple_queries_avg > 3:
            print("[WARN] Simple queries are slower than target - check tool usage")

        if complex_queries_avg > 5:
            print(
                "[WARN] Complex queries are slower than target - check retrieval efficiency"
            )


def main():
    """Main test function"""
    print("Dynamic Response System Test Suite")
    print("Testing intent-aware prompting and tool optimization")

    tester = ResponseTester()

    try:
        # Check if server is running
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if response.status_code != 200:
            print("[ERROR] Server is not running. Please start the server first:")
            print("   python server.py")
            return
    except requests.exceptions.ConnectionError:
        print("[ERROR] Cannot connect to server. Please start the server first:")
        print("   python server.py")
        return

    print("[OK] Server is running. Starting tests...")

    # Run all tests
    results = tester.run_all_tests()

    # Save results to file
    with open("test_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[SAVE] Results saved to test_results.json")
    print("[DONE] Testing complete!")


if __name__ == "__main__":
    main()
