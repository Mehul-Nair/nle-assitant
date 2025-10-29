#!/usr/bin/env python3
"""
Rebuild indices with semantic enhancements and test core values retrieval
"""

import asyncio
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), "."))

print("Step 1: Rebuilding indices with semantic enhancements...")
print("=" * 70)

from src.indexing.vector_store import VectorIndexBuilder

# Rebuild indices
builder = VectorIndexBuilder()
index = builder.build_index(fail_if_no_index=False)
print("\nIndices rebuilt successfully!\n")

# Test retrieval
print("Step 2: Testing core values retrieval...")
print("=" * 70)

# Get retriever
retriever = index.as_retriever(similarity_top_k=5)

# Test query
test_query = "core values of nle"
print(f"\nQuery: '{test_query}'\n")

results = retriever.retrieve(test_query)

print("Retrieved documents:")
for i, result in enumerate(results, 1):
    node = result.node
    score = result.score
    doc_type = node.metadata.get("document_type", "N/A")
    title = node.metadata.get("title", "N/A")
    page_name = node.metadata.get("page_name", "N/A")
    semantic_topic = node.metadata.get("semantic_topic", "N/A")

    # Get first 150 chars of text
    text_preview = node.text[:150].replace("\n", " ")

    print(f"\n{i}. Score: {score:.3f}")
    print(f"   Type: {doc_type}")
    print(f"   Title: {title[:50]}")
    if page_name != "N/A":
        print(f"   Page: {page_name}")
    if semantic_topic != "N/A":
        print(f"   Semantic Topic: {semantic_topic}")
    print(f"   Preview: {text_preview}...")

# Check if core_values is in top results
print("\n" + "=" * 70)
core_values_found = any(
    result.node.metadata.get("page_name") == "core_values" for result in results[:3]
)

if core_values_found:
    print("SUCCESS: Core values page found in top 3 results!")
else:
    print("WARNING: Core values page not in top 3 results")
    # Check if it's in top 5
    core_values_in_top_5 = any(
        result.node.metadata.get("page_name") == "core_values" for result in results
    )
    if core_values_in_top_5:
        print("   (Found in top 5 though)")
    else:
        print("   (Not found in top 5 either - may need further tuning)")

print("\n" + "=" * 70)
print("Test completed!")
