import csv
import os
import time
import requests

QUERIES_FILE = "queries.csv"
RESULTS_FILE = "results.csv"
GATEWAY_URL = "http://localhost:8000/query"
DELAY_SECONDS = 5
MAX_CONSECUTIVE_FAILURES = 5

def calculate_cost(model: str, input_tokens: int, output_tokens: int, thinking_tokens: int) -> float:
    """
    Calculate the cost in USD for a given query response based on token counts and model pricing.

    Pricing used for Gemini 3.1 Flash-Lite (per 1 Million tokens):
    - Input tokens: $0.25 / 1M
    - Output tokens (including thinking tokens, as thinking tokens are billed as output): $1.50 / 1M

    Pricing reference: [Gemini API Pricing: Gemini 4, Flash and 2027 Rates](https://aihub.group/blog/gemini-api-pricing)
    """
    # Gemini 3.1 Flash-Lite rates per 1M tokens
    input_cost_per_million = 0.25
    output_cost_per_million = 1.50

    # Total output tokens billed = standard output tokens + thinking tokens
    total_output_tokens = output_tokens + thinking_tokens

    input_cost = (input_tokens / 1_000_000) * input_cost_per_million
    output_cost = (total_output_tokens / 1_000_000) * output_cost_per_million

    total_cost = input_cost + output_cost
    return round(total_cost, 8)

def load_completed_queries() -> set:
    completed = set()
    if not os.path.exists(RESULTS_FILE):
        return completed

    try:
        with open(RESULTS_FILE, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Consider a query successfully completed if status is success
                if row.get("status") == "success":
                    completed.add(row.get("query", "").strip())
    except Exception as e:
        print(f"Warning: Error reading existing results.csv: {e}")
    return completed

def main():
    if not os.path.exists(QUERIES_FILE):
        print(f"Error: {QUERIES_FILE} does not exist.")
        return

    completed_queries = load_completed_queries()

    # Initialize results.csv with header if it doesn't exist
    file_exists = os.path.exists(RESULTS_FILE)
    results_f = open(RESULTS_FILE, mode="a", newline="", encoding="utf-8")
    writer = csv.writer(results_f)

    if not file_exists:
        writer.writerow([
            "query",
            "labels",
            "answer",
            "model",
            "input_tokens",
            "output_tokens",
            "thinking_tokens",
            "latency_ms",
            "cost_usd",
            "status"
        ])
        results_f.flush()

    consecutive_failures = 0

    try:
        with open(QUERIES_FILE, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                query = row.get("query", "").strip()
                labels = row.get("labels", "").strip()

                if not query:
                    continue

                if query in completed_queries:
                    print(f"Skipping already successful query: {query}")
                    continue

                print(f"Sending query: {query} (labels: {labels})")

                answer = ""
                model = ""
                input_tokens = 0
                output_tokens = 0
                thinking_tokens = 0
                latency_ms = 0.0
                cost_usd = 0.0
                status_str = "failed"

                try:
                    resp = requests.post(GATEWAY_URL, json={"query": query}, timeout=35.0)
                    if resp.status_code == 200:
                        data = resp.json()
                        answer = data.get("answer", "")
                        model = data.get("model", "")
                        input_tokens = data.get("input_tokens", 0)
                        output_tokens = data.get("output_tokens", 0)
                        thinking_tokens = data.get("thinking_tokens", 0)
                        latency_ms = data.get("latency_ms", 0.0)
                        cost_usd = calculate_cost(model, input_tokens, output_tokens, thinking_tokens)
                        status_str = "success"
                        consecutive_failures = 0
                        print(f"Success! Latency: {latency_ms}ms, Tokens in: {input_tokens}, out: {output_tokens}, thinking: {thinking_tokens}, cost: ${cost_usd:.6f}")
                    else:
                        print(f"Gateway returned status {resp.status_code}: {resp.text}")
                        consecutive_failures += 1
                except Exception as e:
                    print(f"Request failed with error: {e}")
                    consecutive_failures += 1

                writer.writerow([
                    query,
                    labels,
                    answer,
                    model,
                    input_tokens,
                    output_tokens,
                    thinking_tokens,
                    latency_ms,
                    cost_usd,
                    status_str
                ])
                results_f.flush()

                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    print(f"Stopping after {MAX_CONSECUTIVE_FAILURES} consecutive failures.")
                    break

                print(f"Waiting {DELAY_SECONDS} seconds before next query...")
                time.sleep(DELAY_SECONDS)

    finally:
        results_f.close()

if __name__ == "__main__":
    main()
