
import argparse
import json
import os
import re
import time

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


CATEGORIES = ["World", "Sports", "Business", "Sci/Tech"]
SEED = 42
BASE_URL = "https://ellm.nrp-nautilus.io/v1"
MODEL_NAME = "gpt-oss"
ARTIFACTS = "artifacts"
PART1_MODEL = os.path.join(ARTIFACTS, "best_model.joblib")


# Instructions given to the LLM
SYSTEM_PROMPT = """You are a news classification agent.
Classify the article into exactly ONE of these categories:

- World: international news, politics, government, conflicts, diplomacy
- Sports: sports events, teams, athletes, competitions
- Business: companies, markets, economy, finance, trade, earnings
- Sci/Tech: science, technology, computing, internet, space, health research

Respond with ONLY a JSON object with these two fields:
{"category": "<category>", "justification": "<short reason>"}

The category must be one of: World, Sports, Business, Sci/Tech.
Keep the justification to one short sentence (25 words or less).
Do not include step-by-step reasoning.
"""

USER_TEMPLATE = "Article: {article}"

RETRY_MESSAGE = (
    "Your last response was invalid: {error}. "
    'Please respond with only a JSON object containing "category" and '
    '"justification". The category must be World, Sports, Business, or Sci/Tech.'
)


def build_agent():
    """Set up the LangChain agent using the NRP LLM service."""
    load_dotenv()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY not found. Check your .env file.")

    llm = ChatOpenAI(
        model=MODEL_NAME,
        base_url=BASE_URL,
        api_key=api_key,
        temperature=0,
        timeout=120,
        max_retries=2,
    )

    # No tools are needed for this classification task.
    return create_agent(model=llm, tools=[], system_prompt=SYSTEM_PROMPT)


def validate_output(text):
    """Check whether the response contains valid JSON and a valid category."""
    if not text or not text.strip():
        return None, "Empty response"

    # Find the JSON object in the response.
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None, "No JSON object found"

    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, "Invalid JSON format"

    if not isinstance(data, dict):
        return None, "Response must be a JSON object"

    if set(data.keys()) != {"category", "justification"}:
        return None, "Missing or extra JSON fields"

    category = str(data["category"]).strip()

    # Match the category without worrying about capitalization.
    category_lookup = {c.lower(): c for c in CATEGORIES}

    if category.lower() not in category_lookup:
        return None, f"Invalid category: {category}"

    justification = str(data["justification"]).strip()

    if not justification:
        return None, "Missing justification"

    return {
        "category": category_lookup[category.lower()],
        "justification": justification
    }, None


def classify(agent, article):
    """Classify one article and retry if the response is invalid."""
    messages = [
        {"role": "user", "content": USER_TEMPLATE.format(article=article)}
    ]

    start = time.time()
    error = None

    for attempt in (1, 2):
        try:
            result = agent.invoke({"messages": messages})
            reply = result["messages"][-1].content

        except Exception as e:
            reply = ""
            error = f"API error: {e}"

        else:
            parsed, error = validate_output(reply)

            if parsed:
                return {
                    **parsed,
                    "valid": True,
                    "attempts": attempt,
                    "latency": time.time() - start,
                    "error": ""
                }

        # Give the agent another chance if its response was invalid.
        messages.extend([
            {"role": "assistant", "content": reply or "(no response)"},
            {
                "role": "user",
                "content": RETRY_MESSAGE.format(error=error)
            }
        ])

    return {
        "category": None,
        "justification": "",
        "valid": False,
        "attempts": 2,
        "latency": time.time() - start,
        "error": f"Validation error: {error}"
    }


def load_test_set():
    """Load the AG News test dataset."""
    try:
        from torchtext.datasets import AG_NEWS

        test = list(AG_NEWS(split="test"))
        texts = [article for _, article in test]
        labels = np.array([label - 1 for label, _ in test])

        return texts, labels

    except Exception:
        from datasets import load_dataset

        test = load_dataset("fancyzhx/ag_news", split="test")

        return list(test["text"]), np.array(test["label"])


def stratified_sample(n):
    """Choose a random sample while keeping the category proportions similar."""
    texts, labels = load_test_set()

    indices = np.arange(len(texts))

    sample_indices, _ = train_test_split(
        indices,
        train_size=n,
        stratify=labels,
        random_state=SEED
    )

    sample_indices = np.sort(sample_indices)

    return (
        sample_indices,
        [texts[i] for i in sample_indices],
        labels[sample_indices]
    )


def evaluate(n):
    os.makedirs(ARTIFACTS, exist_ok=True)

    preds_path = os.path.join(ARTIFACTS, "part2_predictions.csv")

    indices, texts, y_true = stratified_sample(n)

    print(f"Testing with {len(indices)} articles (seed={SEED})")
    print(
        "Category counts:",
        dict(zip(CATEGORIES, np.bincount(y_true, minlength=4)))
    )

    # Load the model created in Part 1.
    bundle = joblib.load(PART1_MODEL)

    start = time.time()

    mlp_pred = bundle["mlp"].predict(
        bundle["vectorizer"].transform(texts)
    )

    mlp_time = time.time() - start
    mlp_acc = accuracy_score(y_true, mlp_pred)

    print(
        f"\nPart 1 model ({bundle['name']}): "
        f"accuracy={mlp_acc:.4f}, time={mlp_time:.3f}s"
    )

    # Run the LLM classifier.
    # Load previous results so we don't repeat completed API calls.
    done = {}

    if os.path.exists(preds_path):
        previous = pd.read_csv(preds_path, keep_default_na=False)

        if len(previous) and set(previous["test_index"]).issubset(set(indices)):
            done = {
                int(row["test_index"]): row
                for row in previous.to_dict("records")
            }

            print(f"Resuming from {len(done)} saved results")

    agent = build_agent()
    rows = []

    for k, (i, article, label) in enumerate(
        zip(indices, texts, y_true), start=1
    ):

        if int(i) in done:
            row = done[int(i)]

        else:
            result = classify(agent, article)

            row = {
                "test_index": int(i),
                "true": CATEGORIES[label],
                "mlp_pred": CATEGORIES[mlp_pred[k - 1]],
                "agent_pred": result["category"] or "INVALID",
                "justification": result["justification"],
                "valid": result["valid"],
                "attempts": result["attempts"],
                "latency_s": round(result["latency"], 3),
                "error": result["error"],
                "text": article
            }

            print(
                f"[{k}/{len(indices)}] "
                f"true={row['true']:<8} "
                f"agent={row['agent_pred']:<8} "
                f"mlp={row['mlp_pred']:<8} "
                f"{row['latency_s']:.2f}s"
            )

        rows.append(row)

        # Save progress after every article.
        pd.DataFrame(rows).to_csv(preds_path, index=False)

    df = pd.DataFrame(rows)

    df["valid"] = (
        df["valid"].astype(str).str.lower() == "true"
    )

    agent_acc = (df["agent_pred"] == df["true"]).mean()

    latencies = df["latency_s"].astype(float)
    total_agent_time = latencies.sum()

    # Compare the two classifiers.
    table = pd.DataFrame([
        {
            "Method": f"MLP ({bundle['name']})",
            "Training data": "120,000 labeled articles",
            "Sample size": len(df),
            "Accuracy": round(mlp_acc, 4),
            "Avg latency / example (s)": round(mlp_time / len(df), 5),
            "Total eval time (s)": round(mlp_time, 3),
            "Cost / resources": "Local CPU; free; one-time training",
            "Limitations": "Requires labeled data; ignores word order; no explanations"
        },
        {
            "Method": f"LangChain agent ({MODEL_NAME}, zero-shot)",
            "Training data": "0 labeled examples",
            "Sample size": len(df),
            "Accuracy": round(agent_acc, 4),
            "Avg latency / example (s)": round(latencies.mean(), 3),
            "Total eval time (s)": round(total_agent_time, 1),
            "Cost / resources": "NRP hosted model; no per-token student charge",
            "Limitations": "Slower; depends on network; may return invalid output"
        }
    ])

    print("\n=== Part 2 Comparison ===")
    print(table.to_string(index=False))

    invalid_count = (~df["valid"]).sum()
    retry_count = (df["attempts"].astype(int) > 1).sum()

    print(
        f"\nInvalid agent responses: {invalid_count}"
        f"\nResponses that needed a retry: {retry_count}"
    )

    print(
        f"Agent latency: mean={latencies.mean():.2f}s, "
        f"median={latencies.median():.2f}s, "
        f"max={latencies.max():.2f}s"
    )

    # Show how often the agent confused one category with another.
    print("\nAgent Confusion Matrix (rows=true, columns=predicted):")

    valid = df[df["valid"]]

    print(
        pd.DataFrame(
            confusion_matrix(
                valid["true"],
                valid["agent_pred"],
                labels=CATEGORIES
            ),
            index=CATEGORIES,
            columns=CATEGORIES
        )
    )

    # Print a few incorrect predictions for the report.
    wrong = df[df["agent_pred"] != df["true"]].head(5)

    if len(wrong):
        print("\nSome incorrect predictions:")

        for _, row in wrong.iterrows():
            print(
                f"\nTrue: {row['true']} | "
                f"Agent: {row['agent_pred']} | "
                f"MLP: {row['mlp_pred']}"
            )

            print(f"Article: {row['text'][:200]}")
            print(
                f"Justification: "
                f"{row['justification'] or row['error']}"
            )

    table.to_csv(
        os.path.join(ARTIFACTS, "part2_comparison.csv"),
        index=False
    )

    print(f"\nSaved results to {ARTIFACTS}/")


def main():
    parser = argparse.ArgumentParser(
        description="AG News classification using an LLM"
    )

    parser.add_argument(
        "--article",
        help="Classify one news article"
    )

    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Compare the LLM with the Part 1 model"
    )

    parser.add_argument(
        "--n",
        type=int,
        default=200,
        help="Number of articles to evaluate (default: 200)"
    )

    args = parser.parse_args()

    print("System prompt:\n" + SYSTEM_PROMPT)
    print("User template:", USER_TEMPLATE, "\n")

    if args.evaluate:
        if args.n < 1:
            parser.error("--n must be at least 1")

        evaluate(args.n)

    else:
        article = args.article or (
            "Wall St. Bears Claw Back Into the Black (Reuters) "
            "Reuters - Short-sellers, Wall Street's dwindling band "
            "of ultra-cynics, are seeing green again."
        )

        agent = build_agent()
        result = classify(agent, article)

        if result["valid"]:
            print(
                json.dumps(
                    {
                        "category": result["category"],
                        "justification": result["justification"]
                    },
                    indent=2
                )
            )
        else:
            print(json.dumps({"error": result["error"]}, indent=2))

        print(
            f"(latency {result['latency']:.2f}s, "
            f"attempts {result['attempts']})"
        )


if __name__ == "__main__":
    main()
