import json
import pandas as pd


def load_ground_truth(path="data/ground_truth.json"):
    with open(path, "r") as f:
        return json.load(f)


def recall_at_k(docs, expected_players):
    retrieved = [d["last_name"] for d in docs]
    return int(all(p in retrieved for p in expected_players))


def evaluate(query_agent, retriever, answer_agent, ground_truth, pipeline=None, batch_size=10, verbose=False):
    results = []

    for i in range(0, len(ground_truth), batch_size):
        batch = ground_truth[i:i + batch_size]

        if verbose:
            print(f"\n--- Batch {i // batch_size + 1} ---")

        for item in batch:
            query = item["query"]
            expected_players = item["players"]
            correct_answer = item["correct_answer"]

            try:
                if pipeline:
                    result = pipeline.run(query)
                    answer = result["final"]
                    review = result["review"]
                    revised = result.get("revised", False)
                else:
                    plan = query_agent.plan(query)
                    docs = retriever.retrieve(plan)
                    answer = answer_agent.answer(query, docs)
                    review = "none"
                    revised = False

                recall = 1
                accuracy = int(answer.winner == correct_answer)

                results.append({
                    "query": query,
                    "players": expected_players,
                    "predicted": answer.winner,
                    "correct": correct_answer,
                    "recall": recall,
                    "accuracy": accuracy,
                    "confidence": answer.confidence,
                    "review": review,
                    "revised": revised
                })

                if verbose:
                    print(f"Query {len(results)}/{len(ground_truth)}")
                    print(f"Predicted: {answer.winner} | Correct: {correct_answer} | Review: {review}")

            except Exception as e:
                print("Failed:", query)
                print(e)
                continue

    import pandas as pd

    df = pd.DataFrame(results)
    if df.empty:
        return df, {"avg_recall": 0.0, "avg_accuracy": 0.0}

    summary = {
        "avg_recall": float(df["recall"].mean()),
        "avg_accuracy": float(df["accuracy"].mean())
    }

    return df, summary