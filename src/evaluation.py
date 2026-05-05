import json
import pandas as pd


def load_ground_truth(path="data/ground_truth.json"):
    with open(path, "r") as f:
        return json.load(f)


def recall_at_k(docs, expected_players):
    retrieved = [d["last_name"] for d in docs]
    return int(all(p in retrieved for p in expected_players))


def evaluate(query_agent, retriever, answer_agent, ground_truth, batch_size=10):
    results = []

    for i in range(0, len(ground_truth), batch_size):
        batch = ground_truth[i:i + batch_size]

        print(f"\n=== Running batch {i//batch_size + 1} ===")

        for item in batch:
            query = item["query"]
            expected_players = item["players"]
            correct_answer = item["correct_answer"]

            try:
                plan = query_agent.plan(query)
                docs = retriever.retrieve(plan)
                answer = answer_agent.answer(query, docs)

                recall = int(all(p in [d["last_name"] for d in docs] for p in expected_players))
                accuracy = int(answer.winner == correct_answer)

                results.append({
                    "query": query,
                    "players": expected_players,
                    "predicted": answer.winner,
                    "correct": correct_answer,
                    "recall": recall,
                    "accuracy": accuracy,
                    "confidence": answer.confidence
                })

            except Exception as e:
                print(f"Failed query: {query}")
                print(e)
                continue

    import pandas as pd
    df = pd.DataFrame(results)

    summary = {
        "avg_recall": float(df["recall"].mean()),
        "avg_accuracy": float(df["accuracy"].mean())
    }

    return df, summary