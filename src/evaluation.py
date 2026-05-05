import json
import pandas as pd


def load_ground_truth(path="data/ground_truth.json"):
    with open(path, "r") as f:
        return json.load(f)


def recall_at_k(docs, expected_players):
    retrieved = [d["last_name"] for d in docs]
    return int(all(p in retrieved for p in expected_players))


def evaluate(query_agent, retriever, answer_agent, ground_truth):
    results = []

    for item in ground_truth:
        query = item["query"]
        expected_players = item["players"]
        correct_answer = item["correct_answer"]

        # --- run system ---
        plan = query_agent.plan(query)
        docs = retriever.retrieve(plan)
        answer = answer_agent.answer(query, docs)

        # --- metrics ---
        recall = recall_at_k(docs, expected_players)
        accuracy = int(answer.winner == correct_answer)

        results.append({
            "query": query,
            "players": expected_players,
            "predicted": answer.winner,
            "correct": correct_answer,
            "recall": recall,
            "accuracy": accuracy,
            "k": plan.k
        })

    df = pd.DataFrame(results)

    # --- summary ---
    summary = {
        "avg_recall": df["recall"].mean(),
        "avg_accuracy": df["accuracy"].mean()
    }

    return df, summary