from src.data import load_data, build_documents
from src.llm import OllamaLLM
from src.agents.query_agent import QueryAgent
from src.agents.answer_agent import AnswerAgent
from src.agents.reviewer_agent import ReviewerAgent
from src.retrieval import Retriever
from src.pipeline import Pipeline
from src.evaluation import load_ground_truth, evaluate

def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

def single_query(pipeline):
    print_section("SINGLE QUERY: FULL AGENT FLOW")

    query = "Based on 2022–2024 performance, who likely had the better 2025 season: Josh Allen or Patrick Mahomes?"

    print("\n[1] Input Query")
    print(query)

    result = pipeline.run(query)

    print("\n[2] Final Prediction")
    print("Winner:", result["final"].winner)
    print("Confidence:", round(result["final"].confidence, 3))

    print("\n[3] Answer Agent Reasoning")
    print(result["final"].reason)

    print("\n[4] Reviewer Agent Output")
    print("Verdict:", result["review"])
    print("Reason:", result["review_reason"])


def main():
    llm = OllamaLLM()

    # --- agents ---
    query_agent = QueryAgent(llm)
    answer_agent = AnswerAgent(llm)
    reviewer_agent = ReviewerAgent(llm)

    # --- data ---
    train_df, _ = load_data()
    documents = build_documents(train_df)

    # --- retrieval ---
    retriever = Retriever(documents)

    # --- pipeline ---
    print_section("PIPELINE INITIALIZED")
    print("Agents: Query → Retrieval → Answer → Review")
    pipeline = Pipeline(
        query_agent,
        retriever,
        answer_agent,
        reviewer_agent
    )

    # --- single query ---
    single_query(pipeline)

    # --- evaluation ---
    print_section("EVALUATION")
    print("[1] Loading ground truth dataset")
    ground_truth = load_ground_truth()
    print(f"Ground truth samples loaded: {len(ground_truth)}")

    print("[2] Running batched evaluation")
    df, summary = evaluate(
        query_agent,
        retriever,
        answer_agent,
        ground_truth,
        pipeline=pipeline,
        batch_size=10,
        verbose=True
    )

    print("\n=== SUMMARY ===")
    print(summary)

    print("\n=== SAMPLE RESULTS ===")
    print(df[["query", "predicted", "correct", "confidence", "review"]].head())

    print("\n=== REVIEW STATS ===")
    print(df["review"].value_counts())

    print("\n=== REVIEW vs ACCURACY ===")
    print(df.groupby(["review", "accuracy"]).size())

    print("\n=== WRONG PREDICTIONS ===")
    print(df[df["accuracy"] == 0][["query", "predicted", "correct", "confidence", "review"]])

    print("\n=== REVISION RATE ===")
    print(df["revised"].mean())

if __name__ == "__main__":
    main()