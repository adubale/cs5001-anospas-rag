class Pipeline:
    def __init__(self, query_agent, retriever, answer_agent, reviewer_agent):
        self.query_agent = query_agent
        self.retriever = retriever
        self.answer_agent = answer_agent
        self.reviewer_agent = reviewer_agent

    def run(self, query):
        revised = False
        # --- plan ---
        plan = self.query_agent.plan(query)

        # --- retrieve ---
        docs = self.retriever.retrieve(plan)

        # --- answer ---
        result = self.answer_agent.answer(query, docs)

        # --- summary (reuse for reviewer)
        summary = self.answer_agent._summarize_players(docs)

        # --- review ---
        review = self.reviewer_agent.review(
            query,
            result,
            result.confidence,
            summary
        )

        # --- revision ---
        if review.verdict == "reject":
            revised = True
            result = self.answer_agent.revise(
                query,
                docs,
                result,
                review.reason
            )

        return {
            "final": result,
            "review": review.verdict,
            "review_reason": review.reason,
            "revised": revised
        }