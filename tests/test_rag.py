from app.config import get_settings
from app.rag import KnowledgeBase, chunk_markdown


def make_kb():
    kb = KnowledgeBase()
    kb.add_markdown(get_settings().knowledge_file.read_text(encoding="utf-8"))
    return kb


def test_chunking_keeps_headings():
    chunks = chunk_markdown("# A\nOne sentence here is long enough. Another sentence is long enough too.\n# B\nBody text for b that is fine.")
    assert [c.title for c in chunks] == ["A", "B"]


def test_vector_db_question_finds_rag_chunks():
    top = make_kb().search("Which vector databases has he used?", k=3)
    assert any("Qdrant" in h.chunk.text for h in top)


def test_agent_question_finds_langgraph():
    top = make_kb().search("Does he know LangGraph and MCP?", k=3)
    assert any("LangGraph" in h.chunk.text for h in top)


def test_education_question():
    top = make_kb().search("What did he study at university?", k=2)
    assert top[0].chunk.title == "Education"


def test_off_topic_scores_low():
    hits = make_kb().search("What is the capital of France and its population?", k=1)
    assert hits[0].score < 0.2


# Retrieval eval: typical recruiter questions -> the right section must be in the top 3.
EVAL = [
    ("Which vector databases does he know?", "Skills: RAG"),
    ("What did he study?", "Education"),
    ("How does he deploy apps?", "Skills: Backend"),
    ("Does he know MCP?", "Project: Multi-Step"),
    ("Has he used Langfuse?", "Skills: Observability"),
    ("How can I contact him?", "Availability"),
    ("What is his experience with LangGraph?", "Project: Multi-Step"),
    ("Give me a 30-second summary of Syed", "Summary"),
    ("Is he open to remote work?", "Availability"),
]


def test_retrieval_eval_recall_at_3():
    kb = make_kb()
    misses = [q for q, want in EVAL if not any(want in h.chunk.title for h in kb.search(q, k=3))]
    assert not misses, f"missed: {misses}"


def test_threshold_separates_on_and_off_topic():
    from app.config import get_settings

    kb, floor = make_kb(), get_settings().min_relevance
    assert all(kb.search(q, 1)[0].score >= floor for q, _ in EVAL)
    assert kb.search("What is the capital of France and its population?", 1)[0].score < floor
