"""CLI chat runner for ForgeAI.

Loads any produced agent.json and a document folder, builds a BM25 index
using the agent's retrieval settings, answers questions in a CLI loop via
LLMClient (logging every call to runs/<run-id>/calls.jsonl), and displays the
retrieved chunks used for each answer.
"""
import argparse
import json
import sys
from pathlib import Path

from forgeai.generator import ValidationError, validate_agent
from forgeai.llm import LLMClient, LLMError
from forgeai.retrieval import BM25Index, load_documents

_LOADABLE = {".txt", ".md", ".csv", ".pdf"}


class ChatError(Exception):
    """The agent, document corpus, or chat session could not be initialized."""


def load_agent(agent_path) -> dict:
    """Load and schema-validate an agent.json file."""
    path = Path(agent_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ChatError(f"could not read agent file {path}: {exc}") from exc
    try:
        validate_agent(data)
    except ValidationError as exc:
        raise ChatError(f"invalid agent definition in {path}: {exc}") from exc
    return data


def build_index(docs_dir, chunk_size: int = 800, overlap: int = 100) -> BM25Index:
    """Load supported documents from docs_dir and build a BM25Index."""
    root = Path(docs_dir)
    if not root.is_dir():
        raise ChatError(f"docs directory does not exist: {root}")
    paths = sorted(
        p for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in _LOADABLE
    )
    if not paths:
        raise ChatError(f"no supported documents found in {root}")
    try:
        chunks = load_documents(paths, chunk_size=chunk_size, overlap=overlap)
    except ValueError as exc:
        raise ChatError(f"failed to load documents from {root}: {exc}") from exc
    return BM25Index(chunks)


def answer_question(
    question: str,
    agent: dict,
    index: BM25Index,
    llm=None,
    run_id: str = "chat",
    runs_dir: str = "runs",
) -> dict:
    """Retrieve top-k chunks for question, call LLM, and return answer + chunk provenance."""
    top_k = agent["retrieval"]["top_k"]
    search_result = index.search(question, top_k=top_k)

    retrieved_chunks = [
        {
            "source": hit.source,
            "index": hit.index,
            "score": round(hit.score, 6),
            "text": hit.text,
        }
        for hit in search_result.hits
    ]

    context_blocks = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        src_name = Path(chunk["source"]).name
        context_blocks.append(f"[{i}] ({src_name} #{chunk['index']}, score={chunk['score']})\n{chunk['text']}")
    context_text = "\n\n".join(context_blocks) if context_blocks else "(no matching chunks)"

    system_prompt = agent["system_prompt"]
    contract = agent.get("output_contract", {})
    refusal_phrase = contract.get("refusal_phrase", "")
    grounded_only = contract.get("grounded_only", True)

    system_parts = [system_prompt]
    if grounded_only:
        system_parts.append("Answer using only the provided context chunks.")
    if refusal_phrase:
        system_parts.append(f"If the context does not contain the answer, respond with: {refusal_phrase}")
    full_system = "\n".join(system_parts)

    user_message = f"Context:\n{context_text}\n\nQuestion: {question}"
    messages = [
        {"role": "system", "content": full_system},
        {"role": "user", "content": user_message},
    ]

    client = llm if llm is not None else LLMClient(run_id=run_id, runs_dir=runs_dir)
    answer = client.chat(messages, temperature=0, seed=0)

    return {
        "question": question,
        "answer": answer,
        "retrieved_chunks": retrieved_chunks,
    }


def format_response(result: dict) -> str:
    """Format an answer and its retrieved chunk provenance for CLI display."""
    lines = [
        f"Answer: {result['answer']}",
        "Chunks used:",
    ]
    chunks = result.get("retrieved_chunks", [])
    if not chunks:
        lines.append("  (none)")
    else:
        for chunk in chunks:
            src_name = Path(chunk["source"]).name
            lines.append(f"  - {src_name} [chunk {chunk['index']}] (score: {chunk['score']})")
    return "\n".join(lines)


def run_chat(
    agent_path,
    docs_dir,
    run_id: str = "chat",
    runs_dir: str = "runs",
    llm=None,
    stdin=None,
    stdout=None,
) -> int:
    """Run the interactive CLI chat loop until EOF, empty line, or exit/quit."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout

    agent = load_agent(agent_path)
    retrieval_cfg = agent["retrieval"]
    index = build_index(
        docs_dir,
        chunk_size=retrieval_cfg["chunk_size"],
        overlap=retrieval_cfg["overlap"],
    )

    client = llm if llm is not None else LLMClient(run_id=run_id, runs_dir=runs_dir)

    while True:
        out_stream.write("> ")
        out_stream.flush()
        line = in_stream.readline()
        if not line:
            break
        query = line.strip()
        if not query or query.lower() in ("exit", "quit"):
            break
        result = answer_question(
            query,
            agent,
            index,
            llm=client,
            run_id=run_id,
            runs_dir=runs_dir,
        )
        out_stream.write(format_response(result) + "\n\n")
        out_stream.flush()

    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="CLI chat runner for a ForgeAI agent.json.")
    parser.add_argument("--agent", type=Path, required=True, help="Path to agent.json.")
    parser.add_argument("--docs", type=Path, required=True, help="Document folder.")
    parser.add_argument("--run-id", default="chat", help="Run ID for logging LLM calls.")
    parser.add_argument("--runs-dir", default="runs", help="Base directory for runs.")
    args = parser.parse_args(argv)
    try:
        return run_chat(
            args.agent,
            args.docs,
            run_id=args.run_id,
            runs_dir=args.runs_dir,
        )
    except (ChatError, LLMError) as exc:
        print(f"chat failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
