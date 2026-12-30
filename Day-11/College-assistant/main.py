import argparse

from app.rag import (
    answer_question,
    build_vector_store,
    create_chat_model,
    describe_active_provider,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask questions about Sri Vasavi Engineering College."
    )
    parser.add_argument(
        "--question",
        "-q",
        help="Ask one question and exit; omit to start interactive chat.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Recreate the vector index for the current college data.",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "full", "rag"),
        default="auto",
        help="Retrieval mode (default: auto).",
    )
    parser.add_argument(
        "--style",
        choices=("balanced", "concise", "detailed", "structured"),
        default="balanced",
        help="Response style (default: balanced).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of top matching chunks to retrieve (default: 5).",
    )
    args = parser.parse_args()

    provider_info = describe_active_provider()
    vector_store = build_vector_store(force_rebuild=args.rebuild)
    chat_model = create_chat_model()

    if args.question is not None:
        result = answer_question(
            args.question,
            vector_store,
            chat_model,
            k=args.k,
            retrieval_mode=args.mode,
            response_style=args.style,
        )
        print(result.answer)
        if result.sources:
            print(
                f"\nSources: {', '.join(result.sources)} "
                f"(mode={result.mode_used}, model={provider_info['model']})"
            )
        return

    print(
        f"SVEC College Assistant [{provider_info['provider_label']} / {provider_info['model']}]. "
        "Type 'exit' or 'quit' to stop."
    )
    history: list[dict[str, str]] = []
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question.lower() in {"exit", "quit"}:
            return
        if not question:
            continue

        result = answer_question(
            question,
            vector_store,
            chat_model,
            history=history,
            k=args.k,
            retrieval_mode=args.mode,
            response_style=args.style,
        )
        print(f"\nAssistant: {result.answer}")
        if result.sources:
            print(f"Sources: {', '.join(result.sources)} (mode={result.mode_used})")
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": result.answer})


if __name__ == "__main__":
    main()
