"""Verify the Azure OpenAI embedding deployment before anything depends on it.

    python check_embeddings.py

Embeddings are the single point every later phase rests on. With no working
deployment nothing is indexed; with nothing indexed, retrieval returns nothing,
and the tutor, flashcards and quizzes all correctly report "not enough
evidence". The symptom appears four phases away from the cause, which is why
this check exists separately from the pipeline.

The most common failure is a `NotFoundError`, and it almost never means the
resource is missing. It means the **deployment name** is wrong: Azure wants the
name you chose when you deployed the model, not the model id. Those are often
different, and the error does not say so.

Deliberately separate from the indexing pipeline, the same way check_azure.py
is: this answers "do my keys work" before any of it is wired in.
"""

from __future__ import annotations

import sys

GREEN, YELLOW, RED, DIM, BOLD, RESET = (
    "\033[32m",
    "\033[33m",
    "\033[31m",
    "\033[2m",
    "\033[1m",
    "\033[0m",
)


def colour(text: str, code: str) -> str:
    return f"{code}{text}{RESET}"


def load_settings() -> tuple[str, str, str, str, int] | None:
    """Read the embedding configuration, explaining precisely what is missing."""
    import os

    from dotenv import load_dotenv

    load_dotenv()
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
    key = os.getenv("AZURE_OPENAI_KEY", "").strip()
    deployment = os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "").strip()
    version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21").strip()
    dimensions = int(os.getenv("EMBEDDING_DIMENSIONS", "1536"))

    missing = [
        name
        for name, value in [
            ("AZURE_OPENAI_ENDPOINT", endpoint),
            ("AZURE_OPENAI_KEY", key),
            ("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", deployment),
        ]
        if not value
    ]
    if missing:
        print(colour(f"Missing in .env: {', '.join(missing)}", RED))
        print()
        print("Add to ai-service/.env, from Keys and Endpoint in the Azure portal:")
        print("  AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com/")
        print("  AZURE_OPENAI_KEY=<your key>")
        print("  AZURE_OPENAI_EMBEDDING_DEPLOYMENT=<your deployment name>")
        print()
        print(
            f"{DIM}The deployment name is in Azure AI Foundry > Deployments. "
            f"It is what you\ntyped when creating the deployment, not the "
            f"model id.{RESET}"
        )
        return None

    if not endpoint.startswith("https://"):
        print(colour(f"Endpoint looks wrong: {endpoint}", RED))
        print("It should start with https:// and end with .azure.com/")
        return None

    print(f"endpoint  : {DIM}{endpoint}{RESET}")
    print(f"key       : {DIM}{key[:6]}...{key[-4:]} ({len(key)} chars){RESET}")
    print(f"deployment: {DIM}{deployment}{RESET}")
    print(f"api version: {DIM}{version}{RESET}")
    print(f"dimensions: {DIM}{dimensions}{RESET}")
    return endpoint, key, deployment, version, dimensions


def embed(
    endpoint: str, key: str, deployment: str, version: str, expected_dimensions: int
) -> int:
    """Embed two short strings and check the result is usable."""
    from openai import (
        APIConnectionError,
        AuthenticationError,
        AzureOpenAI,
        NotFoundError,
    )

    client = AzureOpenAI(
        azure_endpoint=endpoint, api_key=key, api_version=version
    )

    samples = [
        "INNER JOIN returns rows where the join condition matches in both tables.",
        "A linked list stores each element in a node holding a pointer to the next.",
    ]

    print(f"\nembedding {BOLD}{len(samples)} sample strings{RESET} ...")
    try:
        response = client.embeddings.create(model=deployment, input=samples)
    except AuthenticationError:
        print(colour("  Authentication failed: the key is wrong for this "
                     "endpoint.", RED))
        print("  Check that the key and the endpoint belong to the SAME "
              "Azure resource.")
        return 1
    except NotFoundError as exc:
        print(colour("  Not found - this is almost always the deployment "
                     "name.", RED))
        print()
        print(f"  Azure has no deployment called {BOLD}{deployment}{RESET} on "
              f"this resource.")
        print("  Go to Azure AI Foundry > Deployments and copy the NAME column")
        print("  exactly. It is often not the same as the model id: a")
        print("  deployment of text-embedding-3-small might be named")
        print(f"  {DIM}'embeddings-prod' or 'my-embedding'{RESET}.")
        print()
        print(f"  {DIM}{str(exc).splitlines()[0][:160]}{RESET}")
        return 1
    except APIConnectionError:
        print(colour("  Could not reach the endpoint at all.", RED))
        print("  Check the endpoint URL and that the network allows outbound "
              "HTTPS.")
        return 1

    vectors = [item.embedding for item in response.data]
    if len(vectors) != len(samples):
        print(colour(f"  Expected {len(samples)} vectors, got "
                     f"{len(vectors)}", RED))
        return 1

    width = len(vectors[0])
    print(colour(f"  OK - {len(vectors)} vectors returned, {width} "
                 f"dimensions each", GREEN))

    if width != expected_dimensions:
        print()
        print(colour(f"  MISMATCH: EMBEDDING_DIMENSIONS is "
                     f"{expected_dimensions}, this model returns {width}.", RED))
        print("  The pgvector column is built at this width, so they must")
        print("  agree. Either deploy a model of the right size or set")
        print(f"  EMBEDDING_DIMENSIONS={width} and re-embed everything.")
        return 1

    # A model returning constant or near-constant vectors would index cleanly
    # and rank meaninglessly, which is far harder to notice later.
    dot = sum(a * b for a, b in zip(vectors[0], vectors[1], strict=True))
    left = sum(a * a for a in vectors[0]) ** 0.5
    right = sum(b * b for b in vectors[1]) ** 0.5
    similarity = dot / (left * right) if left and right else 0.0

    print(f"\n  similarity between two unrelated sentences: "
          f"{colour(f'{similarity:.3f}', GREEN if similarity < 0.9 else RED)}")
    if similarity >= 0.9:
        print(colour("  Suspiciously high - unrelated text should not be this "
                     "close.", RED))
        print("  Check the deployment is really an embedding model.")
        return 1

    print()
    print(colour("Embeddings are working. Indexing and retrieval can run.",
                 GREEN))
    return 0


def main() -> int:
    settings = load_settings()
    if settings is None:
        return 1
    return embed(*settings)


if __name__ == "__main__":
    sys.exit(main())
