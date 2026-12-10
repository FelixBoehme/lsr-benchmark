#!/usr/bin/env python3
import gzip
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import click
import numpy as np
import yaml
from tirex_tracker import ExportFormat, register_metadata, tracking

import lsr_benchmark
from lsr_benchmark.click import retrieve_command
from lsr_benchmark.irds import embeddings as load_embeddings

RESOURCE_KEYS = (
    ("cpu", "energy used system"),
    ("gpu", "energy used system"),
    ("ram", "energy used system"),
    ("runtime", "wallclock"),
)


def write_joint_metadata(metadata: list[dict], tag: str, out_path: Path) -> None:
    if not metadata:
        return

    combined_metadata = {
        "actor": metadata[0]["actor"],
        "data": metadata[0]["data"],
        "resources": {resource: {} for resource, _ in RESOURCE_KEYS},
        "tag": tag,
    }

    for resource, key in RESOURCE_KEYS:
        total = 0.0
        unit = None
        all_null = True

        for item in metadata:
            value, current_unit = str(item["resources"][resource][key]).split(maxsplit=1)
            if unit is None:
                unit = current_unit
            elif current_unit != unit:
                raise ValueError(f"Mismatching units for resources.{resource}.{key}: {unit!r} and {current_unit!r}.")

            if value != "null":
                total += float(value)
                all_null = False

        combined_value = "null" if all_null else f"{total:g}"
        combined_metadata["resources"][resource][key] = f"{combined_value} {unit}"

    with out_path.open("w") as f:
        yaml.safe_dump(combined_metadata, f, sort_keys=False)


def write_embedding_metadata(run_paths: list[Path], target_dir: Path) -> None:
    target_dir.mkdir()
    next_index = {"doc": 0, "query": 0}
    for run_path in run_paths:
        if (run_path / ".embedding").is_dir():
            for path in sorted((run_path / ".embedding").iterdir(), key=lambda p: (len(p.name), p.name)):
                meta_type = "doc" if path.name.endswith("doc-ir-metadata.yml") else "query"
                shutil.copy(path, target_dir / f"d{next_index[meta_type]}-{meta_type}-ir-metadata.yml")
                next_index[meta_type] += 1


def load_run(run_path: Path) -> dict[str, list[str]]:
    run: dict[str, list[str]] = {}
    with gzip.open(run_path, "rt") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 3:
                continue
            query_id, doc_id = parts[0], parts[2]
            run.setdefault(query_id, []).append(doc_id)
    return run


def determine_dimension(*embedding_collections) -> int:
    dimension = 0
    for embeddings in embedding_collections:
        for _, tokens, _ in embeddings:
            if len(tokens):
                dimension = max(dimension, max(int(token) for token in tokens) + 1)
    return dimension


def build_doc_matrix(
    doc_embeddings,
    dimension: int,
    normalize: bool,
) -> tuple[dict[str, int], np.ndarray]:
    doc_id_to_idx: dict[str, int] = {}
    matrix = np.zeros((len(doc_embeddings), dimension), dtype=np.float32)

    for row, (doc_id, tokens, values) in enumerate(doc_embeddings):
        doc_id_to_idx[doc_id] = row
        if len(tokens):
            vals = np.asarray(values, dtype=np.float32)
            if normalize:
                norm = np.linalg.norm(vals)
                if norm > 0:
                    vals = vals / norm
            matrix[row, np.asarray(tokens, dtype=np.int64)] = vals

    return doc_id_to_idx, matrix


def build_query_vectors(
    query_embeddings,
    dimension: int,
    normalize: bool,
) -> dict[str, np.ndarray]:
    query_vectors: dict[str, np.ndarray] = {}
    for query_id, tokens, values in query_embeddings:
        vec = np.zeros(dimension, dtype=np.float32)
        if len(tokens):
            vals = np.asarray(values, dtype=np.float32)
            if normalize:
                norm = np.linalg.norm(vals)
                if norm > 0:
                    vals = vals / norm
            vec[np.asarray(tokens, dtype=np.int64)] = vals
        query_vectors[query_id] = vec
    return query_vectors


def rerank(
    runs: list[dict[str, list[str]]],
    doc_id_to_idx: dict[str, int],
    doc_matrix: np.ndarray,
    query_vectors: dict[str, np.ndarray],
    k: int,
) -> list[tuple[str, list[tuple[str, float]]]]:
    if k < 1:
        raise ValueError("k must be at least 1.")

    query_ids = list(dict.fromkeys(qid for run in runs for qid in run))
    results: list[tuple[str, list[tuple[str, float]]]] = []

    for query_id in query_ids:
        query_vec = query_vectors.get(query_id)
        if query_vec is None:
            continue

        candidate_ids = list(
            dict.fromkeys(doc_id for run in runs for doc_id in run.get(query_id, ()) if doc_id in doc_id_to_idx)
        )
        if not candidate_ids:
            continue

        row_indices = np.fromiter(
            (doc_id_to_idx[doc_id] for doc_id in candidate_ids),
            dtype=np.intp,
            count=len(candidate_ids),
        )
        scores = doc_matrix[row_indices] @ query_vec

        if len(scores) > k:
            top_idx = np.argpartition(scores, -k)[-k:]
            top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        else:
            top_idx = np.argsort(scores)[::-1]

        ranking = [(candidate_ids[i], float(scores[i])) for i in top_idx]
        results.append((query_id, ranking))

    return results


@retrieve_command()
@click.argument("run-paths", type=click.Path(exists=True, resolve_path=True, path_type=Path), nargs=-1, required=True)
@click.option(
    "--normalize",
    is_flag=True,
    default=False,
    show_default=True,
    help="L2-normalize embeddings before scoring (cosine similarity instead of raw inner product).",
)
def main(dataset, embedding, output, k, run_paths, normalize):
    if len(run_paths) < 2:
        raise click.BadParameter("At least two run paths must be provided.", param_hint="RUN_PATHS")

    metadata: tuple[list[dict], list[dict]] = ([], [])
    for run_path in run_paths:
        for i, meta_type in enumerate(["index", "retrieval"]):
            meta_path = run_path / f"{meta_type}-metadata.yml"
            if meta_path.exists():
                metadata[i].append(yaml.safe_load(meta_path.read_text()))

    output.mkdir(parents=True, exist_ok=True)
    metric_suffix = "-cosine" if normalize else ""
    tag = f"embedding-rerank-{embedding.replace('/', '-')}-{k}{metric_suffix}"

    lsr_benchmark.register_to_ir_datasets(dataset)
    register_metadata(
        {
            "actor": {"team": "reneuir-baselines"},
            "tag": tag,
        }
    )

    print("Loading runs and embeddings...")
    runs = [load_run(path / "run.txt.gz") for path in run_paths]
    needed_queries = {qid for run in runs for qid in run}
    needed_docs = {doc_id for run in runs for doc_ids in run.values() for doc_id in doc_ids}

    doc_embedding_data = [item for item in load_embeddings(dataset, embedding, "doc") if item[0] in needed_docs]
    query_embedding_data = [item for item in load_embeddings(dataset, embedding, "query") if item[0] in needed_queries]
    dimension = determine_dimension(doc_embedding_data, query_embedding_data)
    doc_id_to_idx, doc_matrix = build_doc_matrix(doc_embedding_data, dimension, normalize)
    query_vectors = build_query_vectors(query_embedding_data, dimension, normalize)
    print("Done loading runs and embeddings.")

    retrieval_metadata_path = output / "retrieval-metadata.yml"
    with tracking(
        export_file_path=retrieval_metadata_path,
        export_format=ExportFormat.IR_METADATA,
    ):
        results = rerank(runs, doc_id_to_idx, doc_matrix, query_vectors, k)

    with open(retrieval_metadata_path) as f:
        metadata[1].append(yaml.safe_load(f))

    with gzip.open(output / "run.txt.gz", "wt") as run_file:
        for query_id, ranking in results:
            for rank, (doc_id, score) in enumerate(ranking, start=1):
                run_file.write(f"{query_id} Q0 {doc_id} {rank} {score} {tag}\n")

    with TemporaryDirectory() as tmp:
        embedding_dir = Path(tmp) / ".embedding"
        write_embedding_metadata(list(run_paths), embedding_dir)
        shutil.copytree(embedding_dir, output / ".embedding", dirs_exist_ok=True)

    write_joint_metadata(metadata[0], tag, output / "index-metadata.yml")
    write_joint_metadata(metadata[1], tag, retrieval_metadata_path)


if __name__ == "__main__":
    main()
