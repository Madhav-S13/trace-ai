"""Build examples/sample_run/ from Module 3's example output (real face crops).

Embeddings here come from the TEST-ONLY pixel stand-in (tests/standin_embedder.py), because the SFace model
cannot be downloaded in an offline sandbox. The stand-in is not a face-recognition model: it shows that the
pipeline mechanics (embeddings, DBSCAN, IDs, manifest, contact sheet) work on real crops. It says NOTHING about
how SFace would cluster these faces.

    python examples/make_example_run.py <output_dir>        # needs ../module3_face_detection/examples/sample_run
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
M4 = HERE.parent
sys.path[:0] = [str(M4), str(M4 / "tests")]
from face_embedding_clustering import EmbeddingClusteringConfig, generate_embeddings_and_cluster, verify_run  # noqa: E402
from standin_embedder import PixelStandInEmbedder                                                              # noqa: E402


def main(out: Path) -> None:
    src = M4.parent / "module3_face_detection" / "examples" / "sample_run"
    if not (src / "metadata" / "detection_manifest.json").is_file():
        raise SystemExit(f"Module 3 example not found at {src}")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
    res = generate_embeddings_and_cluster(
        out, config=EmbeddingClusteringConfig(min_crop_size=40), embedder=PixelStandInEmbedder())
    print(res.status, f"clusters={res.cluster_count} noise={res.noise_observation_count}",
          "verify:", verify_run(out) or "OK")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("example_out"))
