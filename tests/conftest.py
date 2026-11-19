import os
import tempfile

# Point the data directory at a throwaway folder *before* worldwalk is imported.
_TMP = tempfile.mkdtemp(prefix="worldwalk-test-")
os.environ["WORLDWALK_DATA"] = _TMP

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_store():
    """~20 synthetic panoramas with descriptors, classic embeddings and a graph."""
    from worldwalk import config
    from worldwalk.descriptors import compute_descriptors
    from worldwalk.embed.pipeline import embed_dataset
    from worldwalk.graph import build_graph
    from worldwalk.sources.synthetic import BIOMES, generate
    from worldwalk.store import Pano, Store, write_pano_images

    config.ensure_dirs()
    st = Store()
    anchors = {"city": (37.78, -122.42), "desert": (36.46, -116.87), "forest": (47.6, -121.7),
               "snow": (45.92, 6.87), "coast": (43.3, 5.37)}
    for i in range(20):
        biome = BIOMES[i % len(BIOMES)]
        pid = f"syn_{biome}_{i}"
        if pid in st:
            continue
        lat, lon = anchors[biome]
        write_pano_images(pid, generate(biome, seed=i, width=1024))
        st.add(Pano(id=pid, source="synthetic", source_id=str(i), lat=lat + 0.01 * i, lon=lon,
                    city=f"Synthetic {biome}", country="XX"))
    compute_descriptors(st)
    embed_dataset("tiny", st)
    embed_dataset("gist", st)
    build_graph("tiny", st, k=8, candidates=24, min_dist_m=0)
    build_graph("gist", st, k=8, candidates=24, min_dist_m=0)
    return st
