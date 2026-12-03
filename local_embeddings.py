import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch

from retrieve import (
    CHECKPOINT_VIEWS,
    EMBEDDING_DIM,
    INPUT_SIZE,
    MODEL,
    MODEL_REPO,
    embedding_configuration,
    image_tensor,
    view_cache_record,
)


SPATIAL_STORE_FORMAT_VERSION = 1
PATCH_SIZE = 14
PATCH_GRID_SIZE = INPUT_SIZE // PATCH_SIZE


def band_starts(band_width_tokens, band_stride_tokens):
    last_start = PATCH_GRID_SIZE - band_width_tokens
    starts = list(range(0, last_start + 1, band_stride_tokens))
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def spatial_configuration(band_width_tokens, band_stride_tokens):
    return {
        **embedding_configuration(),
        "patch_size": PATCH_SIZE,
        "patch_grid_size": PATCH_GRID_SIZE,
        "band_width_tokens": band_width_tokens,
        "band_stride_tokens": band_stride_tokens,
        "band_starts": band_starts(band_width_tokens, band_stride_tokens),
    }


def spatial_store_path(output, band_width_tokens, band_stride_tokens):
    return output / (
        f"spatial_embedding_store_w{band_width_tokens}"
        f"_s{band_stride_tokens}.pt"
    )


def empty_spatial_store(band_count):
    return (
        [],
        torch.empty((0, EMBEDDING_DIM), dtype=torch.float32),
        torch.empty((0, band_count, EMBEDDING_DIM), dtype=torch.float16),
    )


def load_spatial_store(path, configuration):
    band_count = len(configuration["band_starts"])
    if not path.is_file():
        return empty_spatial_store(band_count)

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        records = payload["records"]
        global_embeddings = payload["global_embeddings"]
        band_embeddings = payload["band_embeddings"]
        if payload.get("format_version") != SPATIAL_STORE_FORMAT_VERSION:
            raise ValueError("unsupported store format")
        if payload.get("configuration") != configuration:
            raise ValueError("model, preprocessing, or band configuration changed")
        if not isinstance(records, list):
            raise ValueError("records must be a list")
        if not isinstance(global_embeddings, torch.Tensor):
            raise ValueError("global embeddings must be a tensor")
        if not isinstance(band_embeddings, torch.Tensor):
            raise ValueError("band embeddings must be a tensor")
        if global_embeddings.shape != (len(records), EMBEDDING_DIM):
            raise ValueError("invalid global embedding dimensions")
        if band_embeddings.shape != (
            len(records),
            band_count,
            EMBEDDING_DIM,
        ):
            raise ValueError("invalid band embedding dimensions")
        fingerprints = [record.get("fingerprint") for record in records]
        if None in fingerprints or len(set(fingerprints)) != len(fingerprints):
            raise ValueError("missing or repeated view fingerprints")
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(
            f"Ignoring incompatible spatial embedding store {path}: {error}",
            flush=True,
        )
        return empty_spatial_store(band_count)

    return (
        records,
        global_embeddings.to(dtype=torch.float32),
        band_embeddings.to(dtype=torch.float16),
    )


def save_spatial_store(
    path,
    configuration,
    records,
    global_embeddings,
    band_embeddings,
):
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(
            {
                "format_version": SPATIAL_STORE_FORMAT_VERSION,
                "configuration": configuration,
                "records": records,
                "global_embeddings": global_embeddings.contiguous(),
                "band_embeddings": band_embeddings.contiguous(),
            },
            temporary,
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def extract_spatial_embeddings(
    model,
    inputs,
    band_width_tokens,
    band_stride_tokens,
):
    features = model.forward_features(inputs)
    if not isinstance(features, dict):
        raise TypeError("DINOv2 forward_features did not return a dictionary")
    if "x_norm_clstoken" not in features or "x_norm_patchtokens" not in features:
        raise KeyError("DINOv2 output is missing CLS or patch tokens")

    global_embeddings = torch.nn.functional.normalize(
        features["x_norm_clstoken"],
        dim=1,
    )
    patch_tokens = features["x_norm_patchtokens"]
    token_count = patch_tokens.shape[1]
    grid_size = math.isqrt(token_count)
    if grid_size * grid_size != token_count or grid_size != PATCH_GRID_SIZE:
        raise ValueError(
            f"Expected a {PATCH_GRID_SIZE}x{PATCH_GRID_SIZE} patch grid, "
            f"received {token_count} tokens"
        )
    patch_grid = patch_tokens.reshape(
        patch_tokens.shape[0],
        grid_size,
        grid_size,
        patch_tokens.shape[2],
    )

    pooled_bands = []
    for start in band_starts(band_width_tokens, band_stride_tokens):
        band = patch_grid[:, :, start:start + band_width_tokens, :]
        pooled_bands.append(band.mean(dim=(1, 2)))
    band_embeddings = torch.stack(pooled_bands, dim=1)
    band_embeddings = torch.nn.functional.normalize(band_embeddings, dim=2)
    return global_embeddings.cpu(), band_embeddings.cpu()


def get_spatial_embeddings(
    views,
    output,
    batch_size,
    band_width_tokens=3,
    band_stride_tokens=1,
):
    if not views:
        raise ValueError("Cannot embed an empty view collection")
    if not 1 <= band_width_tokens <= PATCH_GRID_SIZE:
        raise ValueError(
            f"band_width_tokens must be between 1 and {PATCH_GRID_SIZE}"
        )
    if band_stride_tokens < 1:
        raise ValueError("band_stride_tokens must be positive")

    output.mkdir(parents=True, exist_ok=True)
    configuration = spatial_configuration(
        band_width_tokens,
        band_stride_tokens,
    )
    store_path = spatial_store_path(
        output,
        band_width_tokens,
        band_stride_tokens,
    )
    store_records, store_global, store_bands = load_spatial_store(
        store_path,
        configuration,
    )
    store_index = {
        record["fingerprint"]: index
        for index, record in enumerate(store_records)
    }

    current_records = [view_cache_record(view) for view in views]
    ordered_global = [None] * len(views)
    ordered_bands = [None] * len(views)
    missing = []
    for index, (view, record) in enumerate(zip(views, current_records)):
        stored_index = store_index.get(record["fingerprint"])
        if stored_index is None:
            missing.append((index, view, record))
        else:
            ordered_global[index] = store_global[stored_index]
            ordered_bands[index] = store_bands[stored_index]

    reused = len(views) - len(missing)
    print(
        f"Spatial embedding store: reused {reused}/{len(views)} views; "
        f"{len(missing)} need inference.",
        flush=True,
    )
    if not missing:
        return torch.stack(ordered_global), torch.stack(ordered_bands), configuration

    model = torch.hub.load(
        MODEL_REPO,
        MODEL,
        trust_repo=True,
        skip_validation=True,
    )
    model = model.to(device="cpu", dtype=torch.float32).eval()
    pending_records = []
    pending_global = []
    pending_bands = []
    pending_count = 0
    start_time = perf_counter()

    def checkpoint():
        nonlocal store_global, store_bands
        nonlocal pending_records, pending_global, pending_bands, pending_count
        if not pending_records:
            return
        new_global = torch.cat(pending_global)
        new_bands = torch.cat(pending_bands)
        store_records.extend(pending_records)
        store_global = torch.cat((store_global, new_global), dim=0)
        store_bands = torch.cat((store_bands, new_bands), dim=0)
        save_spatial_store(
            store_path,
            configuration,
            store_records,
            store_global,
            store_bands,
        )
        print(
            f"Checkpointed {len(store_records)} spatial embeddings to {store_path}",
            flush=True,
        )
        pending_records = []
        pending_global = []
        pending_bands = []
        pending_count = 0

    with torch.inference_mode():
        for offset in range(0, len(missing), batch_size):
            batch_items = missing[offset:offset + batch_size]
            inputs = torch.stack(
                [image_tensor(view.path) for _, view, _ in batch_items]
            )
            batch_global, batch_bands = extract_spatial_embeddings(
                model,
                inputs,
                band_width_tokens,
                band_stride_tokens,
            )
            batch_bands = batch_bands.to(dtype=torch.float16)
            for row, (view_index, _, _) in enumerate(batch_items):
                ordered_global[view_index] = batch_global[row]
                ordered_bands[view_index] = batch_bands[row]
            pending_records.extend(record for _, _, record in batch_items)
            pending_global.append(batch_global)
            pending_bands.append(batch_bands)
            pending_count += len(batch_items)

            done = offset + len(batch_items)
            print(
                f"Embedded {done}/{len(missing)} missing spatial views "
                f"({reused + done}/{len(views)} available) in "
                f"{perf_counter() - start_time:.1f}s",
                flush=True,
            )
            if pending_count >= CHECKPOINT_VIEWS:
                checkpoint()

    checkpoint()
    return torch.stack(ordered_global), torch.stack(ordered_bands), configuration
