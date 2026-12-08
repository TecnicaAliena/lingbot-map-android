"""Prepare one ordered DINO batch ahead of streaming reconstruction."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch


class PrefetchedPatchEncoder(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.ready = None

    def forward(self, normalized_images):
        if self.ready is None:
            return self.encoder(normalized_images)
        patch_tokens, self.ready = self.ready, None
        return patch_tokens

    @torch.inference_mode()
    def prepare(self, images, mean, std):
        batch, frames, channels, height, width = images.shape
        normalized = (images - mean) / std
        output = self.encoder(normalized.view(batch * frames, channels, height, width))
        return output["x_norm_patchtokens"] if isinstance(output, dict) else output


def prefetch_batches(batches, aggregator, to_tensor, waits):
    iterator = iter(batches)
    encoder = PrefetchedPatchEncoder(aggregator.patch_embed).eval()
    aggregator.patch_embed = encoder
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="lingbot-dino") as worker:
        def schedule():
            item = next(iterator, None)
            if item is None:
                return None
            tensor = to_tensor(item[0])
            job = worker.submit(encoder.prepare, tensor, aggregator._resnet_mean, aggregator._resnet_std)
            return item, tensor, job

        pending = schedule()
        while pending is not None:
            item, tensor, job = pending
            started = perf_counter()
            tokens = job.result()
            waits.append(perf_counter() - started)
            pending = schedule()
            encoder.ready = tokens
            yield (*item, tensor)
