"""Forward pass on synthetic features. No encoder, patient data or weights needed."""

import torch

from svs_decoders import HEADS, build_decoder, decode_events, per_second_scores, spatial_pool


@torch.inference_mode()
def main():
    torch.manual_seed(7)
    torch.set_num_threads(2)
    # Four consecutive 16-frame clips from the same simulated video.
    patches = torch.randn(4, 8, 196, 1024)
    regions = spatial_pool(patches).half().reshape(1, 32, 16, 1024).float()
    print("Synthetic data and random parameters. Scores are for shape checks only.")
    print("Decoder input", list(regions.shape))
    for name in HEADS:
        model = build_decoder(name).eval()
        output = model(regions)
        scores = per_second_scores(output)
        events = decode_events(scores[0].numpy())
        params = sum(p.numel() for p in model.parameters())
        print(f"{name:5} {params:>11,} parameters, {list(scores.shape)} scores, {len(events)} candidates")


if __name__ == "__main__":
    main()
