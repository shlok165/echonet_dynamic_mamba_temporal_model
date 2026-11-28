"""Self-test: the live pipeline (decode -> PanEcho -> Sync) must reproduce the training cache's features and the
cached-feature prediction for the demo example videos. Prints aggregate differences only."""
import time

import numpy as np

from engine import Engine, config


def main():
    t0 = time.perf_counter()
    e = Engine()
    print(f"models loaded in {time.perf_counter() - t0:.1f}s; clock period (sampled frames) per seed:",
          [round(p, 2) for p in e.periods])
    ex = e.example_videos()
    print("examples:", len(ex))
    for k, x in enumerate(ex):
        path = config.VIDEO_DIR / f"{x['name']}.avi" if hasattr(config.VIDEO_DIR, "joinpath") else f"{config.VIDEO_DIR}/{x['name']}.avi"
        res, imgs, sals = e.predict(path)
        cached, xc = e.cached_prediction(x["name"])
        # feature check against the caches, at clip 0's frames
        from engine import decode
        fr, _ = decode(path)
        F, _ = e.features(fr)
        F = F.float().cpu().numpy()
        dirs = [config.feat_dir(n) for n in ("panecho_s3", "panecho_s3d2", "panecho_s3d4", "panecho")]
        rel = []
        for s, d in enumerate(dirs):
            c = np.load(f"{d}/{x['name']}.npy").astype(np.float32)
            assert c.shape[0] == F.shape[0], (c.shape, F.shape)
            a = F[:, s * 768:(s + 1) * 768]
            rel.append(float(np.linalg.norm(a - c) / np.linalg.norm(c)))
        print(f"example {k + 1}: live EF {res['ef']:.2f} (seed SD {res['ef_seed_sd']:.2f}), cached-feature EF "
              f"{cached:.2f}, |diff| {abs(res['ef'] - cached):.3f}; feature rel. error per stream "
              f"{[f'{r:.4f}' for r in rel]}; frames {res['n_frames']}, fps {res['fps']:.1f}; timings "
              f"{ {k_: round(v, 2) for k_, v in res['timings'].items()} }; {len(imgs)} frames, {len(sals)} maps")


if __name__ == "__main__":
    main()
