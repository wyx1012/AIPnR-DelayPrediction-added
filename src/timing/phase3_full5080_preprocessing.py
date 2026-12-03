"""On-disk float32 accumulation for exact training medians and quantiles."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .build_manifest import COMPONENTS
from .dataset import TargetTransform
from .runtime import sha256


class Float32Values:
    def __init__(self, path):
        self.path = path
        self.count = 0

    def __enter__(self):
        self.handle = self.path.open("wb")
        return self

    def __exit__(self, *error):
        self.handle.close()

    def append(self, values):
        if values.dtype != np.dtype("float32"):
            raise TypeError(f"Expected the decoded float32 layout dtype, got {values.dtype}")
        values.tofile(self.handle)
        self.count += values.size

    def reduce(self, statistic, error):
        self.handle.close()
        if not self.count:
            raise ValueError(error)
        # Read and partition one contiguous array at a time. Float32 values are
        # unmodified on disk and NumPy uses the same order/interpolation rules.
        values = np.fromfile(self.path, dtype=np.float32)
        if len(values) != self.count:
            raise ValueError(f"Incomplete preprocessing spool: {self.path}")
        return float(statistic(values, overwrite_input=True))


def fit_preprocessing(samples, transform_kind, quantile, spool_dir, evidence=None):
    spool_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        directory = Path(stack.enter_context(TemporaryDirectory(prefix="fit-", dir=spool_dir)))
        positive, distances, fanouts = [stack.enter_context(Float32Values(directory / name))
                                       for name in ("positive", "distances", "fanouts")]
        inputs, split_audit = [], None
        for row, layout, indices, split_audit in samples:
            mask = layout.label_mask[indices].numpy()
            if transform_kind == "log1p":
                labels = layout.labels_ns[indices].numpy()[mask]
                if (labels < 0).any():
                    raise ValueError(f"{layout.sample_id}: negative delay under log1p")
                positive.append(labels[labels > 0])
            selected = layout.arc_features[indices[mask.any(1)]].numpy()
            distances.append(selected[:, 4])
            fanouts.append(selected[:, 6])
            paths = layout.metadata.get("stage_input_paths")
            if paths is None:
                paths = {part: row[f"timing_{part}_path"] for part in COMPONENTS}
            inputs.append({"sample_id": layout.sample_id, "layout": layout.metadata,
                           "input_sha256": getattr(layout, "input_sha256", None) or
                           {part: sha256(path) for part, path in paths.items()}})
        if evidence is not None:
            evidence.update(positive_scalars=int(positive.count), supervised_arcs=int(distances.count),
                            spool_bytes=4 * int(positive.count + distances.count + fanouts.count),
                            peak_float32_array_bytes=4 * int(max(positive.count, distances.count, fanouts.count)))
        scale = 1.0
        if transform_kind == "log1p":
            scale = positive.reduce(np.median, "Cannot fit log1p scale without a positive valid training label")
        thresholds = {"quantile": quantile}
        for name, values in (("long_wire_um", distances), ("high_fanout", fanouts)):
            thresholds[name] = values.reduce(lambda x, **kw: np.quantile(x, quantile, **kw),
                                             "Cannot fit hard-subset thresholds without a valid training arc")
        return TargetTransform(transform_kind, scale), thresholds, inputs, split_audit
