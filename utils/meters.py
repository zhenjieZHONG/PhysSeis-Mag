class AverageMeter:
    """Tracks current and cumulative weighted averages for scalar metrics."""

    def __init__(self, name: str, fmt: str = ":012f"):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0

    def __str__(self) -> str:
        fmtstr = "{name} {val" + self.fmt + "} ({avg" + self.fmt + "})"
        return fmtstr.format(**self.__dict__)


class ProgressMeter:
    """Formats step-level training and evaluation progress strings."""

    def __init__(self, num_batches: int, meters: list, prefix: str = ""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def get_str(self, batch_idx: int, name: str) -> str:
        entries = [self.prefix + self.batch_fmtstr.format(batch_idx) + name]
        entries += [str(meter) for meter in self.meters]
        return "  ".join(entries)

    def set_meters(self, meters: list):
        self.meters = meters

    @staticmethod
    def _get_batch_fmtstr(num_batches: int) -> str:
        num_digits = len(str(max(num_batches, 1)))
        fmt = "{:" + str(num_digits) + "d}"
        return "[" + fmt + "/" + fmt.format(num_batches) + "]"