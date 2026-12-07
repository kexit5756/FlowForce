import random
from typing import Optional

import numpy as np
import torch


def set_seed(seed: int, cuda: Optional[bool] = None):
    """Deterministic init across python / numpy / torch (+ cuda when available).

    Mirrors the seeding block previously inlined in ``setup_experiment``.
    Setting ``torch.backends.cudnn.deterministic = True`` + ``benchmark = False``
    matches the v1 behavior; callers that want speed over determinism can
    re-flip those after this call.
    """
    if cuda is None:
        cuda = torch.cuda.is_available()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
