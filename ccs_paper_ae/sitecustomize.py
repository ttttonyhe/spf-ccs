"""Runtime compatibility shims for the AE reproduction environment."""

try:
    import numpy as np
except Exception:
    np = None
else:
    if not hasattr(np, "BUFSIZE"):
        np.BUFSIZE = 8192

try:
    import torch.distributed.elastic.agent.server.api as elastic_api
    from torch.distributed.elastic.utils.distributed import get_socket_with_port
except Exception:
    pass
else:
    if not hasattr(elastic_api, "log") and hasattr(elastic_api, "logger"):
        elastic_api.log = elastic_api.logger
    if not hasattr(elastic_api, "_get_socket_with_port"):
        elastic_api._get_socket_with_port = get_socket_with_port
