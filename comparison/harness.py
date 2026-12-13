from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Union
import numpy as np
from vanguard_fl.protocol.client import Client
from vanguard_fl.protocol.quantize import Quantizer
from vanguard_fl.protocol.round import SecureAggregationRound
from vanguard_fl.protocol.server import Server
from .baselines import Setup, build_protocol
from .dp import gaussian_round_rdp, noise_cohort
from .plain import PlainRound


@dataclass
class Harness:
    setup: Setup
    driver: Union[SecureAggregationRound, PlainRound]
    quantizer: Quantizer
    server: Optional[Server] = None
    clients: List[Client] = field(default_factory=list)
    noise_multiplier: float = 0.0

    def beacon(self) -> bytes:
        if self.server is not None:
            return self.server.setup.beacon
        return self.driver.beacon

    def round_rdp(self, dim: int) -> Optional[np.ndarray]:
        privacy = self.setup.baseline.privacy
        if privacy == "distributed":
            return self.quantizer.round_rdp(dim)
        if privacy == "local":
            return gaussian_round_rdp(self.noise_multiplier)
        return None


def make_harness(setup: Setup, client_ids: Sequence[int], beacon_provider: Callable[[int], bytes], *,
                 sparsity: float, clip: float, noise_multiplier: float = 0.0, send_indicator: bool = False,
                 indicator_std: float = 0.0, failure_prob: float = 1e-6, modulus: int = 1 << 32) -> Harness:
    n = len(client_ids)
    privacy = setup.baseline.privacy

    if not setup.baseline.secure:
        z = noise_multiplier if privacy == "local" else 0.0
        if privacy == "local" and z <= 0:
            raise ValueError("B5 needs a positive noise multiplier")
        driver = PlainRound(client_ids, sparsity, beacon_provider, local_noise_multiplier=z,
                            send_indicator=send_indicator)
        return Harness(setup, driver, Quantizer(clip=clip, n_clients=n, modulus=modulus,
                                                send_indicator=send_indicator), noise_multiplier=z)

    if privacy == "distributed":
        if noise_multiplier <= 0:
            raise ValueError("B4 needs a positive noise multiplier")
        quantizer = Quantizer(clip=clip, n_clients=n, modulus=modulus, noise_multiplier=noise_multiplier,
                              noise_cohort=noise_cohort(setup),
                              indicator_std=indicator_std if send_indicator else 0.0,
                              send_indicator=send_indicator)
    else:
        quantizer = Quantizer(clip=clip, n_clients=n, modulus=modulus, send_indicator=True)

    server, clients = build_protocol(setup, client_ids, beacon_provider, failure_prob=failure_prob)
    return Harness(setup, SecureAggregationRound(server, clients, sparsity), quantizer, server, clients,
                   noise_multiplier if privacy == "distributed" else 0.0)
