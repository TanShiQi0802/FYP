from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Union
import numpy as np
from vanguard_fl.protocol.client import Client
from vanguard_fl.protocol.quantize import Quantizer
from vanguard_fl.protocol.round import SecureAggregationRound
from vanguard_fl.protocol.server import Server
from .baselines import Setup, build_protocol
from .clients import SkellamClient
from .dp import NoisyQuantizer, gaussian_round_rdp, honese_noise_cohort, skellam_round_rdp
from .plain import PlainRound

@dataclass
class Harness:
    setup: Setup
    driver: Union[SecureAggregationRound, PlainRound]
    quantizer: Quantizer
    server: Optional[Server] = None
    clients: List[Client] = field(default_factory=list)
    noise_multiplier: float = 0.0
    noise_cohort: int = 0.0
    indicator_std: float = 0.0

    def beacon(self) -> bytes:
        if self.server is not None:
            return self.server.setup.beacon
        return self.driver.beacon

    def round_rdp(self, dim: int) -> Optional[np.ndarray]:
        privacy = self.setup.baseline.privacy
        if privacy == "distributed":
            q = self.quantizer
            return skellam_round_rdp(q.scale, q.clip, dim, self.noise_multiplier, self.indicator_std)
        if privacy == "local":
            return gaussian_round_rdp(self.noise_multiplier)

        return None

def make_harness(setup: Setup, client_ids: Sequence[int], beacon_provider: Callable[[int], bytes], *, sparsity: float, clip: float, noise_multiplier: float = 0.0, send_indicator: bool = False, indicator_std: float = 0.0, failure_prob: float = 1e-6, modulus: int = 1 << 32) -> Harness:
    n = len(client_ids)
    privacy = setup.baseline.privacy

    if not setup.baseline.secure:
        z = noise_multiplier if privacy == "local" else 0.0
        if privacy == "local" and z <= 0:
            raise ValueError("B5 needs a positive noise multiplier")
        driver = PlainRound(client_ids, sparsity, beacon_provider, local_noise_multiplier=z, send_indicator=send_indicator)
        return Harness(setup, driver, Quantizer(clip=clip, n_clients=n, modulus=modulus), noise_multiplier=z)

    if privacy == "distributed":
        if noise_multiplier <= 0:
            raise ValueError("B4 needs a positive noise multiplier")
        cohort = honese_noise_cohort(setup.min_cohort, n, setup.corruption_fraction)
        ind_std = indicator_std if send_indicator else 0.0
        quantizer: Quantizer = NoisyQuantizer(clip=clip, n_clients=n, modulus=modulus, noise_multiplier=noise_multiplier, noise_cohort=cohort, indicator_std=ind_std)
        server, clients = build_protocol(setup, client_ids, beacon_provider, client_cls=SkellamClient, failure_prob=failure_prob, client_kwargs={"send_indicator": send_indicator} )
        return Harness(setup, SecureAggregationRound(server, clients, sparsity), quantizer, server, clients, noise_multiplier, cohort, ind_std)

    server, clients = build_protocol(setup, client_ids, beacon_provider, failure_prob=failure_prob)
    return Harness(setup, SecureAggregationRound(server, clients, sparsity), Quantizer(clip=clip, n_clients=n, modulus=modulus), server, clients)
