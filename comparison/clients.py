from __future__ import annotations
from typing import Optional
import numpy as np
from vanguard_fl.crypto import keys as ck
from __future__ import annotations
from typing import Optional
import numpy as np
from vanguard_fl.crypto import keys as ck
from vanguard_fl.protocol.beacon import randk_seed
from vanguard_fl.protocol.client import Client, ProtocolViolation, _payload_message
from vanguard_fl.protocol.messages import MaskedPayload, ModelBroadcast
from vanguard_fl.protocol.quantize import clip_l2
from vanguard_fl.protocol.sparsify import plan
from .dp import NoisyQuantizer, noise_rng, sample_skellam

class SkellamClient(Client):
    def __init__(self, *args, send_indicator: bool = False, noise_seed: Optional[int] = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.send_indicator = send_indicator
        self._noise = noise_rng(noise_seed)

    def compute_payload(self, broadcast: ModelBroadcast, gradient: np.ndarray, quantizer: NoisyQuantizer, sparsity: float) -> MaskedPayload:
        if not isinstance(quantizer, NoisyQuantizer):
            raise TypeError("SkellamClient needs a NoisyQuantizer(modulus headroom for the noise)")
        if broadcast.round_no != self.round_no:
            raise ProtocolViolation("model broadcast is for a different round")

        clipped_full, _, within = clip_l2(np.asarray(gradient, dtype=np.float64), broadcast.clip)
        seed = randk_seed(self.beacon, broadcast.round_no)
        indices, _ = plan(clipped_full.size, sparsity, seed, broadcast.round_no)
        body = quantizer.encode(clipped_full[indices]).astype(np.int64)

        body = body + sample_skellam(self._noise, quantizer.indicator_client_variance(), body.size)
        if self.send_indicator:
            if quantizer.indicator_std <= 0:
                raise ValueError("a quantile clip indicator must be noised; set indicatot_std > 0")
                bit = (1 if within else 0) + int(sample_skellam(self._noise, quantizer.indicator_client_variance(), 1)[0])

        else:
            bit = 0

        vector = np.mod(np.concatenate([body, np.array([bit], dtype=np.int64)]), quantizer.modulus).astype(np.uint32)
        self.payload_dim = vector.size
        vector = vector + self._masks(vector.size)
        sig = ck.sign(self.signing, _payload_message(self.round_no, broadcast.model_hash, vector))
        return MaskedPayload(self.id, self.round_no, broadcast.model_hash, vector, sig)

