from __future__ import annotations

import collections
import copy
import sys
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

__all__ = ["Momentum"]

# Module-level NamedTuple for survival data (class-level namedtuple is not supported by mypy).
_SurvivalTuple = collections.namedtuple("_SurvivalTuple", ["estimate", "event", "time"])


class Momentum(nn.Module):  # type: ignore[misc]
    r"""
    Survival framework to momentum update learning to decouple batch size during model training.
    Two networks are concurrently trained, an online network and a target network. The online network outputs batches
    are concatenated and used by the target network, so it virtually increases its batch size.

    The target network (k)is updated using an exponential momentum average (**EMA**) using parameters from the online network (q).
    The online network is trained using a memory bank of previously computed log hazards, but only tracking loss from current batch.

    .. math::
            \theta_k \leftarrow m \theta_k + (1 - m) \theta_q

    with `m=0.999`.


    Here is a pseudo python code to illustrate what is going on under the hood.

    .. highlight:: python
    .. code-block:: python

        model_q = model_k  # Same architecture, random weights
        model_k.require_grad = False  # No gradient update for target network (k)
        hz_memory_bank = deque(maxlen=n * batch_size)  # Double-ended queue size n * batch_size

        for epoch in epochs:
            hz_q = model_q(batch)  # Compute current estimate w/ ONLINE network (q)
            hz_loss = hz_memory_bank + hz_q  # Combine current log hz and memory bank
            loss = loss_function(hz_loss)  # Compute loss with pooled log hz
            loss.backward()  # Update online model (q) w/ PyTorch autograd
            model_k.ema_update(model_q)  # Update target model (k) with Exponential Moving Average (EMA)
            hz_k = model_k(batch)  # Compute batch estimate w/ TARGET network (k)
            hz_memory_bank += hz_k  # Replace oldest batch with current from memory bank

    Note:
        This code is inspired from MoCo :cite:p:`he2019` and its ability to decouple batch size from training size.

    Note:
        A notable difference is that memory bank is updated at the end of the step, not at the beginning. This is because
        MoCo uses the target network batch for the positive pair, while we use a rank-based loss function. We then need
        to exclude the current batch from the memory bank to effectively compute our loss.


    References:
        .. bibliography::
            :filter: False

            he2019

    """

    def __init__(
        self,
        backbone: nn.Module,
        loss: Callable[..., Any],
        batchsize: int = 16,
        steps: int = 10,
        rate: float = 0.999,
    ):
        """
        Initialise the momentum class. Use must provide their model as backbone.

        Args:
            backbone (nn.Module):
                Torch model to be use as backbone. The model must return either one (Cox) or two outputs (Weibull)
            loss (Callable): Torchsurv loss function (Cox, Weibull)
            batchsize (int, optional):
                Number of samples per batch. Defaults to 16.
            steps (int, optional):
                Number of queued batches to be stored for training. Defaults to 10.
            rate (float, optional):
                Exponential moving average rate. Defaults to 0.999.

        Examples:
            >>> from torchsurv.loss import cox, weibull
            >>> _ = torch.manual_seed(42)
            >>> n = 4
            >>> params = torch.randn((n, 16), dtype=torch.float)
            >>> events = torch.randint(low=0, high=2, size=(n,), dtype=torch.bool)
            >>> times = torch.randint(low=1, high=100, size=(n,), dtype=torch.float)
            >>> backbone = torch.nn.Sequential(torch.nn.Linear(16, 1))  # Cox expect one output
            >>> model = Momentum(backbone=backbone, loss=cox.neg_partial_log_likelihood)
            >>> model(params, events, times)
            tensor(0.0978, grad_fn=<DivBackward0>)
            >>> model.online(params)  # online network (q) - w/ gradient
            tensor([[-0.7867],
                    [ 0.3161],
                    [-1.2158],
                    [-0.8195]], grad_fn=<AddmmBackward0>)
            >>> model.target(params)  # target network (k) - w/o gradient
            tensor([[-0.7867],
                    [ 0.3161],
                    [-1.2158],
                    [-0.8195]])

        Note:
            `self.encoder_k` is the recommended to be used for inference. It refers to the target network (momentum).
        """
        super().__init__()
        self.rate = rate
        self.online = copy.deepcopy(backbone)  # q >> online network
        self.target = copy.deepcopy(backbone)  # k >> target network (momentum)
        self._init_encoder_k()
        self.loss = loss

        # survival data structure
        self.survtuple = _SurvivalTuple

        # Hazards: current batch & memory
        self.memory_q: collections.deque[Any] = collections.deque(maxlen=batchsize)  # online (q)
        self.memory_k: collections.deque[Any] = collections.deque(maxlen=batchsize * steps)  # target (k)

    def forward(self, inputs: torch.Tensor, event: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """Compute the loss for the current batch and update the memory bank using momentum class.

        Args:
            inputs (torch.Tensor): Input tensors to the backbone model.
            event (torch.Tensor, bool): Event indicator (= True if event occurred).
            time (torch.Tensor, float): Event or censoring time.

        Returns:
            torch.Tensor: A loss tensor for the current batch.

        Examples:
            >>> from torchsurv.loss import cox, weibull
            >>> _ = torch.manual_seed(42)
            >>> n = 128  # samples
            >>> x = torch.randn((n, 16))
            >>> y = torch.randint(low=0, high=2, size=(n,), dtype=torch.bool)
            >>> t = torch.randint(low=1, high=100, size=(n,), dtype=torch.float)
            >>> backbone = torch.nn.Sequential(torch.nn.Linear(16, 1))  # (log hazards)
            >>> model_cox = Momentum(backbone, loss=cox.neg_partial_log_likelihood)  # Cox loss
            >>> with torch.no_grad():
            ...     model_cox.forward(x, y, t)
            tensor(2.1366)
            >>> backbone = torch.nn.Sequential(torch.nn.Linear(16, 2))  # (lambda, rho)
            >>> model_weibull = Momentum(backbone, loss=weibull.neg_log_likelihood_weibull)  # Weibull loss
            >>> with torch.no_grad():
            ...     torch.round(model_weibull.forward(x, y, t), decimals=2)
            tensor(68.0400)

        """

        online_estimate = self.online(inputs)
        for estimate in zip(online_estimate, event, time):
            self.memory_q.append(self.survtuple(*estimate))
        loss = self._bank_loss()
        with torch.no_grad():
            self._update_momentum_encoder()
            target_estimate = self.target(inputs)
            for estimate in zip(target_estimate, event, time):
                self.memory_k.append(self.survtuple(*estimate))
        return loss

    @torch.no_grad()  # type: ignore[untyped-decorator]
    def infer(self, inputs: torch.Tensor) -> torch.Tensor:
        """Evaluate data with target network

        Args:
            x (torch.Tensor): Input tensors to the backbone model

        Returns:
            torch.Tensor: Predictions from target (momentum) network without augmentation (.eval()) nor gradient.

        Examples:
            >>> from torchsurv.loss import weibull
            >>> _ = torch.manual_seed(42)
            >>> backbone = torch.nn.Sequential(torch.nn.Linear(8, 2))  # Weibull expect two outputs
            >>> model = Momentum(backbone=backbone, loss=weibull.neg_log_likelihood_weibull)
            >>> model.infer(torch.randn((3, 8)))
            tensor([[ 0.5342,  0.0062],
                    [ 0.6439,  0.7863],
                    [ 0.9771, -0.8513]])

        """
        self.target.eval()  # notify all your layers that you are in eval mode
        outputs: torch.Tensor = self.target(inputs)
        return outputs

    def _bank_loss(self) -> torch.Tensor:
        """compute the negative log-likelihood from memory bank"""

        # Combine current batch and momentum
        bank = self.memory_k + self.memory_q
        assert all(x in bank[0]._fields for x in ["estimate", "event", "time"]), "All fields must be present"
        log_estimates = torch.stack([mem.estimate.cpu() for mem in bank]).squeeze()
        events = torch.stack([mem.event.cpu() for mem in bank]).squeeze()
        times = torch.stack([mem.time.cpu() for mem in bank]).squeeze()
        loss: torch.Tensor = self.loss(log_estimates, events, times)
        return loss

    @torch.no_grad()  # type: ignore[untyped-decorator]
    def _update_momentum_encoder(self) -> None:
        """Exponential moving average"""
        for param_b, param_m in zip(self.online.parameters(), self.target.parameters()):
            param_m.data = param_m.data * self.rate + param_b.data * (1.0 - self.rate)

    @torch.no_grad()  # type: ignore[untyped-decorator]
    def _init_encoder_k(self) -> None:
        """
        Initialize the target network (encoder_k) with the parameters of the online network (encoder_q).
        The requires_grad attribute of the target network parameters is set to False to prevent gradient updates during training,
        ensuring that the target network remains a stable reference point.
        This method uses the `copy_` method to copy the parameters from the online network to the target network
        and sets the requires_grad attribute of the target network parameters to False to prevent gradient updates.
        """
        for param_q, param_k in zip(self.online.parameters(), self.target.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False


if __name__ == "__main__":
    import doctest

    # Run doctest
    results = doctest.testmod()
    if results.failed == 0:
        print("All tests passed.")
    else:
        print("Some doctests failed.")
        sys.exit(1)
