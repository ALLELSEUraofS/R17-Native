"""Optional compute backend for R17 Native. CPU uses the original NumPy path.

GPU: graph propagation, trainable state and dense language equations on GPU.
BOTH: graph-related embeddings and message aggregation on CPU, dense
recurrent/decoder equations on GPU. Autograd crosses that device boundary.
Original NPZ parameters and RMS accumulator format remain portable.
"""
import math
import numpy as np
import r17_board as sb

DECAY = 0.65
BOS, EOS, DOC, USER, MATE = range(5)


class DeviceUnavailable(RuntimeError):
    pass


def _torch():
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise DeviceUnavailable(
            "GPU/BOTH requires a GPU-enabled PyTorch installation. "
            "CPU mode remains available."
        ) from exc
    return torch


def accelerator(torch):
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        platform = "ROCm" if getattr(torch.version, "hip", None) else "CUDA"
        return torch.device("cuda:0"), platform + " / " + name
    if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
        return torch.device("xpu:0"), "XPU / " + torch.xpu.get_device_name(0)
    raise DeviceUnavailable(
        "No usable CUDA/ROCm/XPU device detected by installed PyTorch. "
        "Check GPU driver and GPU-enabled wheel; use --CPU if needed."
    )


def device_options(parser):
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--device", type=str.upper, choices=("CPU", "GPU", "BOTH"))
    for mode in ("CPU", "GPU", "BOTH"):
        g.add_argument("--"+mode, "--"+mode.lower(),
                       action="store_const", const=mode, dest="device")
    parser.set_defaults(device="CPU")
    return parser


def check_device(mode):
    if mode == "CPU":
        return
    t = _torch()
    dev, _ = accelerator(t)
    try:
        x = t.ones((2, 2), dtype=t.float32, device=dev)
        if float((x @ x).sum().item()) != 8.0:
            raise RuntimeError("unexpected accelerator result")
    except (RuntimeError, OSError) as exc:
        raise DeviceUnavailable(f"GPU calculation failed: {exc}") from exc


def show_devices():
    print("CPU: NumPy available")
    try:
        t = _torch()
        print("PyTorch:", t.__version__)
        dev, label = accelerator(t)
        check_device("GPU")
        print("GPU:", label, str(dev))
        if dev.type == "cuda":
            props = t.cuda.get_device_properties(dev)
            print("GPU memory GiB:", round(props.total_memory / 2**30, 2))
        print("BOTH: CPU relation graph & semantic board +", label, "dense recurrence/decoder")
    except DeviceUnavailable as exc:
        print("GPU/BOTH unavailable:", exc)


class DeviceEngine:
    def __init__(self, model, mode, *, _test_cpu=False):
        if mode not in ("GPU", "BOTH"):
            raise ValueError("accelerator engine requires GPU or BOTH")
        self.model = model
        self.mode = mode
        self.t = _torch()
        t = self.t

        # Private test override: command line never selects this.
        if _test_cpu:
            self.accel, label = t.device("cpu"), "CPU simulation"
        else:
            self.accel, label = accelerator(t)
        self.graph_dev = t.device("cpu") if mode == "BOTH" else self.accel

        self.p = {}
        self.acc = {}
        for key, value in model.p.items():
            dev = self.graph_dev if key in ("E", "B_in", "B_context", "B_kernel") else self.accel
            self.p[key] = t.tensor(
                value, dtype=t.float32, device=dev, requires_grad=True
            )
            self.acc[key] = t.tensor(
                model.acc[key], dtype=t.float32, device=dev
            )
        self.neighbors, self.weights = self._graph(
            model.neighbors, model.weights
        )
        self.dim = model.dim
        self.hidden = model.hidden
        self.relations = model.neighbors.shape[1]
        print("device mode:", mode, "|", label)
        print("relation graph & semantic board:", self.graph_dev,
              "| dense recurrence/decoder:", self.accel)

    def _graph(self, neighbors, weights):
        t = self.t
        return (
            t.tensor(neighbors, dtype=t.long, device=self.graph_dev),
            t.tensor(weights, dtype=t.float32, device=self.graph_dev)
        )

    def zero(self, batch):
        t = self.t
        return (
            t.zeros((batch, self.hidden), dtype=t.float32, device=self.accel),
            t.zeros((batch, self.relations, self.dim), dtype=t.float32,
                    device=self.graph_dev),
            t.zeros((batch, sb.N), dtype=t.float32, device=self.graph_dev)
        )

    def _forward(self, x, frame, h0, g0, s0, anchor, neighbors, weights, structure=None):
        p = self.p
        ni = neighbors[x]
        nw = weights[x]
        message = (p["E"][ni] * nw.unsqueeze(-1)).sum(dim=2)
        g = DECAY*g0 + (1-DECAY)*message
        z = self.t.cat(
            [p["E"][x], g.reshape(x.shape[0], -1), frame], dim=1
        ).to(self.accel)

        # In BOTH, z.to(accel) remains differentiable; E gets CPU gradients.
        pre = z @ p["W"] + h0 @ p["H"] + p["b"]
        if self.model.board_enabled:
            moves = [self.t.roll(s0.reshape(-1,sb.HEIGHT,sb.WIDTH),
                                 shifts=(dy,dx), dims=(1,2)).reshape(-1,sb.N)
                     for dy,dx in sb.MOVES]
            field = self.t.tanh((p["E"][x] @ p["B_in"])/math.sqrt(self.dim) +
                            (h0.to(self.graph_dev) @ p["B_context"])/math.sqrt(self.hidden) +
                            .75*anchor +
                            sum(k*m for k,m in zip(p["B_kernel"],moves)))
            pre = pre + (field.to(self.accel) @ p["B_out"])/math.sqrt(sb.N)
        else:
            field = self.t.zeros_like(s0)
        if structure is not None:
            pre = pre + structure.to(self.accel) @ p["R09_in"]
        h = self.t.tanh(pre)
        logits = h @ p["O"] + p["c"]
        return logits, h, g, field

    def train_batch(self, xs, ys, masks, frames, rate, anchors=None, structures=None):
        t = self.t
        import torch.nn.functional as F
        batch, steps = xs.shape
        x = t.as_tensor(xs, dtype=t.long, device=self.graph_dev)
        y = t.as_tensor(ys, dtype=t.long, device=self.accel)
        mask = t.as_tensor(masks, dtype=t.float32, device=self.accel)
        frame = t.as_tensor(frames, dtype=t.float32, device=self.graph_dev)
        if anchors is None:
            anchors = sb.anchors_for_batch(self.model.vocab, xs)
        anchors = t.as_tensor(anchors, dtype=t.float32, device=self.graph_dev)
        if structures is not None:
            structures = t.as_tensor(structures, dtype=t.float32, device=self.accel)

        for p in self.p.values():
            p.grad = None

        h, g, field = self.zero(batch)
        loss = t.zeros((), dtype=t.float32, device=self.accel)

        for i in range(steps):
            logits, h, g, field = self._forward(
                x[:, i], frame[:, i] if frame.ndim == 3 else frame, h, g, field, anchors[:,i],
                self.neighbors, self.weights,
                structure=structures[:, i] if structures is not None else None
            )
            loss = loss + (F.cross_entropy(
                logits, y[:, i], reduction="none"
            ) * mask[:, i]).sum()

        loss = loss / mask.sum().clamp_min(1)
        loss.backward()

        with t.no_grad():
            norm = math.sqrt(sum(
                float(p.grad.square().sum().item())
                for p in self.p.values() if p.grad is not None
            ))
            clip = min(1.0, 5.0 / max(norm, 1e-8))
            for key, param in self.p.items():
                if param.grad is None:
                    continue
                d = param.grad * clip
                avg = self.acc[key]
                avg.mul_(0.98).addcmul_(d, d, value=0.02)
                param.addcdiv_(d, avg.sqrt().add_(1e-6), value=-rate)
                param.grad = None

        self.model.steps += 1
        return float(loss.detach().item())

    def sync(self):
        for key, tensor in self.p.items():
            self.model.p[key] = tensor.detach().cpu().numpy().copy()
            self.model.acc[key] = self.acc[key].detach().cpu().numpy().copy()

    def score_continuation(self,prompt,continuation,frame):
        t=self.t
        m=self.model
        ids=([BOS,USER]+m.vocab.encode(prompt)+[MATE])[-768:]
        target=m.vocab.encode(continuation)
        if not target:
            raise ValueError("empty continuation")
        f=t.as_tensor(frame,dtype=t.float32,device=self.graph_dev).reshape(1,-1)
        h,g,field=self.zero(1)
        stream=sb.AnchorStream(m.vocab)
        def step(token,h,g,field):
            x=t.tensor([token],dtype=t.long,device=self.graph_dev)
            anchor=t.as_tensor(stream.step(token)[None,:],dtype=t.float32,device=self.graph_dev)
            return self._forward(x,f,h,g,field,anchor,self.neighbors,self.weights)
        total=0.0
        with t.no_grad():
            for token in ids:
                logits,h,g,field=step(token,h,g,field)
            for i,token in enumerate(target):
                z=logits[0].to(t.float64)
                total+=float((z[token]-t.logsumexp(z,dim=0)).item())
                if i+1<len(target):
                    logits,h,g,field=step(token,h,g,field)
        return {"tokens":len(target),"mean_logp":total/len(target)}

    def generate(self, prompt, frame, links=(), history=(), limit=100,
                 temperature=0.8, dialogue=True, reasoning=None):
        if temperature <= 0:
            raise ValueError("temperature must be positive")

        t = self.t
        m = self.model
        ids = [BOS]
        if dialogue:
            for q, a in history:
                ids += (
                    [USER] + m.vocab.encode(q)
                    + [MATE] + m.vocab.encode(a) + [EOS]
                )
            ids += [USER] + m.vocab.encode(prompt) + [MATE]
        else:
            ids += [DOC] + m.vocab.encode(prompt)
        ids = ids[-768:]

        # Runtime hints use the original graph code. Avoid retaining a
        # duplicate GPU copy unless there are local graph changes.
        if links:
            ni, nw = self._graph(*m.runtime_graph(links))
        else:
            ni, nw = self.neighbors, self.weights

        f = t.as_tensor(frame, dtype=t.float32,
                        device=self.graph_dev).reshape(1, -1)
        h, g, field = self.zero(1)
        stream = sb.AnchorStream(m.vocab)
        output = []
        structural = None
        with t.no_grad():
            for token in ids:
                x = t.tensor([token], dtype=t.long, device=self.graph_dev)
                anchor = t.as_tensor(stream.step(token)[None,:],
                                     dtype=t.float32, device=self.graph_dev)
                logits, h, g, field = self._forward(x, f, h, g, field, anchor, ni, nw)

            for _ in range(limit):
                scores = logits[0].clone()
                scores[[BOS, DOC, USER, MATE]] = -float("inf")
                scores = scores / temperature
                values, indices = t.topk(scores, min(24, scores.numel()))
                probs = t.softmax(values, dim=0).cpu().numpy().astype(np.float64)
                probs /= probs.sum()
                token = int(m.rng.choice(indices.cpu().numpy(), p=probs))
                if token == EOS:
                    break
                output.append(token)
                if reasoning is not None:
                    update = reasoning(output)
                    if update is not None:
                        next_frame, next_links, next_structure = update
                        structural = t.as_tensor(next_structure, dtype=t.float32, device=self.accel).reshape(1, -1)
                        f = t.as_tensor(next_frame, dtype=t.float32, device=self.graph_dev).reshape(1, -1)
                        if next_links:
                            ni, nw = self._graph(*m.runtime_graph(next_links))
                        else:
                            ni, nw = self.neighbors, self.weights
                x = t.tensor([token], dtype=t.long, device=self.graph_dev)
                anchor = t.as_tensor(stream.step(token)[None,:],
                                     dtype=t.float32, device=self.graph_dev)
                logits, h, g, field = self._forward(x, f, h, g, field, anchor, ni, nw, structure=structural)
        m.last_board = field[0].detach().cpu().numpy().copy() if m.board_enabled else None
        return m.vocab.decode(output)
