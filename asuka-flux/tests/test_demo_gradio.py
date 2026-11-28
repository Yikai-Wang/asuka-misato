import importlib.util
import sys
import types
from contextlib import nullcontext
from pathlib import Path

import pytest


class _FakeTensor:
    def __init__(self, shape):
        self.shape = tuple(shape)

    def to(self, *args, **kwargs):
        return self

    def float(self):
        return self

    def detach(self):
        return self

    def unsqueeze(self, dim):
        shape = list(self.shape)
        if dim < 0:
            dim = len(shape) + 1 + dim
        shape.insert(dim, 1)
        return _FakeTensor(shape)

    def reshape(self, *shape):
        return _FakeTensor(shape)

    def repeat(self, *repeats):
        if len(repeats) == 1 and isinstance(repeats[0], (tuple, list)):
            repeats = tuple(repeats[0])
        if len(repeats) != len(self.shape):
            raise RuntimeError(
                f"Number of dimensions of repeat dims ({len(repeats)}) "
                f"must match tensor dimensions ({len(self.shape)})"
            )
        return _FakeTensor(tuple(s * r for s, r in zip(self.shape, repeats)))

    def _check_match(self, other):
        if isinstance(other, _FakeTensor) and self.shape != other.shape:
            for dim, (a, b) in enumerate(zip(self.shape, other.shape)):
                if a != b and a != 1 and b != 1:
                    raise RuntimeError(
                        f"The size of tensor a ({a}) must match the size of "
                        f"tensor b ({b}) at non-singleton dimension {dim}"
                    )
            if len(self.shape) != len(other.shape):
                raise RuntimeError(f"Shape mismatch: {self.shape} vs {other.shape}")

    def __sub__(self, other):
        self._check_match(other)
        return _FakeTensor(self.shape)

    def __rsub__(self, other):
        return self.__sub__(other)

    def __add__(self, other):
        self._check_match(other)
        return _FakeTensor(self.shape)

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, other):
        self._check_match(other)
        return _FakeTensor(self.shape)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        return _FakeTensor(self.shape)

    def __lt__(self, other):
        return _FakeTensor(self.shape)


class _FakeArray:
    def __init__(self, shape=(256, 256, 3)):
        self.shape = tuple(shape)

    def astype(self, _dtype):
        return self

    def __truediv__(self, other):
        return self

    def __sub__(self, other):
        return self

    def __rsub__(self, other):
        return self


class _FakeImage:
    def __init__(self, size=(64, 64), mode="RGB"):
        self.size = size
        self.mode = mode

    def convert(self, mode):
        return _FakeImage(self.size, mode)


def _install_stubs(monkeypatch, ckpt_tensors, loaded_paths):
    def _mod(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    fake_pil_image = _mod("PIL.Image", Image=_FakeImage, open=lambda p: _FakeImage())
    _mod("PIL", Image=fake_pil_image)

    fake_np = _mod(
        "numpy",
        float32="float32",
        array=lambda obj, *a, **kw: obj
        if isinstance(obj, _FakeArray)
        else _FakeArray(
            (obj.size[1], obj.size[0], 3)
            if isinstance(obj, _FakeImage) and obj.mode == "RGB"
            else (obj.size[1], obj.size[0])
            if isinstance(obj, _FakeImage)
            else (len(obj),)
        ),
    )

    def _no_grad(fn=None):
        if callable(fn):
            return fn
        return nullcontext()

    def _torch_load(path, *args, **kwargs):
        loaded_paths.append(path)
        if path not in ckpt_tensors:
            raise FileNotFoundError(path)
        return ckpt_tensors[path]

    fake_torch = _mod(
        "torch",
        bfloat16="bfloat16",
        float32="float32",
        device=object,
        no_grad=_no_grad,
        load=_torch_load,
        tensor=lambda arr, *a, **kw: _FakeTensor(getattr(arr, "shape", (1,))),
        from_numpy=lambda arr: _FakeTensor(getattr(arr, "shape", (1,))),
        einsum=lambda eq, t: _FakeTensor((t.shape[2], t.shape[0], t.shape[1])),
        any=lambda x: False,
        isnan=lambda x: False,
        mean=lambda x, dim=None: _FakeTensor((x.shape[0], x.shape[2])),
        zeros=lambda *shape: _FakeTensor(shape),
    )
    fake_torch.nn = _mod(
        "torch.nn",
        Module=object,
        Sequential=object,
        Linear=object,
        LayerNorm=object,
    )
    fake_torch.cuda = _mod(
        "torch.cuda",
        is_available=lambda: False,
        empty_cache=lambda: None,
        amp=_mod("torch.cuda.amp", autocast=lambda *a, **kw: nullcontext()),
    )
    monkeypatch.setitem(sys.modules, "torch.nn", fake_torch.nn)
    monkeypatch.setitem(sys.modules, "torch.cuda", fake_torch.cuda)
    monkeypatch.setitem(sys.modules, "torch.cuda.amp", fake_torch.cuda.amp)

    _mod("gradio")
    _mod(
        "cv2",
        INTER_AREA=1,
        INTER_NEAREST=0,
        resize=lambda img, size, interpolation=None: _FakeArray(
            (size[1], size[0], 3) if len(img.shape) == 3 else (size[1], size[0])
        ),
    )
    _mod(
        "einops",
        rearrange=lambda x, pattern, **kw: _FakeTensor((1, 3, 64, 64)),
        repeat=lambda x, *a, **kw: x,
    )
    _mod("transformers", pipeline=lambda *a, **kw: None)
    _mod("cprint", ccprint=lambda *a, **kw: None)
    _mod("omegaconf", OmegaConf=types.SimpleNamespace(load=lambda *a, **kw: {}))
    _mod("MAE")
    _mod("MAE.util", misc=types.SimpleNamespace(get_mae_model=lambda *a, **kw: None))
    _mod("ldm")
    _mod("ldm.modules")
    _mod("ldm.modules.diffusionmodules")
    _mod("ldm.modules.diffusionmodules.asuka_decoder", Decoder=object)
    _mod("src")
    _mod("src.flux")
    _mod(
        "src.flux.sampling",
        denoise=lambda model, **kw: _FakeTensor((1, 16, 64)),
        get_noise=lambda *a, **kw: _FakeTensor((1, 16, 8, 8)),
        get_schedule=lambda *a, **kw: [1.0, 0.0],
        prepare_fill_empty_prompt=lambda *a, **kw: {"img": _FakeTensor((1, 16, 64))},
        unpack=lambda x, h, w: _FakeTensor((1, 16, h // 8, w // 8)),
    )
    _mod(
        "src.flux.util",
        embed_watermark=lambda x: x,
        load_ae=lambda *a, **kw: None,
        load_flow_model=lambda *a, **kw: None,
    )
    _mod("src.flux.modules")
    _mod("src.flux.modules.layers", SingleStreamBlockAsuka=object)
    return fake_np, fake_torch


def _load_demo_gradio():
    demo_path = Path(__file__).resolve().parents[1] / "demo_gradio.py"
    spec = importlib.util.spec_from_file_location("demo_gradio_under_test", demo_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_dummy_inputs(tmp_path):
    img_path = tmp_path / "img.png"
    mask_path = tmp_path / "mask.png"
    img_path.write_bytes(b"")
    mask_path.write_bytes(b"")
    return str(img_path), str(mask_path)


class _DummyModule:
    def __init__(self, out=None):
        self._out = out

    def to(self, *args, **kwargs):
        return self

    def float(self):
        return self

    def __call__(self, *args, **kwargs):
        return self._out

    def forward_return_feature(self, x, mask, decoder_layer=6):
        return _FakeTensor((1, 256, 512))

    def my_decode(self, x, orig_img, mask):
        return _FakeTensor((1, 3, 64, 64))


def test_get_flux_asuka_res_loads_txt_256_embedding(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "vec.pt").write_bytes(b"")
    (ckpt_dir / "txt.pt").write_bytes(b"")
    (ckpt_dir / "txt_256.pt").write_bytes(b"")

    loaded_paths = []
    ckpt_tensors = {
        "./ckpt/vec.pt": _FakeTensor((1, 768)),
        "./ckpt/txt.pt": _FakeTensor((1, 128, 4096)),
        "./ckpt/txt_256.pt": _FakeTensor((1, 256, 4096)),
    }
    _install_stubs(monkeypatch, ckpt_tensors, loaded_paths)
    demo_gradio = _load_demo_gradio()

    img_path, mask_path = _make_dummy_inputs(tmp_path)
    res = demo_gradio.get_flux_asuka_res(
        img_path,
        mask_path,
        height=64,
        width=64,
        num_steps=1,
        guidance=30.0,
        torch_device="cpu",
        seed=42,
        offload=False,
        model=_DummyModule(),
        ae=_DummyModule(),
        visual_condition_extractor=_DummyModule(),
        alignment_clip=_DummyModule(_FakeTensor((1, 256, 768))),
        alignment_flant=_DummyModule(_FakeTensor((1, 256, 4096))),
    )

    assert res.shape == (1, 3, 64, 64)
    assert "./ckpt/txt_256.pt" in loaded_paths


def test_get_flux_asuka_res_raises_on_mismatched_txt_fallback(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "vec.pt").write_bytes(b"")
    (ckpt_dir / "txt.pt").write_bytes(b"")

    loaded_paths = []
    ckpt_tensors = {
        "./ckpt/vec.pt": _FakeTensor((1, 768)),
        "./ckpt/txt.pt": _FakeTensor((1, 128, 4096)),
    }
    _install_stubs(monkeypatch, ckpt_tensors, loaded_paths)
    demo_gradio = _load_demo_gradio()

    img_path, mask_path = _make_dummy_inputs(tmp_path)
    with pytest.raises(ValueError, match="txt_256.pt"):
        demo_gradio.get_flux_asuka_res(
            img_path,
            mask_path,
            height=64,
            width=64,
            num_steps=1,
            guidance=30.0,
            torch_device="cpu",
            seed=42,
            offload=False,
            model=_DummyModule(),
            ae=_DummyModule(),
            visual_condition_extractor=_DummyModule(),
            alignment_clip=_DummyModule(_FakeTensor((1, 256, 768))),
            alignment_flant=_DummyModule(_FakeTensor((1, 256, 4096))),
        )
