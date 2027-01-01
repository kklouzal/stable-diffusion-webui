"""modules/video/models.py: what the video API accepts, and the engine graphs it makes of it."""
import ast
import importlib.util
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "modules" / "video" / "models.py"


@pytest.fixture(scope="module")
def models():
    spec = importlib.util.spec_from_file_location("video_models", SOURCE)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module  # dataclasses look their module up while it loads
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        del sys.modules[spec.name]


def request(models, model, **changes):
    body = {"model": model, "prompt": "waves", "width": 1024, "height": 1024, **changes}
    return models.VideoRequest.parse(body, random_seed=7)


@pytest.mark.parametrize("model,seconds,fps,frames", [
    ("minimax-h3", 4, 24, 107), ("minimax-h3", 5, 24, 124), ("minimax-h3", 15, 24, 362),
    ("ltx-2.5", 5, 24, 121), ("ltx-2.5", 2, 25, 57), ("ltx-2.5", 20, 48, 961),
])
def test_clip_lengths_are_the_models_next_valid_frame_count(models, model, seconds, fps, frames):
    parsed = request(models, model, seconds=seconds, fps=fps)
    assert parsed.frames == frames
    assert parsed.frames >= seconds * fps


def test_defaults_and_random_seed(models):
    parsed = request(models, "minimax-h3")
    assert (parsed.mode.id, parsed.steps, parsed.seconds, parsed.fps, parsed.seed, parsed.keep_sound) == ("fast", 8, 5, 24, 7, True)
    assert request(models, "minimax-h3", seed=3).seed == 3
    assert request(models, "minimax-h3", seed=0).seed == 0


def test_settings_repeat_the_request(models):
    for parsed in (request(models, "ltx-2.5", seconds=3, fps=30, guidance=2.5, image_strength=0.5, negative_prompt="blur", sound="wind", keep_sound=False, seed=9),
                   request(models, "minimax-h3", mode="best", sparse=True, easycache=True, small_first=True, seed=9)):
        settings = parsed.settings()
        settings.pop("frames")
        assert models.VideoRequest.parse(settings, random_seed=1) == parsed


@pytest.mark.parametrize("model,changes,text", [
    ("wan", {}, "Choose a video model"),
    (["ltx-2.5"], {}, "Choose a video model"),
    ("minimax-h3", {"mode": "standard"}, "no mode"),
    ("minimax-h3", {"prompt": "  "}, "Write a prompt"),
    ("minimax-h3", {"prompt": ["a"]}, "must be text"),
    ("minimax-h3", {"width": 1000}, "steps of 32"),
    ("minimax-h3", {"width": None}, "steps of 32"),
    ("minimax-h3", {"width": 1344, "height": 1344}, "too large"),
    ("minimax-h3", {"fps": 30}, "24 frames"),
    ("minimax-h3", {"seconds": 16}, "between 4 and 15"),
    ("minimax-h3", {"steps": 4}, "between 6 and 12"),
    ("minimax-h3", {"steps": 8.5}, "must be a whole number"),
    ("minimax-h3", {"seed": 10**400}, "between -1 and"),
    ("minimax-h3", {"seconds": float("inf")}, "between 4 and 15"),
    ("minimax-h3", {"seed": True}, "must be a number"),
    ("minimax-h3", {"seconds": float("nan")}, "must be a number"),
    ("ltx-2.5", {"width": 1056}, "steps of 64"),
    ("ltx-2.5", {"guidance": 9}, "between 1 and 4"),
])
def test_requests_a_model_cannot_do_are_refused(models, model, changes, text):
    with pytest.raises(models.InvalidRequest, match=text):
        request(models, model, **changes)


@pytest.mark.parametrize("model,changes,end_image", [
    ("minimax-h3", {}, None), ("minimax-h3", {"mode": "best"}, "end.png"), ("minimax-h3", {"mode": "fastest", "keep_sound": False}, None),
    ("minimax-h3", {"small_first": True}, None), ("minimax-h3", {"small_first": True, "mode": "best", "sparse": True, "easycache": True}, "end.png"),
    ("ltx-2.5", {}, None), ("ltx-2.5", {}, "end.png"), ("ltx-2.5", {"guidance": 2, "keep_sound": False}, None),
])
def test_graphs_are_complete(models, model, changes, end_image):
    parsed = request(models, model, **changes)
    graph = models.build_graph(parsed, "start.png", end_image, "clip")
    links = [value for node in graph.values() for value in node["inputs"].values()
             if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int)]
    assert links and all(link[0] in graph for link in links)
    used = {link[0] for link in links}
    ends = [name for name in graph if name not in used]
    assert len(ends) == 1, ends  # everything feeds the one saved file
    files = {value for node in graph.values() for value in node["inputs"].values() if isinstance(value, str)}
    assert "start.png" in files
    assert ("end.png" in files) == (end_image is not None)
    known = {Path(name).name for name in parsed.model.files}
    assert {name for name in files if name.endswith(".safetensors")} <= known


def test_the_negative_prompt_is_read_only_when_it_counts(models):
    def texts(guidance):
        graph = models.build_graph(request(models, "ltx-2.5", guidance=guidance, negative_prompt="blurry"), "start.png", None, "clip")
        return [node["inputs"]["text"] == "blurry" for node in graph.values() if node["class_type"] == "CLIPTextEncode"]
    assert (texts(1), texts(1.5)) == ([False], [False, True])


def test_easycache_is_the_last_thing_done_to_the_model_that_has_it(models):
    def way(model, **changes):
        graph = models.build_graph(request(models, model, **changes), "start.png", None, "clip")
        node, seen = graph["guider" if "guider" in graph else "sample_guider"], []
        while "model" in node["inputs"]:
            node = graph[node["inputs"]["model"][0]]
            seen.append(node["class_type"])
        return seen
    assert way("minimax-h3", easycache=True, sparse=True)[:2] == ["SpeedSteps", "SpeedSparse"]
    assert way("minimax-h3", easycache=True)[0] == "SpeedSteps"
    assert "SpeedSteps" not in way("minimax-h3") + way("ltx-2.5", easycache=True)
    assert request(models, "ltx-2.5", easycache=True).easycache is False
    assert all(mode.easycache_limit for model in models.MODELS.values() if model.easycache_hint for mode in model.modes)


def test_a_large_video_can_be_made_small_first(models):
    def graph(**changes):
        return models.build_graph(request(models, "minimax-h3", small_first=True, **changes), "start.png", None, "clip")
    made = graph(steps=10)
    size = lambda node: (made[node]["inputs"]["width"], made[node]["inputs"]["height"])
    assert (size("text"), size("small_noise"), size("upscaled"), size("pictures")) == ((640, 640), (1024, 1024), (1024, 1024), (1024, 1024))
    assert made["sample"]["inputs"]["sigmas"] == ["parts", 0] and made["sample2"]["inputs"]["sigmas"] == ["parts", 1]
    grown = made["grown"]["inputs"]  # output 0 of a sampler is what it held, output 1 its last prediction of the finished clip
    assert made["upscaled"]["inputs"]["samples"] == grown["clean"] == ["sample", 1] and grown["noisy"] == ["sample", 0]
    assert (grown["enlarged"], grown["sigmas"], made["sample2"]["inputs"]["latent_image"]) == (["upscaled", 0], ["parts", 0], ["grown", 0])
    assert made["save"]["inputs"]["samples"] == made["save"]["inputs"]["sound"] == ["sample2", 0]
    solvers = [graph(mode="fastest", sparse=sparse)["sample2"]["inputs"]["sampler"] for sparse in (False, True)]
    assert solvers == [["grown", 1], ["sampler", 0]]  # res_multistep remembers a step, Euler does not
    assert made["small_noise"]["inputs"]["noise_seed"] == made["grown"]["inputs"]["noise_seed"]  # one noise, so one clip
    wide = graph(width=1376, height=768)["text"]["inputs"]
    assert (wide["width"], wide["height"]) == (864, 480)
    assert "small_noise" in graph(width=1024, height=992) and "small_noise" not in graph(width=992, height=992)  # too small for it, and the settings say so
    assert request(models, "minimax-h3", small_first=True, width=992, height=992).settings()["small_first"] is False
    assert request(models, "ltx-2.5", small_first=True).small_first is False
    assert "small_noise" not in models.build_graph(request(models, "minimax-h3"), "start.png", None, "clip")


def test_a_small_first_video_grows_while_there_is_much_noise(models):
    for mode in models.MODELS["minimax-h3"].modes:
        for sparse in (False, True):
            for steps in range(mode.min_steps, mode.max_steps + 1):
                graph = models.build_graph(request(models, "minimax-h3", mode=mode.id, steps=steps, sparse=sparse, small_first=True), "start.png", None, "clip")
                small, shift = graph["parts"]["inputs"]["step"], graph["shift"]["inputs"]["shift_video"] if "shift" in graph else 12
                left = 1 - small / steps
                assert small > 0 and steps - small >= 3 and shift * left / (1 + (shift - 1) * left) >= 0.92, (mode.id, sparse, steps)


def test_the_engine_is_given_every_node_of_our_own(models):
    tree = ast.parse(SOURCE.with_name("speed").joinpath("__init__.py").read_text())
    given = next(ast.unparse(node.value) for node in tree.body if isinstance(node, ast.Assign) and node.targets[0].id == "NODE_CLASS_MAPPINGS")
    graphs = [models.build_graph(request(models, model, easycache=True, sparse=True, small_first=True), "start.png", None, "clip") for model in models.MODELS] + [models.preparing_graph(model) for model in models.MODELS.values()]
    used = {node["class_type"] for graph in graphs for node in graph.values() if node["class_type"].startswith("Speed")}
    assert used == {"SpeedVideoFile", "SpeedReady", "SpeedSteps", "SpeedSparse", "SpeedPictures", "SpeedGrow", "SpeedSmallNoise"} and all(f"'{name}': {name}" in given for name in used)


def test_each_fast_mode_uses_its_own_adapter(models):
    def graph(mode, **changes):
        return models.build_graph(request(models, "minimax-h3", mode=mode, **changes), "start.png", None, "clip")
    def adapters(made):
        return {value for node in made.values() for value in node["inputs"].values() if isinstance(value, str) and "turbo" in value}
    assert [adapters(graph(mode)) for mode in ("fast", "fastest", "best")] == [{models.H3_TURBO_8}, {models.H3_TURBO_4}, set()]
    assert [adapters(graph(mode, sparse=True)) for mode in ("fast", "fastest", "best")] == [{models.H3_TURBO_8}, {models.H3_TURBO_4_SPARSE}, set()]


def test_the_adapter_trained_with_sparse_attention_runs_as_it_was_trained(models):
    def run(**changes):
        graph = models.build_graph(request(models, "minimax-h3", sparse=True, **changes), "start.png", None, "clip")
        scheduled = graph[graph["sigmas"]["inputs"]["model"][0]]
        shift = graph["shift"]["inputs"] if "shift" in graph else {}
        return graph["sampler"]["inputs"]["sampler_name"], graph["sparse"]["inputs"]["start"], (shift.get("shift_video"), shift.get("shift_audio")), scheduled is graph["sparse"]
    assert run(mode="fastest") == ("euler", 0, (6, 3), True)  # all steps, and the sampler's schedule knows the shift
    assert run(mode="fast") == run(mode="best") == ("res_multistep", models.H3_SPARSE_START, (None, None), True)


def test_availability_names_the_missing_files(models, tmp_path):
    model = models.MODELS["ltx-2.5"]
    for name in model.files[1:]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    described = model.describe(tmp_path)
    assert (described["available"], described["missing"]) == (False, [model.files[0]])
    (tmp_path / model.files[0]).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / model.files[0]).touch()
    assert model.describe(tmp_path)["available"] is True
