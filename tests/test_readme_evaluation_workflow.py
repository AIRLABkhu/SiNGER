"""Check the README evaluation commands without running training or loading weights."""
import argparse
import ast
import os
from pathlib import Path
import shlex
from types import SimpleNamespace
from typing import Literal

import pytest
from yacs.config import CfgNode

ROOT = Path(__file__).resolve().parents[1]


def syntax(path):
    return ast.parse((ROOT / path).read_text(encoding="utf-8"))


def run_nodes(nodes, namespace):
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<source slice>", "exec"), namespace)


def source_functions(path, names, namespace):
    nodes = {node.name: node for node in syntax(path).body if isinstance(node, ast.FunctionDef)}
    run_nodes([nodes[name] for name in names], namespace)


def assignment_to(node, expression):
    return isinstance(node, ast.Assign) and any(ast.unparse(t) == expression for t in node.targets)


@pytest.fixture
def readme_commands():
    evaluation = (ROOT / "README.md").read_text(encoding="utf-8").split("3. Evaluation", 1)[1]
    exports = []
    nyud = None
    for line in evaluation.splitlines():
        line = line.strip()
        if line.startswith("export SAVE_DIR="):
            tokens = shlex.split(line)
            assert len(tokens) == 2
            exports.append(tokens[1].split("=", 1)[1])
        elif line.startswith("python tools/lineval/test/nyud.py "):
            assert nyud is None and exports
            nyud = [exports[-1] if token == "$SAVE_DIR" else token
                    for token in shlex.split(line)[2:]]
    assert len(exports) == 3 and nyud is not None
    return exports, nyud


@pytest.fixture
def documented_run(tmp_path, monkeypatch):
    train = (ROOT / "README.md").read_text(encoding="utf-8").split("3. Evaluation", 1)[0]
    lines = [line.strip() for line in train.splitlines()
             if line.strip().startswith("torchrun ") and " tools/train.py " in line]
    assert len(lines) == 1
    tokens = shlex.split(lines[0])
    config_paths = tokens[tokens.index("--cfg") + 1:]
    assert len(config_paths) == 2 and all(path.endswith(".yaml") for path in config_paths)

    # Real YACS defaults, layered in the same order as the training CLI.
    namespace = {"CN": CfgNode}
    defaults = [node for node in syntax("mdistiller/engine/cfg.py").body
                if isinstance(node, ast.Assign)
                and all(ast.unparse(target).split(".")[0] == "CFG" for target in node.targets)]
    run_nodes(defaults, namespace)
    cfg = namespace["CFG"]
    for path in config_paths:
        cfg.merge_from_file(str(ROOT / path))

    main = next(n for n in syntax("tools/train.py").body
                if isinstance(n, ast.FunctionDef) and n.name == "main")
    names = [i for i, n in enumerate(main.body) if assignment_to(n, "experiment_name")]
    assert len(names) == 2
    env = {"os": os, "cfg": cfg, "opts": []}
    run_nodes(main.body[names[0]:names[1] + 1], env)
    run_name = env["experiment_name"]

    # Independent expected value; execute only trainer directory assignments.
    assert run_name == "vit-baselines/singer,vit-large,vit-tiny,layer17,rank64"
    trainer = next(n for n in syntax("mdistiller/engine/trainer.py").body
                   if isinstance(n, ast.ClassDef) and n.name == "BaseTrainer")
    init = next(n for n in trainer.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    env = {"os": os, "cfg": cfg, "self": SimpleNamespace(), "experiment_name": run_name}
    for name in ("self.log_path", "code_path"):
        nodes = [n for n in init.body if assignment_to(n, name)]
        assert len(nodes) == 1
        run_nodes(nodes, env)
    assert Path(env["code_path"]) == Path("output") / run_name / "code"

    monkeypatch.chdir(tmp_path)
    code = Path(env["code_path"])
    code.mkdir(parents=True)
    (code / "_cfg.yaml").write_text("REVIVE_SENTINEL: 42\n", encoding="utf-8")
    return run_name


@pytest.fixture
def native_nyud_parser():
    namespace = {"ArgumentParser": argparse.ArgumentParser}
    source_functions("tools/lineval/utils.py", ("T_CHECKPOINT_TAG", "init_parser"), namespace)
    nyud = next(n for n in syntax("tools/lineval/test/nyud.py").body
                if isinstance(n, ast.If) and ast.unparse(n.test) == "__name__ == '__main__'")
    parse_at = [i for i, n in enumerate(nyud.body) if assignment_to(n, "args")]
    assert len(parse_at) == 1
    assert ast.unparse(nyud.body[parse_at[0]].value) == "parser.parse_args()"
    run_nodes(nyud.body[:parse_at[0]], namespace)
    return namespace["parser"]


@pytest.mark.parametrize("index", range(3), ids=["imagenet", "nyud", "ade20k"])
def test_readme_eval_save_dir(index, readme_commands, documented_run):
    exp_name = readme_commands[0][index]
    # Config-only native function. No torch symbol is supplied, and no checkpoint
    # is created, opened or needed. Unrelated module imports are not executed.
    namespace = {"os": os, "Literal": Literal, "CN": CfgNode}
    source_functions("tools/lineval/utils.py", ("get_config",), namespace)
    loaded = namespace["get_config"](exp_name, ckpt_tag=None)
    assert loaded.REVIVE_SENTINEL == 42
    assert exp_name == documented_run


def test_readme_nyud_temperature(readme_commands, native_nyud_parser):
    args = native_nyud_parser.parse_args(readme_commands[1])
    assert args.temperature == 0.6
    assert args.tag == "latest"


@pytest.mark.parametrize("options,tag,temperature", [
    (["--tag", "best"], "best", 0.03),
    (["--tag", "3"], 3, 0.03),
    (["--temperature", "0.6"], "latest", 0.6),
])
def test_nyud_parser_control(options, tag, temperature, native_nyud_parser):
    args = native_nyud_parser.parse_args(["fixture-run", *options])
    assert args.tag == tag and args.temperature == temperature


def test_nyud_parser_rejects_non_integer_checkpoint_tag(native_nyud_parser):
    with pytest.raises(SystemExit) as error:
        native_nyud_parser.parse_args(["fixture-run", "--tag", "not-a-tag"])
    assert error.value.code == 2
