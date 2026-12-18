"""ACE-Step 1.5 on Modal: generate the 10 benchmark prompts and save WAVs locally.

Run from the music-eval folder (PowerShell):
    modal run acestep_modal.py --run run_a
Options (all optional):
    --ids 01,06        only these prompt ids (default: all)
    --seeds 42,7       one clip per seed per prompt (default: 42)
    --dit acestep-v15-xl-sft | acestep-v15-xl-turbo
    --lm  acestep-5Hz-lm-1.7B | acestep-5Hz-lm-4B
    --steps 50 --cfg 7.0 --shift 1.0 --thinking/--no-thinking
    --no-cot-caption   keep the planner but stop it rewriting the caption
Outputs: runs/<run>/ace_<id>_<name>_s<seed>.wav and runs/<run>/log.json
"""
import json
import os
import pathlib
import time

import modal

ACE_REPO = "https://github.com/ACE-Step/ACE-Step-1.5.git"
ACE_COMMIT = "2e59c9d"  # pinned so every run uses the same code
MODELS_DIR = "/models"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .pip_install(
        "torch==2.10.0", "torchvision==0.25.0", "torchaudio==2.10.0",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .run_commands(
        f"git clone {ACE_REPO} /opt/ace && cd /opt/ace && git checkout {ACE_COMMIT}",
        "pip install /opt/ace/acestep/third_parts/nano-vllm",
        "pip install -e /opt/ace",
        "pip install hf_xet",
    )
    .env({"ACESTEP_CHECKPOINTS_DIR": MODELS_DIR, "PYTHONUNBUFFERED": "1"})
)

app = modal.App("acestep-vs-magichour", image=image)
models = modal.Volume.from_name("acestep-models", create_if_missing=True)


@app.cls(gpu="L40S", volumes={MODELS_DIR: models}, timeout=3600,
         scaledown_window=300, max_containers=1)
class Ace:
    dit: str = modal.parameter(default="acestep-v15-xl-sft")
    lm: str = modal.parameter(default="acestep-5Hz-lm-1.7B")

    @modal.enter()
    def load(self):
        os.chdir("/opt/ace")
        from acestep.model_downloader import download_main_model, download_submodel

        t0 = time.time()
        print(download_main_model()[1])  # VAE, text encoder, 2B turbo, LM 1.7B
        if self.dit != "acestep-v15-turbo":
            print(download_submodel(self.dit)[1])
        if self.lm != "acestep-5Hz-lm-1.7B":
            print(download_submodel(self.lm)[1])
        models.commit()
        print(f"models ready in {time.time() - t0:.0f}s")

        from acestep.handler import AceStepHandler
        from acestep.llm_inference import LLMHandler

        self.dit_h = AceStepHandler()
        msg, ok = self.dit_h.initialize_service(
            project_root="/opt/ace", config_path=self.dit, device="cuda",
            compile_model=False, offload_to_cpu=False, offload_dit_to_cpu=False,
            quantization=None,
        )
        if not ok:
            raise RuntimeError(f"DiT init failed: {msg}")
        self.lm_h = LLMHandler()
        msg, ok = self.lm_h.initialize(checkpoint_dir=MODELS_DIR, lm_model_path=self.lm,
                                       backend="vllm", device="cuda")
        if not ok:
            print(f"vllm LM backend failed ({msg}); falling back to pt")
            msg, ok = self.lm_h.initialize(checkpoint_dir=MODELS_DIR, lm_model_path=self.lm,
                                           backend="pt", device="cuda")
            if not ok:
                raise RuntimeError(f"LM init failed: {msg}")
        print(f"loaded {self.dit} + {self.lm} in {time.time() - t0:.0f}s")

    @modal.method()
    def generate(self, p: dict, seeds: list, s: dict) -> list:
        import tempfile

        from acestep.inference import GenerationConfig, GenerationParams, generate_music

        instrumental = bool(p["instrumental"])
        params = GenerationParams(
            task_type="text2music",
            caption=p["caption"],
            lyrics="[Instrumental]" if instrumental else p["lyrics"],
            instrumental=instrumental,
            vocal_language=p.get("language", "unknown") if not instrumental else "unknown",
            bpm=p["bpm"],
            keyscale=p["key"],
            duration=30.0,
            inference_steps=s["steps"],
            guidance_scale=s["cfg"],
            shift=s["shift"],
            thinking=s["thinking"],
            use_cot_caption=s.get("cot_caption", True),
        )
        config = GenerationConfig(batch_size=len(seeds), seeds=list(seeds),
                                  use_random_seed=False, audio_format="wav")
        out_dir = tempfile.mkdtemp()
        t0 = time.time()
        res = generate_music(self.dit_h, self.lm_h, params, config, save_dir=out_dir)
        secs = round(time.time() - t0, 1)
        if not res.success:
            return [{"id": p["id"], "error": str(res.error), "secs": secs}]
        meta = res.extra_outputs.get("lm_metadata") or {}
        meta = {k: v for k, v in (meta.items() if isinstance(meta, dict) else [])
                if isinstance(v, (str, int, float, bool)) and k != "audio_codes"}
        clips = []
        for a in res.audios:
            with open(a["path"], "rb") as fh:
                clips.append({"id": p["id"], "seed": int(a["params"]["seed"]),
                              "wav": fh.read(), "secs": secs, "lm_metadata": meta})
        return clips


@app.local_entrypoint()
def main(run: str = "run_a", ids: str = "all", seeds: str = "42",
         dit: str = "acestep-v15-xl-sft", lm: str = "acestep-5Hz-lm-1.7B",
         steps: int = 50, cfg: float = 7.0, shift: float = 1.0, thinking: bool = True,
         cot_caption: bool = True):
    here = pathlib.Path(__file__).parent
    prompts = json.loads((here / "prompts.json").read_text(encoding="utf-8"))
    if ids != "all":
        wanted = set(ids.split(","))
        prompts = [p for p in prompts if p["id"] in wanted]
    seed_list = [int(x) for x in seeds.split(",")]
    settings = {"steps": steps, "cfg": cfg, "shift": shift, "thinking": thinking,
                "cot_caption": cot_caption}
    out = here / "runs" / run
    out.mkdir(parents=True, exist_ok=True)

    ace = Ace(dit=dit, lm=lm)
    log = {"run": run, "dit": dit, "lm": lm, "settings": settings, "seeds": seed_list,
           "ace_commit": ACE_COMMIT, "clips": []}
    t0 = time.time()
    for clips in ace.generate.starmap([(p, seed_list, settings) for p in prompts]):
        for c in clips:
            if "error" in c:
                print(f"[{c['id']}] ERROR: {c['error']}")
                log["clips"].append(c)
                continue
            name = next(p["name"] for p in prompts if p["id"] == c["id"])
            fn = f"ace_{c['id']}_{name}_s{c['seed']}.wav"
            (out / fn).write_bytes(c.pop("wav"))
            c["file"] = fn
            log["clips"].append(c)
            print(f"[{c['id']}] saved {fn} ({c['secs']}s)")
    log["total_secs"] = round(time.time() - t0, 1)
    (out / "log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"done: {len(log['clips'])} clips in {log['total_secs']}s -> {out}")
