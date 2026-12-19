"""ACE-Step 1.5 on Modal: generate the 10 benchmark prompts and save WAVs locally.

Run from the music-eval folder (PowerShell):
    python -m modal run acestep_modal.py::main --run run_a
    python -m modal run acestep_modal.py::repaint_main      (fix early endings, see repaint_main)
Options (all optional):
    --ids 01,06        only these prompt ids (default: all)
    --seeds 42,7       one clip per seed per prompt (default: 42)
    --dit acestep-v15-xl-sft | acestep-v15-xl-turbo
    --lm  acestep-5Hz-lm-1.7B | acestep-5Hz-lm-4B
    --steps 50 --cfg 7.0 --shift 1.0 --thinking/--no-thinking
    --no-cot-caption   keep the planner but stop it rewriting the caption
    --duration 40      generate longer (cut to 30 s later with scripts/crop_fade.py)
    --no-cot-language  use the prompt's vocal language instead of the planner's guess
    --prompts-file prompts_ace.json   ACE-formatted prompts: same brief, BPM/key only as settings,
                                      section tags for structure (see the ACE-Step tutorial)
    --vae2 scragvae    also decode every take's latents with a second VAE (community ScragVAE, MIT);
                       saved to runs/<run>_<vae2>/ with the same file names, so the pair differs
                       only in the decoder
    --dcw-scaler 0.02 --dcw-high-scaler 0.06   sampler's wavelet correction (DCW; low / high band).
                       Default 0.05 / 0.02 is ACE-Step's non-Think setting; its docs recommend
                       0.02 / 0.06 when the planner's Think mode is on (as in all our runs).
                       --no-dcw turns it off
Outputs: runs/<run>/ace_<id>_<name>_s<seed>.wav and runs/<run>/log.json

    python -m modal run acestep_modal.py::roundtrip_main --vae2 scragvae
        encode Magic Hour's own clips with ACE-Step's VAE and decode them again (official and
        vae2), to hear what the decoder alone does to clean audio -> runs/roundtrip_mh/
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
    vae2: str = modal.parameter(default="")  # e.g. "scragvae": second decoder for an A/B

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

        self.vae2_model = None
        if self.vae2:
            from diffusers import AutoencoderOobleck

            from acestep.model_downloader import ensure_vae_model, resolve_vae_path
            ok, msg = ensure_vae_model(self.vae2, pathlib.Path(MODELS_DIR))
            if not ok:
                raise RuntimeError(f"VAE {self.vae2} download failed: {msg}")
            models.commit()
            dtype = next(self.dit_h.vae.parameters()).dtype
            self.vae2_model = AutoencoderOobleck.from_pretrained(
                str(resolve_vae_path(MODELS_DIR, self.vae2))).to("cuda").to(dtype).eval()
            print(f"second VAE ready: {self.vae2} ({dtype})")
            # keep a CPU copy of each batch's latents just before ACE-Step decodes them, so the
            # second decoder gets exactly the same latents (extra_outputs does not always carry them)
            orig = self.dit_h._decode_generate_music_pred_latents

            def keep_latents(*a, **kw):
                lat = kw.get("pred_latents", a[0] if a else None)
                self._last_latents = lat.detach().to("cpu", copy=True)
                return orig(*a, **kw)

            self.dit_h._decode_generate_music_pred_latents = keep_latents

    @staticmethod
    def _wav_bytes(w) -> bytes:
        """[2, N] float tensor -> 16-bit WAV, peak at -1 dBFS like ACE-Step's own save."""
        import io

        import soundfile as sf

        w = w * (10 ** (-1.0 / 20) / w.abs().max().clamp(min=1e-6))
        buf = io.BytesIO()
        sf.write(buf, w.T.numpy(), 48000, subtype="PCM_16", format="WAV")
        return buf.getvalue()

    def _decode2(self, latents) -> bytes:
        """Decode one take's latents [T, 64] with the second VAE."""
        import torch

        with torch.inference_mode():
            x = latents.T.unsqueeze(0).contiguous().to("cuda", self.vae2_model.dtype)
            w = self.vae2_model.decode(x).sample[0].float().cpu()
        return self._wav_bytes(w)

    @modal.method()
    def generate(self, p: dict, seeds: list, s: dict) -> list:
        import tempfile

        from acestep.inference import GenerationConfig, GenerationParams, generate_music

        instrumental = bool(p["instrumental"])
        params = GenerationParams(
            task_type="text2music",
            caption=p["caption"],
            # instrumentals: section tags (if the prompt file has them) give the model a roadmap
            lyrics=(p.get("structure") or "[Instrumental]") if instrumental else p["lyrics"],
            instrumental=instrumental,
            vocal_language=p.get("language", "unknown") if not instrumental else "unknown",
            bpm=p["bpm"],
            keyscale=p["key"],
            duration=float(s.get("duration", 30.0)),
            inference_steps=s["steps"],
            guidance_scale=s["cfg"],
            shift=s["shift"],
            thinking=s["thinking"],
            use_cot_caption=s.get("cot_caption", True),
            # by default the planner's own language guess replaces vocal_language; it guessed
            # 'unknown' on every Hindi take, so --no-cot-language forces the prompt's language
            use_cot_language=s.get("cot_language", True),
            dcw_enabled=s.get("dcw", None),  # None = ACE-Step default (on for turbo)
            dcw_scaler=float(s.get("dcw_scaler", 0.05)),
            dcw_high_scaler=float(s.get("dcw_high_scaler", 0.02)),
        )
        config = GenerationConfig(batch_size=len(seeds), seeds=list(seeds),
                                  use_random_seed=False, audio_format="wav")
        out_dir = tempfile.mkdtemp()
        t0 = time.time()
        self._last_latents = None
        res = generate_music(self.dit_h, self.lm_h, params, config, save_dir=out_dir)
        secs = round(time.time() - t0, 1)
        if not res.success:
            return [{"id": p["id"], "error": str(res.error), "secs": secs}]
        meta = res.extra_outputs.get("lm_metadata") or {}
        meta = {k: v for k, v in (meta.items() if isinstance(meta, dict) else [])
                if isinstance(v, (str, int, float, bool)) and k != "audio_codes"}
        lat = None
        if self.vae2_model is not None:
            lat = getattr(self, "_last_latents", None)
            if lat is None or lat.shape[0] != len(res.audios):
                print(f"[{p['id']}] WARNING: no latents for the second VAE "
                      f"({None if lat is None else tuple(lat.shape)}, {len(res.audios)} takes)")
                lat = None
        clips = []
        for k, a in enumerate(res.audios):
            with open(a["path"], "rb") as fh:
                c = {"id": p["id"], "seed": int(a["params"]["seed"]),
                     "wav": fh.read(), "secs": secs, "lm_metadata": meta}
            if lat is not None:
                c["wav2"] = self._decode2(lat[k])  # same latents, other decoder
            clips.append(c)
        if lat is not None:
            print(f"[{p['id']}] decoded {len(clips)} takes again with {self.vae2}")
        return clips

    @modal.method()
    def roundtrip(self, name: str, wav: bytes) -> dict:
        """Encode a clean clip with ACE-Step's VAE, decode it with the official VAE and with vae2."""
        import io

        import soundfile as sf
        import torch

        y, sr = sf.read(io.BytesIO(wav), dtype="float32", always_2d=True)
        if sr != 48000:
            raise ValueError(f"{name}: expected 48 kHz, got {sr}")
        audio = torch.from_numpy(y.T.copy()).unsqueeze(0).to("cuda")
        with torch.inference_mode():
            lat = self.dit_h.tiled_encode(audio, offload_latent_to_cpu=True)  # [1, 64, T]
            w1 = self.dit_h.vae.decode(lat.to("cuda", self.dit_h.vae.dtype)).sample[0].float().cpu()
        out = {"name": name, "official": self._wav_bytes(w1)}
        if self.vae2_model is not None:
            out["vae2"] = self._decode2(lat[0].T.contiguous())
        return out

    @modal.method()
    def repaint(self, p: dict, src_wav: bytes, start: float, seeds: list, s: dict) -> list:
        """Latent inpainting: keep the source up to `start`, regenerate start..end from noise.

        Used to fix clips whose music stops early (a silent 'dead tail'). The DiT sees the
        kept audio as context, so the new ending continues the same groove/key/sound.
        """
        import tempfile

        from acestep.inference import GenerationConfig, GenerationParams, generate_music

        tmp = tempfile.mkdtemp()
        src = os.path.join(tmp, "src.wav")
        with open(src, "wb") as fh:
            fh.write(src_wav)
        instrumental = bool(p["instrumental"])
        params = GenerationParams(
            task_type="repaint",
            src_audio=src,
            repainting_start=float(start),
            repainting_end=-1,
            chunk_mask_mode="explicit",
            repaint_mode=s.get("repaint_mode", "aggressive"),
            caption=p["caption"],
            # instrumentals: section tags (if the prompt file has them) give the model a roadmap
            lyrics=(p.get("structure") or "[Instrumental]") if instrumental else p["lyrics"],
            instrumental=instrumental,
            bpm=p["bpm"],
            keyscale=p["key"],
            inference_steps=s["steps"],
            guidance_scale=s["cfg"],
            shift=s["shift"],
        )
        config = GenerationConfig(batch_size=len(seeds), seeds=list(seeds),
                                  use_random_seed=False, audio_format="wav")
        t0 = time.time()
        res = generate_music(self.dit_h, self.lm_h, params, config, save_dir=tmp)
        secs = round(time.time() - t0, 1)
        if not res.success:
            return [{"id": p["id"], "error": str(res.error), "secs": secs}]
        clips = []
        for a in res.audios:
            with open(a["path"], "rb") as fh:
                clips.append({"id": p["id"], "seed": int(a["params"]["seed"]),
                              "wav": fh.read(), "secs": secs})
        return clips


@app.local_entrypoint()
def repaint_main(jobs: str = "repaint_jobs.json", run: str = "repaint", seeds: str = "11,22,33",
                 dit: str = "acestep-v15-xl-sft", steps: int = 50, cfg: float = 7.0,
                 shift: float = 1.0, mode: str = "aggressive"):
    """Fix early endings: modal run acestep_modal.py::repaint_main
    repaint_jobs.json = [{"src": "runs/b4_lm4b/ace_01_lofi_s123.wav", "id": "01", "start": 22.0}, ...]
    Output: runs/<run>/rp_<id>_<src run><src seed>_from<start>_s<seed>.wav  e.g. rp_01_b4s123_from22_s11.wav
    """
    here = pathlib.Path(__file__).parent
    prompts = {p["id"]: p for p in json.loads((here / "prompts.json").read_text(encoding="utf-8"))}
    job_list = json.loads((here / jobs).read_text(encoding="utf-8"))
    seed_list = [int(x) for x in seeds.split(",")]
    settings = {"steps": steps, "cfg": cfg, "shift": shift, "repaint_mode": mode}
    out = here / "runs" / run
    out.mkdir(parents=True, exist_ok=True)

    ace = Ace(dit=dit)
    log = {"run": run, "dit": dit, "settings": settings, "seeds": seed_list,
           "ace_commit": ACE_COMMIT, "clips": []}
    args = [(prompts[j["id"]], (here / j["src"]).read_bytes(), j["start"], seed_list, settings)
            for j in job_list]
    t0 = time.time()
    for j, clips in zip(job_list, ace.repaint.starmap(args)):
        src = pathlib.Path(j["src"])
        tag = src.parent.name.replace("run_", "").split("_")[0]  # run_b1->b1, b4_lm4b->b4
        src_seed = src.stem.rsplit("_s", 1)[1]
        for c in clips:
            c["src"], c["start"] = j["src"], j["start"]
            if "error" in c:
                print(f"[{c['id']}] ERROR: {c['error']}")
                log["clips"].append(c)
                continue
            fn = f"rp_{c['id']}_{tag}s{src_seed}_from{int(j['start'])}_s{c['seed']}.wav"
            (out / fn).write_bytes(c.pop("wav"))
            c["file"] = fn
            log["clips"].append(c)
            print(f"[{c['id']}] saved {fn} ({c['secs']}s)")
    log["total_secs"] = round(time.time() - t0, 1)
    (out / "log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"done: {len(log['clips'])} clips in {log['total_secs']}s -> {out}")


@app.local_entrypoint()
def roundtrip_main(vae2: str = "scragvae", src: str = "baseline_mh", run: str = "roundtrip_mh"):
    """What does the decoder alone do? Magic Hour's clips -> ACE-Step VAE -> back to audio.
    Output: runs/<run>/<name>_official.wav and <name>_<vae2>.wav
    """
    here = pathlib.Path(__file__).parent
    files = sorted((here / src).glob("*.wav"))
    out = here / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    ace = Ace(dit="acestep-v15-xl-turbo", vae2=vae2)
    for r in ace.roundtrip.starmap([(f.stem, f.read_bytes()) for f in files]):
        (out / f"{r['name']}_official.wav").write_bytes(r["official"])
        if "vae2" in r:
            (out / f"{r['name']}_{vae2}.wav").write_bytes(r["vae2"])
        print(f"saved {r['name']}")
    print(f"done: {len(files)} clips -> {out}")


@app.local_entrypoint()
def main(run: str = "run_a", ids: str = "all", seeds: str = "42",
         dit: str = "acestep-v15-xl-sft", lm: str = "acestep-5Hz-lm-1.7B",
         steps: int = 50, cfg: float = 7.0, shift: float = 1.0, thinking: bool = True,
         cot_caption: bool = True, duration: float = 30.0, cot_language: bool = True,
         prompts_file: str = "prompts.json", vae2: str = "",
         dcw: bool = True, dcw_scaler: float = 0.05, dcw_high_scaler: float = 0.02):
    here = pathlib.Path(__file__).parent
    prompts = json.loads((here / prompts_file).read_text(encoding="utf-8"))
    if ids != "all":
        wanted = set(ids.split(","))
        prompts = [p for p in prompts if p["id"] in wanted]
    seed_list = [int(x) for x in seeds.split(",")]
    settings = {"steps": steps, "cfg": cfg, "shift": shift, "thinking": thinking,
                "cot_caption": cot_caption, "duration": duration, "cot_language": cot_language,
                "prompts_file": prompts_file, "vae2": vae2,
                "dcw": None if dcw else False, "dcw_scaler": dcw_scaler, "dcw_high_scaler": dcw_high_scaler}
    out = here / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    out2 = here / "runs" / f"{run}_{vae2}" if vae2 else None
    if out2:
        out2.mkdir(parents=True, exist_ok=True)

    ace = Ace(dit=dit, lm=lm, vae2=vae2)
    log = {"run": run, "dit": dit, "lm": lm, "settings": settings, "seeds": seed_list,
           "ace_commit": ACE_COMMIT, "clips": []}
    t0 = time.time()
    # ACE-Step handles at most 8 takes per batch, so split the seeds into groups of 8
    chunks = [seed_list[i:i + 8] for i in range(0, len(seed_list), 8)]
    for clips in ace.generate.starmap([(p, ch, settings) for p in prompts for ch in chunks]):
        for c in clips:
            if "error" in c:
                print(f"[{c['id']}] ERROR: {c['error']}")
                log["clips"].append(c)
                continue
            name = next(p["name"] for p in prompts if p["id"] == c["id"])
            fn = f"ace_{c['id']}_{name}_s{c['seed']}.wav"
            (out / fn).write_bytes(c.pop("wav"))
            if "wav2" in c:
                (out2 / fn).write_bytes(c.pop("wav2"))  # same latents, second decoder
            c["file"] = fn
            log["clips"].append(c)
            print(f"[{c['id']}] saved {fn} ({c['secs']}s)")
    log["total_secs"] = round(time.time() - t0, 1)
    (out / "log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"done: {len(log['clips'])} clips in {log['total_secs']}s -> {out}" + (f" and {out2}" if out2 else ""))
