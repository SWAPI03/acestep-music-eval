"""Hiss/grain estimate that ignores silence and fades.

Only 'active' frames count: frame level within 15 dB of the clip's median level, and not in the
last 3 s (our takes carry a 3 s fade). Within those frames:
  hf_floor_db : 10th-percentile of the 6-16 kHz band level minus its median (steady hiss keeps the
                band from ever dropping, so a value closer to 0 = more hiss under the music)
  hf_ratio_db : 10th-percentile of (6-16 kHz energy / total energy); a high floor ratio = the top
                band never goes quiet relative to the music
  flat_hf     : median spectral flatness 6-16 kHz (1 = white noise)
"""
import numpy as np, soundfile as sf, librosa

def measure(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    m = y.mean(1)
    S = np.abs(librosa.stft(m, n_fft=2048, hop_length=512)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    tot = S.sum(0) + 1e-12
    hfm = (f >= 6000) & (f < 16000)
    hf = S[hfm].sum(0) + 1e-12
    t = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=512)
    lvl = 10 * np.log10(tot)
    act = (lvl > np.median(lvl) - 15) & (t < len(m) / sr - 3.0)
    hfd = 10 * np.log10(hf[act])
    flat = np.exp(np.mean(np.log(S[hfm][:, act] + 1e-12), 0)) / (np.mean(S[hfm][:, act], 0) + 1e-12)
    return dict(hf_floor_db=round(float(np.percentile(hfd, 10) - np.median(hfd)), 1),
                hf_ratio_db=round(float(np.percentile(10 * np.log10(hf[act] / tot[act]), 10)), 1),
                flat_hf=round(float(np.median(flat)), 3), active_s=round(float(act.sum() * 512 / sr), 1))
