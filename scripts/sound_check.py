"""Compare the encoded signal with the prepared master. No model or network."""
import numpy as np
from scipy import signal
from timeline import SR


def offsets(master, encoded):
    """Normalized, distributed correlations. Accept neither silence nor a tied peak."""
    n = min(len(master), len(encoded))
    if n < 384:
        return []
    radius = min(SR//4, n//4)
    length = min(SR, (n - radius*2)//2)
    if length < 96:
        return []
    # Short clips also get valid windows. Choose the most informative window in
    # each time band rather than taking all the loudest seconds from one scene.
    starts = np.linspace(radius, n-radius-length, num=max(5, min(500, 2*n//length)), dtype=int)
    clean = []
    for section in np.array_split(np.unique(starts), min(12, max(1, int(np.ceil(n / (8*SR))) + 2))):
        if not len(section):
            continue
        s = int(max(section, key=lambda p: np.var(master[p:p+length])))
        # A long interval gives clock drift time to smear the correlation.
        # Refine only weak matches on short, nonstationary subwindows.
        best = None
        for win in dict.fromkeys([length, min(length, SR//12), min(length, SR//50)]):
            loc = s if win == length else max(
                np.linspace(s, s+length-win, 6, dtype=int),
                key=lambda p: np.var(master[p:p+win]))
            ref = master[loc:loc+win].astype(float)
            if np.std(ref) < 1e-5:
                continue
            ref -= ref.mean()
            part = encoded[loc-radius:loc+win+radius].astype(float)
            norm = np.r_[0., np.cumsum(part*part)]
            energy = np.maximum(norm[win:]-norm[:-win], 1e-15)
            scores = signal.correlate(part, ref, mode="valid", method="fft")
            scores /= np.sqrt(np.sum(ref*ref)*energy)
            k = int(scores.argmax())
            score = float(scores[k])
            side = np.r_[scores[:max(0,k-96)], scores[k+97:]]
            if score < .40 or (len(side) and score-float(side.max()) < .025):
                continue
            if best is None or score > best[2]:
                best = (round(float(loc + win/2)/SR, 4), k-radius, round(score, 4))
            if score >= .88:
                break
        if best is not None:
            clean.append(best)
    return clean


def cue_evidence(master, final, mark, pos, delay):
    """How much of this cue was removed? Compare the residual against the
    post-limiter effect, not against a generic peak in a busy soundtrack.
    Return None for a template too weak to distinguish from codec noise.
    """
    start = max(0, -pos-delay)
    stop = min(len(mark), len(final)-pos-delay, len(master)-pos)
    if stop-start < 48:
        return None
    a = pos+start
    expected = master[a:pos+stop]
    actual = final[a+delay:pos+stop+delay]
    sos = signal.butter(3, 14500, fs=SR, output="sos")
    r = signal.sosfilt(sos, mark[start:stop])
    delta = signal.sosfilt(sos, expected-actual)
    energy = float(np.dot(r, r))
    if energy < 1e-10:
        return None
    loss = float(np.dot(r, delta)/energy)
    noise = delta - loss*r
    # Sidestep false matches on very weak / masked sounds. Calibrate against
    # off-time matches of the residual in this same encoded window.
    if len(r) > 192:
        rivals = [abs(float(np.dot(np.roll(r,k), noise))/energy)
                  for k in np.linspace(72,len(r)-72,12,dtype=int)]
        if np.median(rivals) > .19:
            return None
    return loss


def correlation_at(track, ref, pos):
    part = track[pos:pos+len(ref)]
    if len(part) != len(ref):
        return 0.
    return float(np.dot(part,ref) / (np.sqrt(np.sum(part**2)*np.sum(ref**2)) + 1e-16))


def weakest_phrase(voice, music):
    """Worst local RMS margin (dB), comparing only simultaneously voiced cells."""
    n = SR // 50
    size = len(voice)//n * n
    if not size:
        return None
    def energy(x):
        return np.mean(x[:size].reshape(-1,n,2)**2, axis=(1,2))
    v, m = energy(voice), energy(music)
    cells = np.flatnonzero(v > 10**(-45/10))
    if not len(cells):
        return None
    # Centre each 400 ms window on a voiced cell; never compare a trailing
    # consonant against 380 ms of music from the preceding/following pause.
    a = np.searchsorted(cells, cells-10)
    b = np.searchsorted(cells, cells+10)
    def summed(x):
        cumulative = np.r_[0., np.cumsum(x[cells], dtype=float)]
        return cumulative[b] - cumulative[a]
    diff = 10*np.log10((summed(v)+1.e-12)/(summed(m)+1.e-12))
    worst = int(diff.argmin())
    return float(cells[worst]/50), float(diff[worst])
