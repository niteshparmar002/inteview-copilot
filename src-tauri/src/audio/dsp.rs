//! Pure DSP: downmix, levels, high-quality resampling to 16 kHz, PCM16
//! conversion, chunking and tone detection. No I/O; fully unit-tested.

use cpal::{FromSample, Sample};

pub const DBFS_FLOOR: f32 = -100.0;
pub const CLIP_THRESHOLD: f32 = 0.99;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Levels {
    pub rms_dbfs: f32,
    pub peak_dbfs: f32,
    pub clipping: bool,
}

pub fn to_dbfs(amplitude: f32) -> f32 {
    if amplitude <= 0.0 || !amplitude.is_finite() {
        return DBFS_FLOOR;
    }
    (20.0 * amplitude.log10()).max(DBFS_FLOOR)
}

pub fn compute_levels(samples: &[f32]) -> Levels {
    if samples.is_empty() {
        return Levels {
            rms_dbfs: DBFS_FLOOR,
            peak_dbfs: DBFS_FLOOR,
            clipping: false,
        };
    }
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    for &s in samples {
        sum_sq += (s as f64) * (s as f64);
        peak = peak.max(s.abs());
    }
    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    Levels {
        rms_dbfs: to_dbfs(rms),
        peak_dbfs: to_dbfs(peak),
        clipping: peak >= CLIP_THRESHOLD,
    }
}

/// Average one interleaved frame of any cpal sample type down to mono `f32`.
#[inline]
pub fn frame_to_mono<T>(frame: &[T]) -> f32
where
    T: Sample,
    f32: FromSample<T>,
{
    if frame.is_empty() {
        return 0.0;
    }
    let sum: f32 = frame.iter().map(|&s| f32::from_sample(s)).sum();
    sum / frame.len() as f32
}

#[inline]
pub fn f32_to_i16(s: f32) -> i16 {
    let s = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
    (s * i16::MAX as f32).round() as i16
}

#[inline]
pub fn i16_to_f32(s: i16) -> f32 {
    s as f32 / i16::MAX as f32
}

/// Streaming mono windowed-sinc resampler (Blackman window, polyphase table
/// with linear phase interpolation). Anti-aliasing cutoff at 92 % of the
/// lower Nyquist frequency — ample for speech recognition.
pub struct SincResampler {
    step: f64,
    half: usize,
    phases: usize,
    table: Vec<f32>,
    hist: Vec<f32>,
    pos: f64,
}

impl SincResampler {
    const PHASES: usize = 256;

    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        assert!(in_rate > 0 && out_rate > 0);
        let step = in_rate as f64 / out_rate as f64;
        let cutoff = 0.92 * (out_rate as f64 / in_rate as f64).min(1.0);
        let half = (16.0 * step.max(1.0)).ceil() as usize;
        let taps = 2 * half;
        let phases = Self::PHASES;
        let mut table = vec![0f32; (phases + 1) * taps];
        for p in 0..=phases {
            let frac = p as f64 / phases as f64;
            let row = &mut table[p * taps..(p + 1) * taps];
            let mut sum = 0.0;
            for (j, w) in row.iter_mut().enumerate() {
                let d = (j as f64 - (half as f64 - 1.0)) - frac;
                let x = cutoff * d;
                let sinc = if x.abs() < 1e-12 {
                    1.0
                } else {
                    (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
                };
                let r = (d / half as f64).clamp(-1.0, 1.0);
                let win = 0.42 + 0.5 * (std::f64::consts::PI * r).cos() + 0.08 * (2.0 * std::f64::consts::PI * r).cos();
                let v = cutoff * sinc * win;
                *w = v as f32;
                sum += v;
            }
            for w in row.iter_mut() {
                *w = (*w as f64 / sum) as f32; // unity DC gain
            }
        }
        let mut r = Self {
            step,
            half,
            phases,
            table,
            hist: Vec::new(),
            pos: 0.0,
        };
        r.reset();
        r
    }

    /// Forget history (after a gap) so old audio never bleeds into new.
    pub fn reset(&mut self) {
        self.hist.clear();
        self.hist.resize(self.half, 0.0);
        self.pos = (self.half - 1) as f64;
    }

    /// Output samples held back as filter look-ahead (streaming latency).
    #[cfg(test)]
    pub fn delay_out_samples(&self) -> usize {
        if self.is_passthrough() {
            0
        } else {
            (self.half as f64 / self.step).ceil() as usize
        }
    }

    pub fn is_passthrough(&self) -> bool {
        (self.step - 1.0).abs() < f64::EPSILON
    }

    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.is_passthrough() {
            out.extend_from_slice(input);
            return;
        }
        self.hist.extend_from_slice(input);
        let taps = 2 * self.half;
        while (self.pos.floor() as usize) + self.half < self.hist.len() {
            let i0 = self.pos.floor() as usize;
            let frac = self.pos - i0 as f64;
            let pf = frac * self.phases as f64;
            let p = (pf.floor() as usize).min(self.phases - 1);
            let t = (pf - p as f64) as f32;
            let a = &self.table[p * taps..(p + 1) * taps];
            let b = &self.table[(p + 1) * taps..(p + 2) * taps];
            let start = i0 + 1 - self.half;
            let window = &self.hist[start..start + taps];
            let mut acc = 0.0f32;
            for j in 0..taps {
                acc += window[j] * (a[j] + (b[j] - a[j]) * t);
            }
            out.push(acc);
            self.pos += self.step;
        }
        let keep_from = (self.pos.floor() as usize + 1).saturating_sub(self.half);
        if keep_from > 0 {
            self.hist.drain(..keep_from);
            self.pos -= keep_from as f64;
        }
    }
}

/// Accumulates PCM16 into fixed-size chunks.
pub struct Chunker {
    len: usize,
    buf: Vec<i16>,
}

impl Chunker {
    pub fn new(len: usize) -> Self {
        Self {
            len: len.max(1),
            buf: Vec::with_capacity(len),
        }
    }

    pub fn reset(&mut self) {
        self.buf.clear();
    }

    pub fn push(&mut self, samples: &[f32], mut emit: impl FnMut(Vec<i16>)) {
        for &s in samples {
            self.buf.push(f32_to_i16(s));
            if self.buf.len() == self.len {
                emit(std::mem::replace(&mut self.buf, Vec::with_capacity(self.len)));
            }
        }
    }
}

/// Relative power (0–1) of `freq` in `samples` (Goertzel). Used by the
/// system-audio self-test to recognise its own test tone.
pub fn tone_power_ratio(samples: &[f32], sample_rate: u32, freq: f32) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let w = 2.0 * std::f64::consts::PI * freq as f64 / sample_rate as f64;
    let coeff = 2.0 * w.cos();
    let (mut s1, mut s2) = (0.0f64, 0.0f64);
    let mut energy = 0.0f64;
    for &x in samples {
        let s0 = x as f64 + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
        energy += (x as f64) * (x as f64);
    }
    let power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
    if energy <= 0.0 {
        return 0.0;
    }
    // A pure sinusoid yields power ≈ N/2 · energy.
    ((2.0 * power) / (samples.len() as f64 * energy)).clamp(0.0, 1.0) as f32
}

pub fn sine(freq: f32, sample_rate: u32, secs: f32, amplitude: f32) -> Vec<f32> {
    let n = (sample_rate as f32 * secs) as usize;
    (0..n)
        .map(|i| amplitude * (2.0 * std::f32::consts::PI * freq * i as f32 / sample_rate as f32).sin())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
        resample_with_delay(input, from, to).0
    }

    fn resample_with_delay(input: &[f32], from: u32, to: u32) -> (Vec<f32>, usize) {
        let mut r = SincResampler::new(from, to);
        let mut out = Vec::new();
        // Feed in irregular blocks like a real device callback.
        for block in input.chunks(437) {
            r.process(block, &mut out);
        }
        (out, r.delay_out_samples())
    }

    fn rms_db(x: &[f32]) -> f32 {
        compute_levels(x).rms_dbfs
    }

    #[test]
    fn levels_basics() {
        assert_eq!(compute_levels(&[]).rms_dbfs, DBFS_FLOOR);
        assert_eq!(compute_levels(&[0.0; 10]).peak_dbfs, DBFS_FLOOR);
        let l = compute_levels(&sine(440.0, 48_000, 1.0, 0.5));
        assert!((l.rms_dbfs + 9.03).abs() < 0.05 && (l.peak_dbfs + 6.02).abs() < 0.05);
        assert!(compute_levels(&[1.0, -1.0]).clipping);
        assert_eq!(to_dbfs(f32::NAN), DBFS_FLOOR);
    }

    #[test]
    fn downmix_and_pcm16() {
        assert_eq!(frame_to_mono(&[1.0f32, 0.0]), 0.5);
        assert!((frame_to_mono(&[i16::MAX, i16::MAX]) - 1.0).abs() < 1e-3);
        assert_eq!(f32_to_i16(2.0), i16::MAX);
        assert_eq!(f32_to_i16(-2.0), -i16::MAX);
        assert_eq!(f32_to_i16(f32::NAN), 0);
        assert!((i16_to_f32(f32_to_i16(0.25)) - 0.25).abs() < 1e-4);
    }

    #[test]
    fn resampler_preserves_in_band_tones() {
        for from in [48_000, 44_100, 32_000, 22_050, 96_000] {
            let input = sine(1000.0, from, 1.0, 0.5);
            let (out, delay) = resample_with_delay(&input, from, 16_000);
            let expected = (input.len() as f64 * 16_000.0 / from as f64) as isize - delay as isize;
            assert!(
                (out.len() as isize - expected).abs() <= 2,
                "{from}: len {} vs {expected}",
                out.len()
            );
            // Skip filter warm-up at the start.
            let body = &out[400..out.len() - 400];
            assert!(
                (rms_db(body) - rms_db(&input)).abs() < 0.2,
                "{from}: {} vs {}",
                rms_db(body),
                rms_db(&input)
            );
            assert!(tone_power_ratio(body, 16_000, 1000.0) > 0.95);
        }
    }

    #[test]
    fn resampler_rejects_aliasing() {
        // 12 kHz is above the 8 kHz Nyquist of 16 kHz output: must be removed, not folded to 4 kHz.
        let out = resample(&sine(12_000.0, 48_000, 1.0, 0.5), 48_000, 16_000);
        assert!(rms_db(&out[400..]) < -60.0, "alias leak {} dB", rms_db(&out[400..]));
    }

    #[test]
    fn resampler_upsamples_and_passthrough() {
        let (out, delay) = resample_with_delay(&sine(440.0, 16_000, 1.0, 0.5), 16_000, 48_000);
        // ±1 input sample of rounding = ±3 output samples at 3× upsampling.
        assert!(
            (out.len() as isize - (48_000 - delay as isize)).abs() <= 6,
            "{} {delay}",
            out.len()
        );
        assert!((rms_db(&out[500..out.len() - 500]) - rms_db(&sine(440.0, 16_000, 1.0, 0.5))).abs() < 0.2);
        let input = vec![0.1, 0.2, 0.3];
        assert_eq!(resample(&input, 16_000, 16_000), input);
    }

    #[test]
    fn chunker_emits_exact_sizes() {
        let mut c = Chunker::new(160);
        let mut chunks = Vec::new();
        c.push(&vec![0.5; 500], |ch| chunks.push(ch));
        assert_eq!(chunks.len(), 3);
        assert!(chunks.iter().all(|ch| ch.len() == 160));
        c.reset();
        c.push(&vec![0.5; 100], |ch| chunks.push(ch));
        assert_eq!(chunks.len(), 3);
    }

    #[test]
    fn tone_detection_discriminates() {
        let tone = sine(660.0, 16_000, 0.5, 0.2);
        assert!(tone_power_ratio(&tone, 16_000, 660.0) > 0.9);
        assert!(tone_power_ratio(&tone, 16_000, 1500.0) < 0.05);
        let speechish: Vec<f32> = (0..8000)
            .map(|i| ((i * 7919 % 1000) as f32 / 1000.0 - 0.5) * 0.3)
            .collect();
        assert!(tone_power_ratio(&speechish, 16_000, 660.0) < 0.1);
    }
}
